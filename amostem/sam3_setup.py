from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

SAM3_LR = {"default": 8.0e-5, "vision": 2.5e-5, "language": 5.0e-6}
SAM3_LAYER_DECAY = 0.9
SAM3_WEIGHT_DECAY = 0.1

_ORIG: dict = {}


def _plain_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    x = self.fc1(x)
    x = self.act(x)
    x = self.drop1(x)
    x = self.norm(x)
    x = self.fc2(x)
    x = self.drop2(x)
    return x


def use_plain_mlp() -> None:
    from sam3.model.vitdet import Mlp

    Mlp.forward = _plain_mlp_forward


def download_sam3() -> str:
    from sam3.model_builder import download_ckpt_from_hf

    return download_ckpt_from_hf(version="sam3")


def load_sam3_checkpoint(model: torch.nn.Module, path: str) -> int:
    state = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    if isinstance(state, dict) and isinstance(state.get("model"), dict):
        state = state["model"]
    if any(k.startswith("detector.") for k in state):
        state = {k[len("detector."):]: v for k, v in state.items() if k.startswith("detector.")}
    own = model.state_dict()
    bad = [k for k, v in state.items() if k in own and tuple(own[k].shape) != tuple(v.shape)]
    if bad:
        raise RuntimeError(f"SAM3 checkpoint shape mismatch: {bad[:3]}")
    missing = model.load_state_dict(state, strict=False).missing_keys
    if missing:
        raise RuntimeError(f"SAM3 checkpoint is missing {len(missing)} keys: {missing[:3]}")
    return len(own)


def build_sam3(checkpoint: str | None = None) -> torch.nn.Module:
    from sam3.model_builder import build_sam3_image_model

    model = build_sam3_image_model(device="cpu", eval_mode=False, checkpoint_path=None,
                                   load_from_HF=False, enable_segmentation=True)
    if checkpoint is not None:
        load_sam3_checkpoint(model, checkpoint)
    return model


def _presence_clamp_hook(decoder):
    def hook(_m, _inp, out):
        if decoder.clamp_presence_logits:
            lim = decoder.clamp_presence_logit_max_val
            return out.clamp(min=-lim, max=lim)
        return None
    return hook


def install_presence_clamp(model: torch.nn.Module) -> None:
    dec = model.transformer.decoder
    if getattr(dec, "_amostem_presence_clamp", None) is None:
        handle = dec.presence_token_head.register_forward_hook(_presence_clamp_hook(dec))
        object.__setattr__(dec, "_amostem_presence_clamp", handle)


def _alpha_bce(inputs, targets, alpha: float):
    x = inputs.float()
    y = targets.to(x.dtype)
    ce = F.binary_cross_entropy_with_logits(x, y, reduction="none")
    if alpha >= 0:
        ce = (alpha * y + (1 - alpha) * (1 - y)) * ce
    return ce


def _sigmoid_focal_loss(inputs, targets, num_boxes, alpha: float = 0.25, gamma: float = 2,
                        loss_on_multimask=False, reduce=True, triton=True):
    if gamma != 0:
        return _ORIG["focal"](inputs, targets, num_boxes, alpha=alpha, gamma=gamma,
                              loss_on_multimask=loss_on_multimask, reduce=reduce, triton=triton)
    if not (0 <= alpha <= 1) and triton:
        raise RuntimeError(f"Alpha should be in [0,1], got {alpha}")
    loss = _alpha_bce(inputs, targets, alpha)
    if triton and reduce and not loss_on_multimask:
        return loss.sum() / (num_boxes * inputs.shape[1])
    if not reduce:
        return loss
    if loss_on_multimask:
        assert loss.dim() == 4
        return loss.flatten(2).mean(-1) / num_boxes
    return loss.mean(1).sum() / num_boxes


def _matching_finite(cost, *args, **kwargs):
    if not np.isfinite(cost).all():
        cost = np.nan_to_num(cost, nan=1e9, posinf=1e9, neginf=-1e9)
    return _ORIG["matching"](cost, *args, **kwargs)


def install_training_fixes() -> None:
    from sam3.train import matcher as M
    from sam3.train.loss import loss_fns as LF

    if "focal" not in _ORIG:
        _ORIG["focal"] = LF.sigmoid_focal_loss
        LF.sigmoid_focal_loss = _sigmoid_focal_loss
    if "matching" not in _ORIG:
        _ORIG["matching"] = M._do_matching
        M._do_matching = _matching_finite


def build_visible_loss():
    from sam3.train.loss import loss_fns as LF
    from sam3.train.loss.sam3_loss import Sam3LossWrapper
    from sam3.train.matcher import BinaryHungarianMatcherV2, BinaryOneToManyMatcher

    return Sam3LossWrapper(
        loss_fns_find=[
            LF.Boxes(weight_dict={"loss_bbox": 5.0, "loss_giou": 2.0}),
            LF.IABCEMdetr(weak_loss=False, weight_dict={"loss_ce": 20.0, "presence_loss": 20.0},
                          pos_weight=10.0, alpha=0.25, gamma=2, use_presence=True, pos_focal=False,
                          pad_n_queries=200, pad_scale_pos=1.0),
            LF.Masks(focal_alpha=0.25, focal_gamma=2.0, compute_aux=False,
                     weight_dict={"loss_mask": 200.0, "loss_dice": 10.0}),
        ],
        normalization="local",
        matcher=BinaryHungarianMatcherV2(focal=True, cost_class=2.0, cost_bbox=5.0, cost_giou=2.0,
                                         alpha=0.25, gamma=2, stable=False),
        o2m_matcher=BinaryOneToManyMatcher(alpha=0.3, threshold=0.4, topk=4),
        o2m_weight=2.0,
        use_o2m_matcher_on_o2m_aux=False,
        loss_fn_semantic_seg=LF.SemanticSegCriterion(
            presence_head=True, presence_loss=False, focal=True, focal_alpha=0.6, focal_gamma=2.0,
            downsample=False,
            weight_dict={"loss_semantic_seg": 20.0, "loss_semantic_presence": 1.0,
                         "loss_semantic_dice": 30.0}),
        scale_by_find_batch_size=True,
    )


def sam3_param_groups(model: torch.nn.Module) -> list[dict]:
    from omegaconf import OmegaConf
    from sam3.train.optim.optimizer import construct_optimizer

    def const(v):
        return {"_target_": "fvcore.common.param_scheduler.ConstantParamScheduler", "value": v}

    options = OmegaConf.create({
        "lr": [
            {"scheduler": const(SAM3_LR["default"])},
            {"scheduler": const(SAM3_LR["vision"]), "param_names": ["backbone.vision_backbone.*"]},
            {"scheduler": const(SAM3_LR["language"]),
             "param_names": ["backbone.language_backbone.*"]},
        ],
        "weight_decay": [
            {"scheduler": const(SAM3_WEIGHT_DECAY)},
            {"scheduler": const(0.0), "param_names": ["*bias*"],
             "module_cls_names": ["torch.nn.LayerNorm"]},
        ],
    })
    modifiers = [OmegaConf.create({
        "_target_": "sam3.train.optim.optimizer.layer_decay_param_modifier",
        "_partial_": True,
        "layer_decay_value": SAM3_LAYER_DECAY,
        "apply_to": "backbone.vision_backbone.trunk",
        "overrides": [{"pattern": "*pos_embed*", "value": 1.0}],
    })]
    names = {n for n, _ in model.named_parameters() if "adapter" not in n}
    optim = construct_optimizer(model, OmegaConf.create({"_target_": "torch.optim.AdamW"}),
                                options, modifiers, param_allowlist=names,
                                validate_param_groups=False)
    groups = [{"params": list(g["params"]), "lr": g["lr"], "weight_decay": g["weight_decay"],
               "base_lr": g["lr"]} for g in optim.optimizer.param_groups]
    if sum(len(g["params"]) for g in groups) != len(names):
        raise RuntimeError("some SAM3 parameters are not in an optimizer group")
    return groups
