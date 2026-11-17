from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from amostem.ocga import BLOCKS, GRID, AdaptedBlock, AdapterContext, attach_ocga
from amostem.fusion import CLF, MS3D
from amostem.hrr import HQP, HRR
from amostem.sam3_setup import build_sam3, install_presence_clamp, use_plain_mlp
from amostem.srh import SRH

RESOLUTION = 1008


@dataclass
class Detection:
    visible: np.ndarray
    score: float
    amodal_prob: np.ndarray


class _ImageCache:
    def __init__(self) -> None:
        self.image: torch.Tensor | None = None
        self.feat: torch.Tensor | None = None
        self.texts: dict[str, dict] = {}

    def clear(self) -> None:
        self.image, self.feat, self.texts = None, None, {}

    @contextmanager
    def replay(self, net: "AmoStem", image: torch.Tensor):
        if torch.is_grad_enabled():
            self.clear()
            yield
            return
        trunk = net.trunk
        k = next((i for i, blk in enumerate(trunk.blocks) if isinstance(blk, AdaptedBlock)), None)
        if k is None:
            yield
            return
        inner = trunk.blocks[k].block
        hit = (self.image is not None and self.image.shape == image.shape
               and self.image.device == image.device and torch.equal(self.image, image))
        if hit:
            mods = list(trunk.blocks[:k]) + [inner]
            saved = [m.__dict__.get("forward") for m in mods]
            for blk in trunk.blocks[:k]:
                blk.forward = lambda x: x
            inner.forward = lambda x: self.feat.clone()
            try:
                yield
            finally:
                for m, f in zip(mods, saved):
                    if f is None:
                        del m.forward
                    else:
                        m.forward = f
            return

        def keep(_m, _inp, out):
            self.feat = out.detach().clone()

        h = inner.register_forward_hook(keep)
        try:
            yield
        finally:
            h.remove()
        self.image = image.clone()

    def text(self, net: "AmoStem", prompt: str) -> dict:
        if torch.is_grad_enabled():
            self.texts = {}
            return net.sam3.backbone.forward_text([prompt], device=net.device)
        if prompt not in self.texts:
            self.texts[prompt] = net.sam3.backbone.forward_text([prompt], device=net.device)
        return dict(self.texts[prompt])


class AmoStem(nn.Module):
    def __init__(self, sam3_checkpoint: str | None = None, pretrained_hrr: bool = False,
                 device: str = "cuda", det_threshold: float = 0.5) -> None:
        super().__init__()
        from sam3.model.sam3_image_processor import Sam3Processor

        use_plain_mlp()
        sam3 = build_sam3(sam3_checkpoint)
        self.ctx = AdapterContext()
        attach_ocga(sam3.backbone.vision_backbone.trunk, self.ctx)
        sam3.to(device)
        self.sam3 = sam3
        self.device = device
        self.processor = Sam3Processor(sam3, resolution=RESOLUTION, device=device,
                                       confidence_threshold=det_threshold)
        self.hrr = HRR(pretrained=pretrained_hrr).to(device)
        self.clf = CLF().to(device)
        self.clf.attach(self.trunk)
        self.ms3d = MS3D().to(device)
        self.srh = SRH().to(device)
        self.hqp = HQP().to(device)
        self.hqp.attach(self.trunk)
        install_presence_clamp(self.sam3)
        self.sam3.eval()
        self._cache = _ImageCache()

    @property
    def trunk(self) -> nn.Module:
        return self.sam3.backbone.vision_backbone.trunk

    def heads(self) -> list[nn.Module]:
        return [self.hrr, self.srh, self.clf, self.ms3d, self.hqp]

    def module_parameters(self) -> list[nn.Parameter]:
        params = [p for n, p in self.sam3.named_parameters() if "adapter" in n]
        for head in self.heads():
            params += [p for p in head.parameters() if p.requires_grad]
        return params

    def train(self, mode: bool = True):
        self.training = mode
        for head in self.heads():
            head.train(mode)
        return self

    def checkpoint_blocks(self) -> int:
        from torch.utils.checkpoint import checkpoint

        n = 0
        for i, blk in enumerate(self.trunk.blocks):
            if i in BLOCKS or getattr(blk, "_amostem_ckpt", False):
                continue
            orig = blk.forward

            def fwd(x, _orig=orig, _blk=blk):
                if torch.is_grad_enabled() and not _blk.training:
                    return checkpoint(_orig, x, use_reentrant=False)
                return _orig(x)

            blk.forward = fwd
            blk._amostem_ckpt = True
            n += 1
        return n

    @contextmanager
    def sam3_alone(self, train: bool = False):
        self.ctx.bypass = True
        self.clf.detach()
        self.hqp.detach()
        self.sam3.train(train)
        try:
            yield self.sam3
        finally:
            self.sam3.eval()
            self.clf.attach(self.trunk)
            self.hqp.attach(self.trunk)
            self.ctx.bypass = False

    def _set_cover(self, visible: np.ndarray) -> None:
        v = torch.from_numpy(np.ascontiguousarray(visible, dtype=np.float32))[None, None].to(self.device)
        self.ctx.cover = F.interpolate(v, (GRID, GRID), mode="area")

    def _encode(self, pil) -> dict:
        from torchvision.transforms import v2

        proc = self.processor
        width, height = pil.size
        image = v2.functional.to_image(pil).to(proc.device)
        image = proc.transform(image).unsqueeze(0)
        with self._cache.replay(self, image):
            backbone_out = self.sam3.backbone.forward_image(image)
        return {"original_height": height, "original_width": width, "backbone_out": backbone_out}

    def forward(self, image_bgr: np.ndarray, visible: np.ndarray, prompt: str = "stem") -> dict:
        from PIL import Image

        h, w = image_bgr.shape[:2]
        pil = Image.fromarray(image_bgr[..., ::-1])
        self._set_cover(visible)
        with torch.autocast(device_type=self.device.split(":")[0], dtype=torch.bfloat16):
            state = self._encode(pil)
            state["backbone_out"]["backbone_fpn"] = self.ms3d(state["backbone_out"]["backbone_fpn"])
            self.processor.reset_all_prompts(state)
            state["backbone_out"].update(self._cache.text(self, prompt))
            out = self.sam3.forward_grounding(
                backbone_out=state["backbone_out"],
                find_input=self.processor.find_stage,
                find_target=None,
                geometric_prompt=self.sam3._get_dummy_prompt(),
            )
        scores = (out["pred_logits"].float().sigmoid()
                  * out["presence_logit_dec"].float().sigmoid().unsqueeze(1)).squeeze(-1)[0]
        best = int(scores.argmax())
        logits = out["pred_masks"][0][best:best + 1].float()
        aux = [logits]
        logits = self.srh(state["backbone_out"]["backbone_fpn"], logits.unsqueeze(1))[:, 0]
        aux.append(logits)
        hq = self.hqp()
        logits = F.interpolate(logits.unsqueeze(1), (h, w), mode="bilinear", align_corners=False)
        logits = self.hrr(logits, image_bgr, visible, hq)
        aux = [F.interpolate(a.unsqueeze(1), (h, w), mode="bilinear", align_corners=False)
               for a in aux]
        return {"logits": logits, "aux_logits": aux, "score": float(scores[best].detach())}

    @torch.no_grad()
    def detect(self, image_bgr: np.ndarray, prompt: str = "stem",
               threshold: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        from PIL import Image

        proc = self.processor
        th = proc.confidence_threshold if threshold is None else threshold
        h, w = image_bgr.shape[:2]
        pil = Image.fromarray(image_bgr[..., ::-1])
        with self.sam3_alone(train=False) as model:
            with torch.autocast(device_type=self.device.split(":")[0], dtype=torch.bfloat16):
                state = self._encode(pil)
                proc.reset_all_prompts(state)
                state["backbone_out"].update(self._cache.text(self, prompt))
                out = model.forward_grounding(backbone_out=state["backbone_out"],
                                              find_input=proc.find_stage, find_target=None,
                                              geometric_prompt=model._get_dummy_prompt())
        probs = (out["pred_logits"].float().sigmoid()
                 * out["presence_logit_dec"].float().sigmoid().unsqueeze(1)).squeeze(-1)[0]
        keep = probs > th
        if not bool(keep.any()):
            return np.zeros((0, h, w), bool), np.zeros(0, np.float32)
        masks = F.interpolate(out["pred_masks"][0][keep].float().unsqueeze(1), (h, w),
                              mode="bilinear", align_corners=False)[:, 0].sigmoid() > 0.5
        masks, scores = masks.cpu().numpy(), probs[keep].cpu().numpy()
        nonempty = masks.reshape(len(masks), -1).any(1)
        return masks[nonempty], scores[nonempty]

    @torch.no_grad()
    def predict(self, image_bgr: np.ndarray, prompt: str = "stem",
                threshold: float | None = None) -> list[Detection]:
        masks, scores = self.detect(image_bgr, prompt, threshold)
        dets = []
        for m, s in zip(masks, scores):
            out = self(image_bgr, m, prompt)
            dets.append(Detection(visible=m, score=float(s),
                                  amodal_prob=torch.sigmoid(out["logits"])[0, 0].float().cpu().numpy()))
        return dets


def load_amostem(weights: str, device: str = "cuda", det_threshold: float = 0.5) -> AmoStem:
    blob = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    net = AmoStem(sam3_checkpoint=None, pretrained_hrr=False, device=device,
                  det_threshold=det_threshold)
    net.load_state_dict(blob["model"], strict=True)
    net.eval()
    return net
