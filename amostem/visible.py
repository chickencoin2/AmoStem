from __future__ import annotations

import numpy as np
import torch


def visible_batch(image_t: torch.Tensor, visibles: list[np.ndarray], prompt: str,
                  device: str = "cuda"):
    import cv2
    from sam3.model.utils.misc import copy_data_to_device
    from sam3.train.data.collator import collate_fn_api
    from sam3.train.data.sam3_image_dataset import (
        Datapoint, FindQueryLoaded, Image, InferenceMetadata, Object)

    h, w = visibles[0].shape
    r = int(image_t.shape[-1])
    targets = []
    for v in visibles:
        seg = cv2.resize(v.astype(np.uint8), (r, r), interpolation=cv2.INTER_NEAREST) > 0
        if not seg.any():
            continue
        ys, xs = np.nonzero(v)
        x0, y0, x1, y1 = float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)
        box = torch.tensor([(x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h],
                           dtype=torch.float32)
        targets.append(Object(bbox=box, area=float(seg.sum()), object_id=len(targets), frame_index=0,
                           segment=torch.from_numpy(seg), is_crowd=False))
    meta = InferenceMetadata(coco_image_id=0, original_image_id=0, original_category_id=1,
                             original_size=(h, w), object_id=0, frame_index=0)
    query = FindQueryLoaded(query_text=prompt, image_id=0, object_ids_output=list(range(len(targets))),
                            is_exhaustive=True, query_processing_order=0, inference_metadata=meta)
    dp = Datapoint(find_queries=[query], images=[Image(data=image_t, objects=targets, size=(r, r))])
    batch = collate_fn_api([dp], dict_key="all", with_seg_masks=True)["all"]
    return copy_data_to_device(batch, torch.device(device), non_blocking=True)


def _upcast(out: dict) -> None:
    for k, v in list(out.items()):
        if torch.is_tensor(v) and v.is_floating_point() and v.dtype != torch.float32:
            out[k] = v.float()
    for aux in out.get("aux_outputs", []):
        _upcast(aux)


def visible_step(net, loss_fn, image_bgr: np.ndarray, visibles: list[np.ndarray], prompt: str,
                 scale: float) -> tuple[float, bool]:
    from PIL import Image as PILImage
    from sam3.model.model_misc import SAM3Output
    from sam3.train.loss.loss_fns import CORE_LOSS_KEY
    from torchvision.transforms import v2

    proc = net.processor
    pil = PILImage.fromarray(image_bgr[..., ::-1])
    image_t = proc.transform(v2.functional.to_image(pil).to(proc.device))
    batch = visible_batch(image_t, visibles, prompt, device=proc.device)
    with net.sam3_alone(train=True) as model:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            stages = model(batch)
        targets = [model.back_convert(t) for t in batch.find_targets]
        with SAM3Output.iteration_mode(
                stages, iter_mode=SAM3Output.IterMode.ALL_STEPS_PER_STAGE) as it:
            for stage in it:
                for out in stage:
                    _upcast(out)
        losses = loss_fn(stages, targets)
        core = losses.pop(CORE_LOSS_KEY)
        finite = bool(torch.isfinite(core))
        if finite:
            (core * scale).backward()
    return float(core.detach()), finite
