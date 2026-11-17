from __future__ import annotations

import torch
import torch.nn.functional as F

BCE_WEIGHT = 10.0


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(logits).flatten(1)
    t = target.flatten(1).to(p.dtype)
    inter = (p * t).sum(1)
    return (1.0 - (2.0 * inter + eps) / (p.sum(1) + t.sum(1) + eps)).mean()


def _soft_erode(x: torch.Tensor) -> torch.Tensor:
    return torch.min(-F.max_pool2d(-x, (3, 1), 1, (1, 0)), -F.max_pool2d(-x, (1, 3), 1, (0, 1)))


def _soft_open(x: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(_soft_erode(x), 3, 1, 1)


def soft_skeleton(x: torch.Tensor, iters: int = 10) -> torch.Tensor:
    skel = F.relu(x - _soft_open(x))
    for _ in range(iters):
        x = _soft_erode(x)
        delta = F.relu(x - _soft_open(x))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def cldice_loss(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1.0,
                iters: int = 10) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    mask = target.to(prob.dtype)
    skel_prob, skel_mask = soft_skeleton(prob, iters), soft_skeleton(mask, iters)
    precision = (torch.sum(skel_prob * mask) + smooth) / (torch.sum(skel_prob) + smooth)
    sensitivity = (torch.sum(skel_mask * prob) + smooth) / (torch.sum(skel_mask) + smooth)
    return 1.0 - 2.0 * (precision * sensitivity) / (precision + sensitivity)


def seg_loss(logits: torch.Tensor, target: torch.Tensor, cldice_alpha: float = 0.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target.to(logits.dtype))
    region = dice_loss(logits, target)
    if cldice_alpha > 0:
        region = (1.0 - cldice_alpha) * region + cldice_alpha * cldice_loss(logits, target)
    return region + BCE_WEIGHT * bce
