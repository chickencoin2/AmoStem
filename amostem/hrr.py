from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HQ_CHANNELS = 32
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class LayerNorm2d(nn.Module):
    def __init__(self, c: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


def _up4(c_in: int, c_mid: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.ConvTranspose2d(c_in, c_mid, 2, 2), LayerNorm2d(c_mid), nn.GELU(),
                         nn.ConvTranspose2d(c_mid, c_out, 2, 2))


class HQP(nn.Module):
    def __init__(self, c_vit: int = 1024, c_mid: int = 256, c_out: int = HQ_CHANNELS,
                 blocks: tuple[int, int] = (7, 31)) -> None:
        super().__init__()
        self.early, self.final = blocks
        self.compress_early = _up4(c_vit, c_mid, c_out)
        self.encode_final = _up4(c_vit, c_mid, c_out)
        self._stash: dict[int, torch.Tensor] = {}
        self._handles: list = []

    def attach(self, trunk: nn.Module) -> None:
        self.detach()
        for d in (self.early, self.final):
            self._handles.append(trunk.blocks[d].register_forward_hook(self._keep(d)))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def _keep(self, d: int):
        def hook(_m, _inp, out):
            self._stash[d] = out
        return hook

    def forward(self) -> torch.Tensor:
        early, final = self._stash.pop(self.early), self._stash.pop(self.final)
        with torch.autocast(device_type=early.device.type, enabled=False):
            return (self.compress_early(early.float().permute(0, 3, 1, 2))
                    + self.encode_final(final.float().permute(0, 3, 1, 2)))


def _block(c_in: int, c_out: int, k: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, k, padding=k // 2), nn.GELU(),
                         nn.Conv2d(c_out, c_out, k, padding=k // 2), nn.GELU())


class HRR(nn.Module):
    def __init__(self, pretrained: bool = False, hq_channels: int = HQ_CHANNELS, k: int = 5) -> None:
        super().__init__()
        import timm
        from timm.layers import freeze_batch_norm_2d

        r = timm.create_model("resnet18", pretrained=pretrained)
        self.conv1 = r.conv1
        self.bn1 = freeze_batch_norm_2d(r.bn1)
        self.act1 = r.act1
        self.maxpool = r.maxpool
        self.layer1 = freeze_batch_norm_2d(r.layer1)
        self.full = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.GELU())
        self.d4 = _block(64 + 2, 64, k)
        self.d2 = _block(64 + 64, 32, k)
        self.d1 = _block(32 + 16 + 2, 16, k)
        self.out = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.hq_inject = nn.Conv2d(hq_channels, 64, 1)
        nn.init.zeros_(self.hq_inject.weight)
        nn.init.zeros_(self.hq_inject.bias)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, logits: torch.Tensor, image_bgr: np.ndarray, visible: np.ndarray,
                hq: torch.Tensor) -> torch.Tensor:
        dev = logits.device
        h, w = logits.shape[-2:]
        rgb = torch.from_numpy(np.ascontiguousarray(image_bgr[..., ::-1])).to(dev)
        rgb = rgb.permute(2, 0, 1)[None].float() / 255.0
        z = (rgb - self.mean) / self.std
        vis = torch.from_numpy(visible.astype(np.float32))[None, None].to(dev)
        cond = torch.cat([torch.sigmoid(logits), vis], dim=1)

        s2 = self.act1(self.bn1(self.conv1(z)))
        s4 = self.layer1(self.maxpool(s2))
        s4 = s4 + self.hq_inject(F.interpolate(hq, s4.shape[-2:], mode="bilinear",
                                               align_corners=False))
        y = self.d4(torch.cat([s4, F.interpolate(cond, s4.shape[-2:], mode="area")], dim=1))
        y = F.interpolate(y, s2.shape[-2:], mode="bilinear", align_corners=False)
        y = self.d2(torch.cat([y, s2], dim=1))
        y = F.interpolate(y, (h, w), mode="bilinear", align_corners=False)
        y = self.d1(torch.cat([y, self.full(z), cond], dim=1))
        return logits + self.out(y)
