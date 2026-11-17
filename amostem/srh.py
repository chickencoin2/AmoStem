from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(1, c)


class ConvNormAct(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, padding=k // 2, bias=False)
        self.norm = _norm(c2)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


def _depthwise(c: int, kernel: tuple[int, int]) -> nn.Conv2d:
    return nn.Conv2d(c, c, kernel, padding=(kernel[0] // 2, kernel[1] // 2), groups=c)


class StripGate(nn.Module):
    def __init__(self, dim: int, length: int = 19, local: int = 5) -> None:
        super().__init__()
        self.local = _depthwise(dim, (local, local))
        self.horizontal = _depthwise(dim, (1, length))
        self.vertical = _depthwise(dim, (length, 1))
        self.mix = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.mix(self.vertical(self.horizontal(self.local(x))))


class StripLayer(nn.Module):
    def __init__(self, dim: int, expand: int = 4, length: int = 19, local: int = 5,
                 ffn_kernel: int = 3, init_scale: float = 1e-2) -> None:
        super().__init__()
        hidden = dim * expand
        self.gate_norm = _norm(dim)
        self.ffn_norm = _norm(dim)
        self.gate_in = nn.Conv2d(dim, dim, 1)
        self.gate = StripGate(dim, length, local)
        self.gate_out = nn.Conv2d(dim, dim, 1)
        self.ffn = nn.Sequential(nn.Conv2d(dim, hidden, 1),
                                 _depthwise(hidden, (ffn_kernel, ffn_kernel)),
                                 nn.GELU(), nn.Conv2d(hidden, dim, 1))
        self.gate_scale = nn.Parameter(torch.full((dim,), init_scale))
        self.ffn_scale = nn.Parameter(torch.full((dim,), init_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.gate_norm(x)
        y = self.gate_out(self.gate(F.gelu(self.gate_in(y)))) + y
        x = x + self.gate_scale.view(1, -1, 1, 1) * y
        return x + self.ffn_scale.view(1, -1, 1, 1) * self.ffn(self.ffn_norm(x))


class SRH(nn.Module):
    def __init__(self, c_in: int = 256, dim: int = 64, n_blocks: int = 2) -> None:
        super().__init__()
        self.feat_refine = nn.ModuleList(ConvNormAct(c_in, c_in, 1) for _ in range(2))
        self.feat_fuse = ConvNormAct(c_in + 1, dim, 3)
        self.blocks = nn.Sequential(*(StripLayer(dim) for _ in range(n_blocks)))
        self.out = nn.Conv2d(dim, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, fpn: list[torch.Tensor], logits: torch.Tensor) -> torch.Tensor:
        feat = fpn[0].float()
        for f, x in zip(self.feat_refine, fpn[1:]):
            feat = feat + F.interpolate(f(x.float()), size=feat.shape[-2:], mode="nearest")
        y = self.feat_fuse(torch.cat([feat, torch.sigmoid(logits)], dim=1))
        return logits + self.out(self.blocks(y))
