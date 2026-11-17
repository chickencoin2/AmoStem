from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from amostem.ocga import BLOCKS


class LFA(nn.Module):
    def __init__(self, c: int, reduction: int = 16) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(c, c // reduction), nn.ReLU(inplace=True),
                                 nn.Linear(c // reduction, c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.mlp(x.amax((2, 3))) + self.mlp(x.mean((2, 3))))


class EncoderLayer(nn.Module):
    def __init__(self, c: int, heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.n1 = nn.LayerNorm(c)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)
        self.n2 = nn.LayerNorm(c)
        h = int(c * mlp_ratio)
        self.fc = nn.Sequential(nn.Linear(c, h), nn.LeakyReLU(inplace=True), nn.Linear(h, c))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        q = self.n1(t)
        t = t + self.attn(q, q, q, need_weights=False)[0]
        return t + self.fc(self.n2(t))


class FusionUnit(nn.Module):
    def __init__(self, c: int, n: int, heads: int = 8, mlp_ratio: float = 2.0,
                 reduction: int = 16) -> None:
        super().__init__()
        self.n = n
        self.lfa = LFA(c, reduction)
        self.enc = EncoderLayer(c, heads, mlp_ratio)
        self.fuse = nn.Conv2d(n * c, c, 1)

    def forward(self, xs: list[torch.Tensor]) -> torch.Tensor:
        m = self.enc(torch.stack([self.lfa(x) for x in xs], 1))
        xs = [x * m[:, i, :, None, None] + x for i, x in enumerate(xs)]
        return self.fuse(torch.cat(xs, 1))


class CLF(nn.Module):
    def __init__(self, c: int = 1024, depths: tuple[int, ...] = BLOCKS) -> None:
        super().__init__()
        self.depths = depths
        self.unit = FusionUnit(c, len(depths))
        nn.init.zeros_(self.unit.fuse.weight)
        nn.init.zeros_(self.unit.fuse.bias)
        self._stash: dict[int, torch.Tensor] = {}
        self._handles: list = []

    def attach(self, trunk: nn.Module) -> None:
        self.detach()
        for d in self.depths[:-1]:
            self._handles.append(trunk.blocks[d].register_forward_hook(self._keep(d)))
        self._handles.append(trunk.blocks[self.depths[-1]].register_forward_hook(self._fuse))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def _keep(self, d: int):
        def hook(_m, _inp, out):
            self._stash[d] = out
        return hook

    def _fuse(self, _m, _inp, out):
        xs = [self._stash.pop(d) for d in self.depths[:-1]] + [out]
        with torch.autocast(device_type=out.device.type, enabled=False):
            delta = self.unit([x.float().permute(0, 3, 1, 2) for x in xs])
        return out + delta.permute(0, 2, 3, 1).to(out.dtype)


class LayerScale2d(nn.Module):
    def __init__(self, channels: int, init_value: float) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.full((channels,), float(init_value)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma.view(1, -1, 1, 1)


class Scal3D(nn.Module):
    def __init__(self, c_in: tuple[int, int, int], c: int, slope: float = 0.01,
                 pool_k: int = 1) -> None:
        super().__init__()
        self.proj = nn.ModuleList(
            nn.Identity() if (i == 0 and ci == c) else nn.Conv2d(ci, c, 1)
            for i, ci in enumerate(c_in))
        self.conv3d = nn.Conv3d(c, c, kernel_size=(1, 1, 1))
        self.bn3d = nn.BatchNorm3d(c)
        self.act = nn.LeakyReLU(slope, inplace=True)
        self.pool = nn.MaxPool3d(kernel_size=(3, pool_k, pool_k), stride=1,
                                 padding=(0, pool_k // 2, pool_k // 2))

    def forward(self, ps: list[torch.Tensor]) -> torch.Tensor:
        size = ps[0].shape[-2:]
        fs = [self.proj[0](ps[0])] + [F.interpolate(self.proj[i](p), size=size, mode="nearest")
                                      for i, p in enumerate(ps[1:], 1)]
        f = torch.stack(fs, 2)
        return self.pool(self.act(self.bn3d(self.conv3d(f)))).squeeze(2)


class MS3D(nn.Module):
    def __init__(self, c: int = 256) -> None:
        super().__init__()
        self.s3d = Scal3D((c, c, c), c)
        self.ls = LayerScale2d(c, 1e-6)

    def forward(self, fpn: list[torch.Tensor]) -> list[torch.Tensor]:
        f0 = fpn[0]
        with torch.autocast(device_type=f0.device.type, enabled=False):
            d = self.ls(self.s3d([t.float() for t in fpn[:3]]))
        return [f0 + d.to(f0.dtype)] + list(fpn[1:])
