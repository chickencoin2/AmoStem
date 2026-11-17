from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

BLOCKS = (7, 15, 23, 31)
GRID = 72


def _rope_freqs(n: int, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (100.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    a = torch.arange(n, dtype=torch.float32)[:, None] * inv[None]
    a = torch.repeat_interleave(a, 2, dim=1)
    return a.cos(), a.sin()


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., 0::2], x[..., 1::2]
    rot = torch.stack([-x2, x1], -1).flatten(-2)
    return x * cos + rot * sin


class Rope2d(nn.Module):
    def __init__(self, head_dim: int, grid: int) -> None:
        super().__init__()
        if head_dim % 4:
            raise ValueError("head_dim must be a multiple of 4")
        cy, sy = _rope_freqs(grid, head_dim // 2)
        ys, xs = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
        ys, xs = ys.flatten(), xs.flatten()
        self.register_buffer("cos", torch.cat([cy[ys], cy[xs]], 1), persistent=False)
        self.register_buffer("sin", torch.cat([sy[ys], sy[xs]], 1), persistent=False)

    def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return _rotate(x, self.cos[idx], self.sin[idx])


class OCGALayer(nn.Module):
    def __init__(self, dim: int, heads: int, win: int, topk: int, grid: int,
                 mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.heads, self.win, self.topk, self.grid = heads, win, topk, grid
        self.side = grid // win
        self.norm = nn.LayerNorm(dim)
        self.occ_qkv = nn.Linear(dim, 3 * dim)
        self.lepe = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.occ_out = nn.Linear(dim, dim)
        self.con_q = nn.Linear(dim, dim)
        self.con_kv = nn.Linear(dim, 2 * dim)
        self.con_out = nn.Linear(dim, dim)
        self.rope = Rope2d(dim // heads, grid)
        self.gate = nn.Linear(3 * dim, 1)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))

    def regions(self, t: torch.Tensor) -> torch.Tensor:
        w, s = self.win, self.side
        return t.view(w, s, w, s, -1).permute(0, 2, 1, 3, 4).reshape(w * w, s * s, -1)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(*x.shape[:-1], self.heads, -1).transpose(-3, -2)

    def forward(self, t: torch.Tensor, work: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
        c = t.shape[-1]
        g = self.grid
        u = self.norm(t)

        q, k, v = self.occ_qkv(u).split(c, -1)
        qr, kr, vr = self.regions(q), self.regions(k), self.regions(v)
        q_win, k_win = qr.mean(1), kr.mean(1)
        logit = q_win[work].detach() @ k_win.detach().t() * c ** -0.5
        idx = logit.topk(self.topk, -1).indices
        ks = kr[idx].flatten(1, 2)
        vs = vr[idx].flatten(1, 2)
        a = F.scaled_dot_product_attention(self._heads(qr[work]), self._heads(ks), self._heads(vs))
        a = a.transpose(-3, -2).flatten(-2)
        lepe = self.lepe(v.t().reshape(1, c, g, g)).reshape(c, g * g).t()
        occ = self.occ_out(a + self.regions(lepe)[work]).flatten(0, 1)

        pos = torch.arange(g * g, device=t.device)
        wpos = self.regions(pos[:, None])[work].flatten()
        qc = self._heads(self.con_q(u[wpos]))
        kc, vc = self.con_kv(u[vis]).split(c, -1)
        qc, kc = self.rope(qc, wpos), self.rope(self._heads(kc), vis)
        con = F.scaled_dot_product_attention(qc, kc, self._heads(vc)).transpose(-3, -2).flatten(-2)
        con = self.con_out(con)

        gate = torch.sigmoid(self.gate(torch.cat([u[wpos], occ, con], -1)))
        tw = t[wpos] + gate * con + (1 - gate) * occ
        tw = tw + self.mlp(self.norm2(tw))
        return t.index_copy(0, wpos, tw)


class OCGA(nn.Module):
    def __init__(self, dim: int, width: int = 384, depth: int = 2, heads: int = 8, win: int = 8,
                 topk: int = 4, extra: int = 4, thr: float = 0.0, grid: int = GRID) -> None:
        super().__init__()
        if grid % win:
            raise ValueError(f"grid {grid} is not divisible by {win}")
        self.thr, self.win, self.extra, self.grid = thr, win, extra, grid
        self.side = grid // win
        self.embed = nn.Linear(dim, width)
        self.hidden_token = nn.Parameter(torch.zeros(width))
        self.visible_token = nn.Parameter(torch.zeros(width))
        nn.init.trunc_normal_(self.hidden_token, std=0.02)
        nn.init.trunc_normal_(self.visible_token, std=0.02)
        self.layers = nn.ModuleList(OCGALayer(width, heads, win, topk, grid) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def select(self, t: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        w, s = self.win, self.side
        reg = lambda z: z.view(w, s, w, s, -1).permute(0, 2, 1, 3, 4).reshape(w * w, s * s, -1)
        has_vis = reg(keep[:, None].float()).amax((1, 2)) > 0
        g = has_vis.view(w, w)
        rows, cols = g.any(1).nonzero().flatten(), g.any(0).nonzero().flatten()
        box = torch.zeros_like(g)
        box[rows.min():rows.max() + 1, cols.min():cols.max() + 1] = True
        fixed = F.max_pool2d(box[None, None].float(), 3, 1, 1)[0, 0].flatten() > 0
        first = self.layers[0]
        with torch.no_grad():
            u = first.norm(t)
            q, k, _ = first.occ_qkv(u).split(t.shape[-1], -1)
            score = reg(k).mean(1) @ q[keep].mean(0) * t.shape[-1] ** -0.5
        score = score.masked_fill(fixed, float("-inf"))
        n = min(self.extra, int((~fixed).sum()))
        extra = score.topk(n).indices if n > 0 else score.new_zeros(0, dtype=torch.long)
        return torch.cat([fixed.nonzero().flatten(), extra]).sort().values

    def forward(self, x: torch.Tensor, cover: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        outs = []
        with torch.autocast(device_type=x.device.type, enabled=False):
            for i in range(b):
                z = x[i].float().reshape(h * w, c)
                cov = cover[i].reshape(h * w)
                keep = cov > self.thr
                if not bool(keep.any()):
                    keep = torch.zeros_like(keep)
                    keep[cov.argmax()] = True
                kf = keep[:, None].float()
                t = self.embed(z) + kf * self.visible_token + (1 - kf) * self.hidden_token
                work = self.select(t, keep)
                vis = keep.nonzero().flatten()
                for layer in self.layers:
                    t = layer(t, work, vis)
                delta = self.out(self.norm(t))
                mask = torch.zeros(h * w, 1, device=x.device)
                pos = torch.arange(h * w, device=x.device)
                wpos = self.layers[0].regions(pos[:, None])[work].flatten()
                mask[wpos] = 1.0
                outs.append((delta * mask).reshape(h, w, c))
        return x + torch.stack(outs).to(x.dtype)


class AdapterContext:
    def __init__(self) -> None:
        self.cover: torch.Tensor | None = None
        self.bypass = False

    def get_cover(self, like: torch.Tensor) -> torch.Tensor:
        if self.cover is None:
            raise RuntimeError("visible mask cover is not set")
        b, h, w, _ = like.shape
        c = self.cover.to(device=like.device, dtype=torch.float32)
        if c.shape[-2:] != (h, w):
            raise ValueError(f"cover grid {tuple(c.shape[-2:])} does not match feature grid {(h, w)}")
        return c.expand(b, -1, -1, -1) if c.shape[0] != b else c


class AdaptedBlock(nn.Module):
    def __init__(self, block: nn.Module, adapter: nn.Module, ctx: AdapterContext) -> None:
        super().__init__()
        self.block = block
        self.adapter = adapter
        self.ctx = ctx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block(x)
        if self.ctx.bypass:
            return x
        return self.adapter(x, self.ctx.get_cover(x))


def attach_ocga(trunk: nn.Module, ctx: AdapterContext,
                    blocks: tuple[int, ...] = BLOCKS) -> list[nn.Module]:
    dim = int(trunk.pos_embed.shape[-1])
    adapters = []
    for i in blocks:
        adapter = OCGA(dim)
        block = trunk.blocks[i]
        p = next(block.parameters())
        adapter.to(device=p.device, dtype=p.dtype)
        trunk.blocks[i] = AdaptedBlock(block, adapter, ctx)
        adapters.append(adapter)
    return adapters
