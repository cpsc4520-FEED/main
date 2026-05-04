"""
model.py — ConditionalUNet1D, the denoising network.

Treats the K-dim latent as a 1-channel "signal" of length K (padded internally to a
multiple of 8 so 3 stages of stride-2 downsampling work cleanly). Conditioning on
(timestep, multi-hot class) is injected via FiLM scale/shift in every ResBlock.

Approximate parameter counts at default settings:
    base_ch=32 (smoke):   ~0.6 M
    base_ch=64 (mid):     ~3.2 M
    base_ch=96 (full):    ~7.2 M
"""
from __future__ import annotations
import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# -------- helpers -------------------------------------------------------------
def _gn(ch: int) -> nn.GroupNorm:
    """GroupNorm with a sensible group count for any channel size."""
    g = 8
    while ch % g != 0:
        g //= 2
        if g == 0:
            g = 1
            break
    return nn.GroupNorm(g, ch)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) long
        device = t.device
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10_000.0) * torch.arange(0, half, device=device, dtype=torch.float32) / half
        )
        args = t.float()[:, None] * freqs[None]
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class FiLM(nn.Module):
    """Per-channel affine modulation from a conditioning vector."""

    def __init__(self, cond_dim: int, ch: int):
        super().__init__()
        self.lin = nn.Linear(cond_dim, ch * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L), cond: (B, cond_dim)
        gamma, beta = self.lin(cond).chunk(2, dim=-1)
        return x * (1.0 + gamma[..., None]) + beta[..., None]


class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = _gn(in_ch)
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.film = FiLM(cond_dim, out_ch)
        self.norm2 = _gn(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.film(h, cond)
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention1D(nn.Module):
    """A small single-head self-attention over a 1D feature map."""

    def __init__(self, ch: int):
        super().__init__()
        self.norm = _gn(ch)
        self.qkv = nn.Conv1d(ch, ch * 3, kernel_size=1)
        self.proj = nn.Conv1d(ch, ch, kernel_size=1)
        self.scale = ch ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=1)  # each (B, C, L)
        attn = torch.einsum("bcL,bcl->bLl", q, k) * self.scale
        attn = attn.softmax(dim=-1)
        out = torch.einsum("bLl,bcl->bcL", attn, v)
        return x + self.proj(out)


class Downsample1D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample1D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


# -------- main model ----------------------------------------------------------
class ConditionalUNet1D(nn.Module):
    """1D UNet over a length-K latent (1 channel in/out).

    Args:
        K: latent dimensionality (any positive integer; padded internally to a
           multiple of 2**(len(ch_mults)-1) ).
        n_classes: number of conditioning classes (multi-hot input).
        base_ch: channel count at the highest resolution.
        ch_mults: channel multipliers per down/up stage. The first stage operates
                  at the input resolution; each subsequent stage halves L.
        time_emb_dim, class_emb_dim: dim of conditioning sub-embeddings.
        attn_at_bottleneck: insert a self-attention block at the bottleneck.
    """

    def __init__(
        self,
        K: int,
        n_classes: int = 4,
        base_ch: int = 64,
        ch_mults: Sequence[int] = (1, 2, 4),
        time_emb_dim: int = 256,
        class_emb_dim: int = 256,
        attn_at_bottleneck: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.K = K
        self.n_classes = n_classes
        self.n_stages = len(ch_mults)
        self.down_factor = 2 ** (self.n_stages - 1)
        # internal padded length: smallest multiple of `down_factor` that is >= K
        self.K_padded = ((K + self.down_factor - 1) // self.down_factor) * self.down_factor

        # conditioning
        cond_dim = time_emb_dim
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )
        self.class_proj = nn.Linear(n_classes, class_emb_dim)
        self.cond_proj = nn.Sequential(
            nn.Linear(time_emb_dim + class_emb_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

        # input: 1 channel
        self.in_conv = nn.Conv1d(1, base_ch, kernel_size=3, padding=1)

        # down path
        self.downs = nn.ModuleList()
        chs = [base_ch * m for m in ch_mults]  # e.g. (64, 128, 256)
        prev = base_ch
        self.skip_channels = []
        for i, ch in enumerate(chs):
            block = nn.ModuleDict({
                "rb1": ResBlock1D(prev, ch, cond_dim, dropout),
                "rb2": ResBlock1D(ch, ch, cond_dim, dropout),
            })
            if i < self.n_stages - 1:
                block["down"] = Downsample1D(ch)
            self.downs.append(block)
            self.skip_channels.append(ch)
            prev = ch

        # bottleneck
        bot_ch = chs[-1]
        self.mid_rb1 = ResBlock1D(bot_ch, bot_ch, cond_dim, dropout)
        self.mid_attn = SelfAttention1D(bot_ch) if attn_at_bottleneck else nn.Identity()
        self.mid_rb2 = ResBlock1D(bot_ch, bot_ch, cond_dim, dropout)

        # up path
        self.ups = nn.ModuleList()
        rev_chs = list(reversed(chs))
        for i, ch in enumerate(rev_chs):
            skip_ch = self.skip_channels[self.n_stages - 1 - i]
            block = nn.ModuleDict({
                "rb1": ResBlock1D(prev + skip_ch, ch, cond_dim, dropout),
                "rb2": ResBlock1D(ch, ch, cond_dim, dropout),
            })
            if i < self.n_stages - 1:
                block["up"] = Upsample1D(ch)
            self.ups.append(block)
            prev = ch

        # output
        self.out_norm = _gn(prev)
        self.out_conv = nn.Conv1d(prev, 1, kernel_size=3, padding=1)
        # zero-init the final conv so initial predictions are ~0 (stable)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    # --- conditioning utilities ----------
    def _build_cond(self, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # t: (B,) long, y: (B, n_classes) float
        t_emb = self.time_mlp(t)
        y_emb = self.class_proj(y)
        return self.cond_proj(torch.cat([t_emb, y_emb], dim=-1))

    # --- forward ----------
    def forward(self, z: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        z: (B, K) float — noisy latent
        t: (B,) long    — diffusion timestep
        y: (B, n_classes) float — multi-hot conditioning (zeros for unconditional)
        returns: (B, K) float — predicted noise ε̂
        """
        B, K = z.shape
        assert K == self.K, f"expected K={self.K}, got {K}"
        cond = self._build_cond(t, y)

        # to (B, 1, K_padded) — right-pad with zeros
        x = z.unsqueeze(1)
        if self.K_padded != K:
            x = F.pad(x, (0, self.K_padded - K))

        x = self.in_conv(x)

        # down path with skip collection
        skips = []
        for i, block in enumerate(self.downs):
            x = block["rb1"](x, cond)
            x = block["rb2"](x, cond)
            skips.append(x)
            if "down" in block:
                x = block["down"](x)

        # bottleneck
        x = self.mid_rb1(x, cond)
        x = self.mid_attn(x)
        x = self.mid_rb2(x, cond)

        # up path
        for i, block in enumerate(self.ups):
            skip = skips[self.n_stages - 1 - i]
            # spatial sizes match because Downsample preserves length=L/2 exactly
            # for our padded L; the corresponding skip was captured before downsample.
            if x.shape[-1] != skip.shape[-1]:
                # pad/crop to match (e.g. last skip)
                if x.shape[-1] < skip.shape[-1]:
                    x = F.pad(x, (0, skip.shape[-1] - x.shape[-1]))
                else:
                    x = x[..., : skip.shape[-1]]
            x = torch.cat([x, skip], dim=1)
            x = block["rb1"](x, cond)
            x = block["rb2"](x, cond)
            if "up" in block:
                x = block["up"](x)

        x = self.out_conv(F.silu(self.out_norm(x)))
        x = x.squeeze(1)
        if self.K_padded != K:
            x = x[:, :K]
        return x


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick smoke test
    for K, base_ch in [(50, 32), (75, 64), (100, 64), (125, 64), (150, 64)]:
        m = ConditionalUNet1D(K=K, n_classes=4, base_ch=base_ch)
        z = torch.randn(8, K)
        t = torch.randint(0, 1000, (8,))
        y = torch.randint(0, 2, (8, 4)).float()
        out = m(z, t, y)
        print(f"K={K} base_ch={base_ch}: out {tuple(out.shape)}  params {count_params(m)/1e6:.2f}M  K_pad={m.K_padded}")
