"""
sample.py — generate synthetic scans from a trained latent DDPM.

Pipeline:  noise z_T ──▶ DDIM reverse w/ CFG ──▶ ẑ₀ ──▶ denormalize ──▶ AE.decode ──▶ x̂

Usage:
    python generative-model/sample.py \\
        --K 150 \\
        --ckpt generative-model/checkpoints/K150_mid_ema_step50000.pt \\
        --n-per-class 500 \\
        --cfg 2.0 --steps 100 \\
        --out generative-model/checkpoints/synth_K150.pt

The output is a torch dict {'x': (N, 1500) float32, 'y': (N, 4) float32, 'z0': (N, K)}.
"""
from __future__ import annotations
import argparse
import os
import sys

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN_DIR = os.path.dirname(os.path.abspath(__file__))
if GEN_DIR not in sys.path:
    sys.path.insert(0, GEN_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from config import CKPT_DIR, CLASS_NAMES, N_CLASSES, get_config, pick_device, stats_path
from model import ConditionalUNet1D
from diffusion import Diffusion
from ae_loader import load_frozen_ae


def build_label_matrix(n_per_class: int, mode: str = "single") -> torch.Tensor:
    """
    Build a (N, n_classes) multi-hot label tensor for sampling.

    mode='single': N = n_per_class * n_classes — one positive class each.
    mode='paired': also include each pair (e.g. Pneumonia+HeartFailure).
    """
    n = N_CLASSES
    rows = []
    if mode in ("single", "paired"):
        for c in range(n):
            base = torch.zeros(n_per_class, n)
            base[:, c] = 1.0
            rows.append(base)
    if mode == "paired":
        for i in range(n):
            for j in range(i + 1, n):
                base = torch.zeros(n_per_class, n)
                base[:, i] = 1.0
                base[:, j] = 1.0
                rows.append(base)
    return torch.cat(rows, dim=0)


def load_ckpt(path: str, device: torch.device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    K = cfg["K"]
    model = ConditionalUNet1D(
        K=K, n_classes=cfg["n_classes"],
        base_ch=cfg["base_ch"], ch_mults=tuple(cfg["ch_mults"]),
        time_emb_dim=cfg["time_emb"], class_emb_dim=cfg["class_emb"],
        attn_at_bottleneck=cfg["attn_at_bottleneck"],
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    diff = Diffusion(
        T=cfg["T"], schedule=cfg["schedule"],
        beta_start=cfg["beta_start"], beta_end=cfg["beta_end"],
        device=device,
    )
    return model, diff, K, cfg


@torch.no_grad()
def sample(
    K: int,
    ckpt_path: str,
    n_per_class: int = 500,
    cfg_scale: float = 2.0,
    ddim_steps: int = 100,
    mode: str = "single",
    batch: int = 256,
    device: torch.device = None,
):
    device = device or pick_device()
    model, diff, K_ck, cfg = load_ckpt(ckpt_path, device)
    assert K_ck == K, f"ckpt K={K_ck} but --K {K}"
    ae = load_frozen_ae(K, device)
    stats = torch.load(stats_path(K), map_location=device, weights_only=False)
    mean = stats["mean"].to(device)
    std = stats["std"].to(device)

    Y = build_label_matrix(n_per_class, mode=mode).to(device)
    N = Y.shape[0]
    Z0 = torch.empty(N, K, device="cpu")
    X = torch.empty(N, 1500, device="cpu")

    print(f"[sample] N={N}  cfg={cfg_scale}  ddim_steps={ddim_steps}  mode={mode}")
    pos = 0
    while pos < N:
        b = min(batch, N - pos)
        y_b = Y[pos:pos + b]
        z0_norm = diff.ddim_sample(model, y_b, steps=ddim_steps, cfg_scale=cfg_scale)
        # denormalize and decode
        z0 = z0_norm * std + mean
        x_hat = ae.decode(z0)
        Z0[pos:pos + b] = z0.detach().cpu()
        X[pos:pos + b] = x_hat.detach().cpu()
        pos += b
        print(f"        {pos}/{N}")

    return X, Y.detach().cpu(), Z0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--ckpt", required=True, help="path to *_ema_step*.pt (or full ckpt)")
    ap.add_argument("--n-per-class", type=int, default=500)
    ap.add_argument("--cfg", type=float, default=2.0, help="classifier-free guidance scale")
    ap.add_argument("--steps", type=int, default=100, help="DDIM steps")
    ap.add_argument("--mode", default="single", choices=["single", "paired"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()

    device = pick_device()
    X, Y, Z0 = sample(
        K=args.K, ckpt_path=args.ckpt,
        n_per_class=args.n_per_class, cfg_scale=args.cfg,
        ddim_steps=args.steps, mode=args.mode, batch=args.batch, device=device,
    )
    out = args.out or os.path.join(CKPT_DIR, f"synth_K{args.K}.pt")
    torch.save({"x": X, "y": Y, "z0": Z0,
                "K": args.K, "cfg_scale": args.cfg, "ddim_steps": args.steps,
                "class_names": list(CLASS_NAMES)}, out)
    print(f"[sample] saved {out}  | x {tuple(X.shape)}  y {tuple(Y.shape)}")
    print(f"         per-class counts: {Y.sum(0).tolist()}")


if __name__ == "__main__":
    main()
