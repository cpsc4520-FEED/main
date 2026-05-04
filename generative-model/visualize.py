"""
visualize.py — diagnostic figures for the latent DDPM.

Subcommands:
    gallery              — real vs synthetic time-domain scans, per class
    denoise-trajectory   — z_T → ẑ₀ at intermediate timesteps, decoded
    latent-pca           — 2-D PCA of real vs synthetic latents (per-class)
    loss-curve           — training loss curve from the saved JSON

Usage:
    python generative-model/visualize.py gallery --K 150 \\
        --ckpt generative-model/checkpoints/K150_mid_ema_step50000.pt
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from typing import Optional

import numpy as np
import torch
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN_DIR = os.path.dirname(os.path.abspath(__file__))
if GEN_DIR not in sys.path:
    sys.path.insert(0, GEN_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from data.utils import MimicDataset  # noqa: E402

from config import (  # noqa: E402
    CKPT_DIR, FIG_DIR, CLASS_NAMES, OUT_FS, MAX_LENGTH_SEC, SCAN_LEN,
    pick_device, split_path, stats_path,
)
from latents import LatentDataset  # noqa: E402
from sample import load_ckpt  # noqa: E402
from ae_loader import load_frozen_ae  # noqa: E402


# ---------- shared helpers ----------------------------------------------------
def _time_axis(n: int = SCAN_LEN, fs: int = OUT_FS):
    return np.arange(n) / fs


def _latest_ckpt(K: int, prefix: Optional[str] = None) -> Optional[str]:
    candidates = []
    for f in os.listdir(CKPT_DIR):
        if "_ema_" in f and f.endswith(".pt") and f"K{K}_" in f:
            if prefix is None or f.startswith(prefix):
                candidates.append(os.path.join(CKPT_DIR, f))
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def _real_scans_for_class(K: int, ch: int, n: int = 5):
    """Return n raw 1500-D scans where class `ch` is positive (from train split)."""
    raw_ds = MimicDataset(out_fs=OUT_FS, length=MAX_LENGTH_SEC, return_if_short=False)
    with open(split_path()) as f:
        split = json.load(f)
    ds_tr = LatentDataset(K, "train")
    Y = ds_tr.Y.numpy()
    pos_positions = np.where(Y[:, ch] > 0)[0][:n]
    out = []
    for p in pos_positions:
        scan_idx = split["scan_indices"][split["train"][p]]
        scan, _ = raw_ds[scan_idx]
        out.append(scan)
    if not out:
        return torch.zeros(0, SCAN_LEN)
    return torch.stack(out, dim=0)


# ---------- gallery -----------------------------------------------------------
@torch.no_grad()
def cmd_gallery(args):
    device = pick_device()
    K = args.K
    ckpt = args.ckpt or _latest_ckpt(K)
    assert ckpt, "no ckpt found — pass --ckpt"
    print(f"[gallery] using ckpt {ckpt}")

    model, diff, K_ck, cfg = load_ckpt(ckpt, device)
    assert K_ck == K
    ae = load_frozen_ae(K, device)
    stats = torch.load(stats_path(K), map_location=device, weights_only=False)
    mean, std = stats["mean"].to(device), stats["std"].to(device)

    n = args.per_class
    fig, axes = plt.subplots(len(CLASS_NAMES), 2 * n, figsize=(2 * n * 1.6, len(CLASS_NAMES) * 1.6))
    t = _time_axis()
    for r, name in enumerate(CLASS_NAMES):
        # real
        real = _real_scans_for_class(K, r, n=n)
        for c in range(n):
            ax = axes[r, c]
            if c < real.shape[0]:
                ax.plot(t, real[c].numpy(), color="black", linewidth=0.7)
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(f"{name}\nreal", fontsize=8)
        # synthetic
        y_b = torch.zeros(n, len(CLASS_NAMES), device=device)
        y_b[:, r] = 1.0
        z0_norm = diff.ddim_sample(model, y_b, steps=args.steps, cfg_scale=args.cfg)
        x_hat = ae.decode(z0_norm * std + mean).cpu().numpy()
        for c in range(n):
            ax = axes[r, n + c]
            ax.plot(t, x_hat[c], color="C0", linewidth=0.7)
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel("synthetic", fontsize=8)
    plt.suptitle(f"Real vs synthetic scans  (K={K}, CFG={args.cfg}, DDIM={args.steps})", fontsize=10)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, f"gallery_K{K}.png")
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"[gallery] saved {out}")


# ---------- denoise trajectory -------------------------------------------------
@torch.no_grad()
def cmd_denoise_trajectory(args):
    device = pick_device()
    K = args.K
    ckpt = args.ckpt or _latest_ckpt(K)
    assert ckpt, "no ckpt found — pass --ckpt"
    print(f"[trajectory] using ckpt {ckpt}")
    model, diff, _, _ = load_ckpt(ckpt, device)
    ae = load_frozen_ae(K, device)
    stats = torch.load(stats_path(K), map_location=device, weights_only=False)
    mean, std = stats["mean"].to(device), stats["std"].to(device)

    # one example per class
    Y = torch.eye(len(CLASS_NAMES), device=device)
    traj = diff.ddim_sample(model, Y, steps=args.steps, cfg_scale=args.cfg, return_trajectory=True)
    # traj: (steps+1, n_classes, K)  — pick 8 evenly spaced time slices
    n_show = 8
    idx = np.linspace(0, traj.shape[0] - 1, n_show).round().astype(int)

    fig, axes = plt.subplots(len(CLASS_NAMES), n_show, figsize=(2.0 * n_show, 1.6 * len(CLASS_NAMES)))
    t = _time_axis()
    for r, name in enumerate(CLASS_NAMES):
        for c, k in enumerate(idx):
            z = traj[k, r].unsqueeze(0)  # (1, K)
            x = ae.decode(z * std + mean).squeeze(0).cpu().numpy()
            ax = axes[r, c]
            ax.plot(t, x, color="C2", linewidth=0.7)
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(name, fontsize=8)
            if r == 0:
                ax.set_title(f"step {k}", fontsize=8)
    plt.suptitle(f"DDIM denoising trajectory  (K={K}, total {args.steps} steps)", fontsize=10)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, f"denoise_trajectory_K{K}.png")
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"[trajectory] saved {out}")


# ---------- latent PCA --------------------------------------------------------
@torch.no_grad()
def cmd_latent_pca(args):
    from sklearn.decomposition import PCA
    device = pick_device()
    K = args.K
    ckpt = args.ckpt or _latest_ckpt(K)
    assert ckpt, "no ckpt found — pass --ckpt"
    model, diff, _, _ = load_ckpt(ckpt, device)
    stats = torch.load(stats_path(K), map_location=device, weights_only=False)
    mean, std = stats["mean"].to(device), stats["std"].to(device)

    # real latents (training set) — per class
    ds = LatentDataset(K, "train")
    Z_real = ds.Z_raw.numpy()
    Y_real = ds.Y.numpy()

    # synthetic latents
    n_per = args.per_class
    Z_syn_list = []
    Y_syn_list = []
    for c in range(len(CLASS_NAMES)):
        y_b = torch.zeros(n_per, len(CLASS_NAMES), device=device)
        y_b[:, c] = 1.0
        z0_norm = diff.ddim_sample(model, y_b, steps=args.steps, cfg_scale=args.cfg)
        z0 = (z0_norm * std + mean).cpu().numpy()
        Z_syn_list.append(z0)
        Y_syn_list.append(np.full(n_per, c))
    Z_syn = np.concatenate(Z_syn_list, axis=0)
    Y_syn = np.concatenate(Y_syn_list, axis=0)

    pca = PCA(n_components=2).fit(np.concatenate([Z_real, Z_syn], axis=0))
    R = pca.transform(Z_real)
    S = pca.transform(Z_syn)

    fig, axes = plt.subplots(1, len(CLASS_NAMES) + 1, figsize=(3 * (len(CLASS_NAMES) + 1), 3))
    # combined
    ax = axes[0]
    ax.scatter(R[:, 0], R[:, 1], s=4, alpha=0.2, color="black", label="real")
    ax.scatter(S[:, 0], S[:, 1], s=8, alpha=0.4, color="C0", label="synthetic")
    ax.legend(fontsize=8); ax.set_title("all classes", fontsize=9)
    for c, name in enumerate(CLASS_NAMES):
        ax = axes[c + 1]
        m_real = Y_real[:, c] > 0
        m_syn = Y_syn == c
        ax.scatter(R[m_real, 0], R[m_real, 1], s=4, alpha=0.3, color="black", label="real")
        ax.scatter(S[m_syn, 0], S[m_syn, 1], s=8, alpha=0.5, color=f"C{c}", label="synth")
        ax.set_title(name, fontsize=9); ax.legend(fontsize=7)
    plt.suptitle(f"Latent PCA (K={K})", fontsize=10)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, f"latent_pca_K{K}.png")
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"[latent-pca] saved {out}")


# ---------- loss curve --------------------------------------------------------
def cmd_loss_curve(args):
    K = args.K
    pat = f"K{K}_{args.preset}_loss_log.json"
    path = os.path.join(CKPT_DIR, pat)
    if not os.path.isfile(path):
        # try any matching
        for f in os.listdir(CKPT_DIR):
            if f.endswith("_loss_log.json") and f"K{K}_" in f:
                path = os.path.join(CKPT_DIR, f)
                break
    print(f"[loss-curve] {path}")
    log = json.load(open(path))
    train_steps = [e["step"] for e in log if "loss" in e]
    train_loss = [e["loss"] for e in log if "loss" in e]
    val_steps = [e["step"] for e in log if "val_loss" in e]
    val_loss = [e["val_loss"] for e in log if "val_loss" in e]
    plt.figure(figsize=(6, 3.5))
    plt.plot(train_steps, train_loss, label="train", color="C0")
    if val_loss:
        plt.plot(val_steps, val_loss, "o-", label="val", color="C3")
    plt.xlabel("step"); plt.ylabel("MSE")
    plt.title(f"DDPM training loss (K={K}, {args.preset})")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    out = os.path.join(FIG_DIR, f"loss_K{K}_{args.preset}.png")
    plt.savefig(out, dpi=140)
    print(f"[loss-curve] saved {out}")


# ---------- main --------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gallery", "denoise-trajectory", "latent-pca", "loss-curve"])
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--per-class", type=int, default=5)
    ap.add_argument("--preset", default="mid")
    args = ap.parse_args()
    {
        "gallery": cmd_gallery,
        "denoise-trajectory": cmd_denoise_trajectory,
        "latent-pca": cmd_latent_pca,
        "loss-curve": cmd_loss_curve,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
