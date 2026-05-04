"""
config.py — single source of truth for hyperparameters of the latent DDPM generator.

Two presets are exposed: SMALL (smoke-test, ~minutes on CPU) and MID (overnight on
Apple-Silicon MPS). `get_config(preset, K)` returns a frozen-by-convention dict.
"""
from __future__ import annotations
import os
import torch


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN_DIR = os.path.join(REPO_ROOT, "generative-model")
CKPT_DIR = os.path.join(GEN_DIR, "checkpoints")
FIG_DIR = os.path.join(GEN_DIR, "figures")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


CLASS_NAMES = ["Pneumonia", "COPD_Asthma", "OtherLung", "HeartFailure"]
N_CLASSES = len(CLASS_NAMES)
SCAN_LEN = 1500
OUT_FS = 25
MAX_LENGTH_SEC = 60
SEED = 42

VALID_K = (50, 75, 100, 125, 150)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ae_ckpt_path(K: int) -> str:
    if K not in VALID_K:
        raise ValueError(f"K must be one of {VALID_K}, got {K}")
    return os.path.join(REPO_ROOT, "embeddings", f"{K}b_RELUa_1000hs_1hl_ae.pth")


def latents_path(K: int) -> str:
    return os.path.join(CKPT_DIR, f"latents_K{K}.pt")


def split_path() -> str:
    return os.path.join(CKPT_DIR, "split.json")


def stats_path(K: int) -> str:
    return os.path.join(CKPT_DIR, f"latent_stats_K{K}.pt")


PRESETS = {
    # Tiny smoke test — runs end-to-end in ~1–2 min on CPU/MPS.
    "smoke": dict(
        T=200,
        beta_start=1e-4, beta_end=2e-2, schedule="linear",
        base_ch=32, ch_mults=(1, 2, 2),
        time_emb=128, class_emb=128,
        attn_at_bottleneck=True,
        batch=64, lr=2e-4, steps=300,
        ema=0.999, cfg_drop=0.1, grad_clip=1.0,
        ddim_steps=25, cfg_scale=1.5,
        log_every=20, val_every=150, ckpt_every=150,
    ),
    # Overnight on Mac. ~3–8M params, ~50k steps, ~1–2h on M-series MPS.
    "mid": dict(
        T=1000,
        beta_start=1e-4, beta_end=2e-2, schedule="linear",
        base_ch=64, ch_mults=(1, 2, 4),
        time_emb=256, class_emb=256,
        attn_at_bottleneck=True,
        batch=256, lr=1e-4, steps=50_000,
        ema=0.999, cfg_drop=0.1, grad_clip=1.0,
        ddim_steps=100, cfg_scale=2.0,
        log_every=100, val_every=5_000, ckpt_every=5_000,
    ),
    # Cluster-class config — bigger UNet + longer training. Used on YCRC.
    "full": dict(
        T=1000,
        beta_start=1e-4, beta_end=2e-2, schedule="linear",
        base_ch=96, ch_mults=(1, 2, 4),
        time_emb=384, class_emb=384,
        attn_at_bottleneck=True,
        batch=512, lr=1e-4, steps=200_000,
        ema=0.9995, cfg_drop=0.1, grad_clip=1.0,
        ddim_steps=200, cfg_scale=2.5,
        log_every=200, val_every=10_000, ckpt_every=10_000,
    ),
}


def get_config(preset: str = "mid", K: int = 150) -> dict:
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {list(PRESETS)}, got {preset}")
    cfg = dict(PRESETS[preset])
    cfg["preset"] = preset
    cfg["K"] = K
    cfg["n_classes"] = N_CLASSES
    cfg["class_names"] = list(CLASS_NAMES)
    cfg["seed"] = SEED
    cfg["device"] = pick_device()
    cfg["ae_ckpt"] = ae_ckpt_path(K)
    cfg["latents_path"] = latents_path(K)
    cfg["split_path"] = split_path()
    cfg["stats_path"] = stats_path(K)
    return cfg
