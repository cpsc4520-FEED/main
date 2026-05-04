"""
ae_loader.py — load Elias's frozen autoencoder for a given bottleneck K.

The AE class is defined in `embeddings/ae_embedding.py` and was pretrained by Elias
on raw 1500-D MIMIC scans (25 Hz × 60 s). We freeze it and use it as a deterministic
encoder/decoder around our diffusion model.
"""
from __future__ import annotations
import os
import sys

import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from embeddings.ae_embedding import AE  # noqa: E402

from config import ae_ckpt_path, SCAN_LEN  # noqa: E402


def load_frozen_ae(K: int, device: torch.device) -> AE:
    """Return a frozen, eval-mode AE on `device` with bottleneck K."""
    model = AE(
        bottleneck=K,
        activation=F.relu,
        hidden_size=1000,
        hidden_layers=1,
        in_len=SCAN_LEN,
    )
    ckpt_path = ae_ckpt_path(K)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"AE checkpoint not found at {ckpt_path} — expected one of "
            "{50,75,100,125,150}b_RELUa_1000hs_1hl_ae.pth in embeddings/."
        )
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)
    return model


@torch.no_grad()
def encode_batch(ae: AE, x: torch.Tensor) -> torch.Tensor:
    """x: (B, 1500) float32 -> z: (B, K) float32"""
    return ae.encode(x)


@torch.no_grad()
def decode_batch(ae: AE, z: torch.Tensor) -> torch.Tensor:
    """z: (B, K) float32 -> x: (B, 1500) float32"""
    return ae.decode(z)
