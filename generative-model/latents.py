"""
data.py — labels, patient-stratified splits, and a precomputed LatentDataset
that wraps Elias's frozen AE.

Pipeline:
    raw scan (1500-D) ── frozen AE encoder ──▶ latent z (K-D)
    z ── (z - mu) / sigma  (mu, sigma over train split only) ──▶ z_norm
    LatentDataset returns (z_norm, y) where y is multi-hot in R^4.

Run as a script to (re)build the cache:
    python generative-model/data.py --K 150
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from data.utils import MimicDataset, key as mimic_key  # noqa: E402

from config import (  # noqa: E402
    CKPT_DIR,
    CLASS_NAMES,
    N_CLASSES,
    OUT_FS,
    MAX_LENGTH_SEC,
    SCAN_LEN,
    SEED,
    latents_path,
    split_path,
    stats_path,
    pick_device,
)
from ae_loader import load_frozen_ae  # noqa: E402


# ----------------------------- labels -----------------------------------------
# Same predicates as `classifier.ipynb` cell 12 — keep in lock-step with the
# downstream classifier so TRTS evaluation is apples-to-apples.
RESP_LABELS = [
    ("Pneumonia",    lambda n: 480 <= n <= 488),
    ("COPD_Asthma",  lambda n: 490 <= n <= 496),
    ("OtherLung",    lambda n: 510 <= n <= 519),
    ("HeartFailure", lambda n: n == 428),
]
assert [name for name, _ in RESP_LABELS] == list(CLASS_NAMES)


def code_string_to_multihot(code_str: str) -> np.ndarray:
    """Parse 'E9309-42682-...' into a length-N_CLASSES binary vector."""
    y = np.zeros(N_CLASSES, dtype=np.float32)
    if code_str is None:
        return y
    s = str(code_str).strip()
    if not s:
        return y
    for c in s.split("-"):
        cs = c.strip().upper()
        if not cs or cs.startswith("V") or cs.startswith("E") or len(cs) < 3:
            continue
        try:
            cat = int(cs[:3])
        except ValueError:
            continue
        for i, (_, predicate) in enumerate(RESP_LABELS):
            if predicate(cat):
                y[i] = 1.0
                break
    return y


# ----------------------------- index build ------------------------------------
def build_label_index(verbose: bool = True) -> Tuple[List[int], np.ndarray, np.ndarray]:
    """Walk the raw dataset once. Keep scans that:
       - have a key.csv row
       - decode to a non-empty 4-class multi-hot label
       - successfully load (scan_view returns a tensor, not None)

    Returns:
        kept_indices: list[int]                 — indices into MimicDataset
        labels:       np.ndarray (N, 4) float32 — multi-hot
        patients:     np.ndarray (N,)  int      — patient IDs (for grouped split)
    """
    raw_ds = MimicDataset(out_fs=OUT_FS, length=MAX_LENGTH_SEC, return_if_short=False)
    kept_idx: List[int] = []
    kept_labels: List[np.ndarray] = []
    kept_pats: List[int] = []
    n_no_key = 0
    n_empty = 0
    n_unloadable = 0

    for idx in range(len(raw_ds)):
        rows = mimic_key.loc[mimic_key["scan_number"] == idx, ["ICD9", "patient"]]
        if len(rows) == 0:
            n_no_key += 1
            continue
        code_str = rows["ICD9"].values[0]
        patient = int(rows["patient"].values[0])
        y = code_string_to_multihot(code_str)
        if y.sum() == 0:
            n_empty += 1
            continue
        # Probe scan_view via __getitem__; some scans are too short and return None.
        scan, _ = raw_ds[idx]
        if scan is None:
            n_unloadable += 1
            continue
        kept_idx.append(idx)
        kept_labels.append(y)
        kept_pats.append(patient)

    labels = np.stack(kept_labels, axis=0) if kept_labels else np.zeros((0, N_CLASSES), dtype=np.float32)
    patients = np.array(kept_pats, dtype=np.int64) if kept_pats else np.zeros(0, dtype=np.int64)

    if verbose:
        print(f"[index] kept {len(kept_idx)} / {len(raw_ds)} scans  "
              f"(no-key {n_no_key}, empty-label {n_empty}, unloadable {n_unloadable})")
        pos = labels.sum(axis=0).astype(int)
        for i, name in enumerate(CLASS_NAMES):
            print(f"        {name:>14s}: {pos[i]:6d} positive")
    return kept_idx, labels, patients


# ----------------------------- splits -----------------------------------------
def patient_grouped_split(
    indices: List[int],
    patients: np.ndarray,
    seed: int = SEED,
    fracs: Tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> Dict[str, List[int]]:
    """Split scan-positions (NOT MimicDataset indices) into train/val/test by
    patient ID — no patient leakage. fracs are over patients.

    Returned lists are positions in `indices` (== positions in latent tensors)."""
    rng = np.random.default_rng(seed)
    unique_pats = np.unique(patients)
    rng.shuffle(unique_pats)
    n = len(unique_pats)
    n_tr = int(round(fracs[0] * n))
    n_va = int(round(fracs[1] * n))
    pats_tr = set(unique_pats[:n_tr].tolist())
    pats_va = set(unique_pats[n_tr:n_tr + n_va].tolist())
    pats_te = set(unique_pats[n_tr + n_va:].tolist())

    pos_tr, pos_va, pos_te = [], [], []
    for pos, p in enumerate(patients.tolist()):
        if p in pats_tr:
            pos_tr.append(pos)
        elif p in pats_va:
            pos_va.append(pos)
        else:
            pos_te.append(pos)

    return {
        "train": pos_tr,
        "val": pos_va,
        "test": pos_te,
        "n_train_pat": len(pats_tr),
        "n_val_pat": len(pats_va),
        "n_test_pat": len(pats_te),
        "scan_indices": list(indices),  # for reference / TRTS eval
    }


# ----------------------------- precompute -------------------------------------
@torch.no_grad()
def precompute_latents(K: int, batch: int = 256, force: bool = False, verbose: bool = True) -> Dict:
    """Encode every kept scan with the frozen AE; cache to disk along with split & stats."""
    lp = latents_path(K)
    sp = split_path()
    stp = stats_path(K)
    if not force and os.path.isfile(lp) and os.path.isfile(sp) and os.path.isfile(stp):
        if verbose:
            print(f"[precompute] cache hit: {lp}")
        bundle = torch.load(lp, map_location="cpu", weights_only=False)
        with open(sp) as f:
            bundle["split"] = json.load(f)
        bundle["stats"] = torch.load(stp, map_location="cpu", weights_only=False)
        return bundle

    device = pick_device()
    ae = load_frozen_ae(K, device)

    indices, labels, patients = build_label_index(verbose=verbose)
    split = patient_grouped_split(indices, patients)

    raw_ds = MimicDataset(out_fs=OUT_FS, length=MAX_LENGTH_SEC, return_if_short=False)
    N = len(indices)
    Z = torch.empty((N, K), dtype=torch.float32)
    Y = torch.from_numpy(labels)

    if verbose:
        print(f"[precompute] encoding {N} scans at K={K} on {device}")
    buf = torch.empty((batch, SCAN_LEN), dtype=torch.float32, device=device)
    pos = 0
    while pos < N:
        b = min(batch, N - pos)
        for j in range(b):
            scan, _ = raw_ds[indices[pos + j]]
            # `scan` is shape (1500,) float32 on CPU; copy to GPU buffer.
            buf[j].copy_(scan)
        z = ae.encode(buf[:b])  # (b, K)
        Z[pos:pos + b] = z.detach().to("cpu")
        pos += b
        if verbose and (pos % (batch * 10) == 0 or pos == N):
            print(f"        {pos}/{N}")

    # Latent stats over TRAIN split only (Stable-Diffusion-style normalization).
    train_idx = split["train"]
    z_train = Z[train_idx]
    mean = z_train.mean(dim=0)
    std = z_train.std(dim=0).clamp_min(1e-6)
    if verbose:
        print(f"[precompute] latent stats — mean |.|={mean.abs().mean():.3f}, "
              f"std mean={std.mean():.3f}, min={std.min():.3f}, max={std.max():.3f}")

    bundle = {"Z": Z, "Y": Y, "K": K, "patients": torch.from_numpy(patients)}
    torch.save(bundle, lp)
    with open(sp, "w") as f:
        json.dump(split, f)
    torch.save({"mean": mean, "std": std}, stp)
    if verbose:
        print(f"[precompute] saved -> {lp}\n               -> {sp}\n               -> {stp}")
    bundle["split"] = split
    bundle["stats"] = {"mean": mean, "std": std}
    return bundle


# ----------------------------- dataset ----------------------------------------
class LatentDataset(Dataset):
    """In-memory dataset of normalized latents and 4-class multi-hot labels."""

    def __init__(self, K: int, split: str = "train"):
        bundle = precompute_latents(K, verbose=False)
        self.K = K
        self.split = split
        self.mean = bundle["stats"]["mean"]
        self.std = bundle["stats"]["std"]
        idx = bundle["split"][split]
        self.Z = (bundle["Z"][idx] - self.mean) / self.std  # already normalized
        self.Y = bundle["Y"][idx]
        # also expose unnormalized Z for eval / viz
        self.Z_raw = bundle["Z"][idx]
        # original MimicDataset positions for retrieving raw scans (for viz / TRTS-real)
        self.scan_indices = [bundle["split"]["scan_indices"][i] for i in idx]

    def __len__(self) -> int:
        return self.Z.shape[0]

    def __getitem__(self, i: int):
        return self.Z[i], self.Y[i]

    # convenience: denormalize a normalized latent batch
    def denormalize(self, z_norm: torch.Tensor) -> torch.Tensor:
        return z_norm * self.std.to(z_norm.device) + self.mean.to(z_norm.device)


# ----------------------------- CLI --------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=150)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    precompute_latents(K=args.K, force=args.force, verbose=True)


if __name__ == "__main__":
    main()
