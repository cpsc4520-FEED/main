"""
node_classifier.py — Neural-ODE classifier on K=150 latents.

Two tasks supported:
    --task multi4         : original 4-way multi-label (Pneumonia / COPD / OtherLung / HeartFailure)
    --task binary_resp    : binary, "respiratory condition present?" — collapses
                              {Pneumonia, COPD_Asthma, OtherLung} into the positive class,
                              everything else (HeartFailure-only or any other ICD) into negative.
                              More positives, less imbalance, more likely to find signal.

Two evals are run in sequence:
    TRTR : train on REAL latents, test on REAL latents (the ceiling)
    TSTR : train on SYNTH latents (from the generative model output), test on REAL latents

Architecture: a small Neural ODE classifier (~150K params).
    embed -> dh/dt = f_θ(h, t) integrated by RK4 from t=0..1 -> classifier head.
A self-contained RK4 solver is used (no torchdiffeq dependency); vanilla autograd
back-props through the integration steps.

Usage:
    python3 generative-model/node_classifier.py --task binary_resp
    python3 generative-model/node_classifier.py --task multi4
"""
from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN_DIR = os.path.dirname(os.path.abspath(__file__))
if GEN_DIR not in sys.path: sys.path.insert(0, GEN_DIR)
if REPO_ROOT not in sys.path: sys.path.insert(0, REPO_ROOT)

from data.utils import MimicDataset, key as mimic_key  # noqa: E402
from config import OUT_FS, MAX_LENGTH_SEC, SCAN_LEN, SEED, pick_device, CKPT_DIR  # noqa: E402
from ae_loader import load_frozen_ae  # noqa: E402

# ============================================================
# 1. Label definitions
# ============================================================
RESP_LABELS_4 = [
    ("Pneumonia",    lambda n: 480 <= n <= 488),
    ("COPD_Asthma",  lambda n: 490 <= n <= 496),
    ("OtherLung",    lambda n: 510 <= n <= 519),
    ("HeartFailure", lambda n: n == 428),
]
CLASS_NAMES_4 = [n for n, _ in RESP_LABELS_4]
CLASS_NAMES_BIN = ["Respiratory"]


def _icd_categories(code_str: str):
    """Yield ICD-9 category-int codes from a dash-separated string, skipping V/E and bad codes."""
    if code_str is None: return
    s = str(code_str).strip()
    if not s: return
    for c in s.split("-"):
        cs = c.strip().upper()
        if not cs or cs.startswith("V") or cs.startswith("E") or len(cs) < 3: continue
        try:
            yield int(cs[:3])
        except ValueError:
            continue


def code_string_to_multihot4(code_str: str) -> np.ndarray:
    """4-way multi-hot. (Pneumonia, COPD_Asthma, OtherLung, HeartFailure)."""
    y = np.zeros(4, dtype=np.float32)
    for cat in _icd_categories(code_str):
        for i, (_, pred) in enumerate(RESP_LABELS_4):
            if pred(cat):
                y[i] = 1.0; break
    return y


def code_string_to_binary_resp(code_str: str) -> Tuple[float, bool]:
    """Returns (label, has_any_valid_icd).
    label = 1.0 if any ICD code is in respiratory ranges (480-488 ∪ 490-496 ∪ 510-519), else 0.0.
    has_any_valid_icd = True if at least one parseable non-V/E ICD code was present.
    """
    has = False
    pos = 0.0
    for cat in _icd_categories(code_str):
        has = True
        if (480 <= cat <= 488) or (490 <= cat <= 496) or (510 <= cat <= 519):
            pos = 1.0
    return pos, has


# ============================================================
# 2. Inline RK4 ODE solver (self-contained, no torchdiffeq)
# ============================================================
def integrate_rk4(func: nn.Module, y0: torch.Tensor, n_steps: int = 10) -> torch.Tensor:
    """4th-order Runge-Kutta from t=0 to t=1 with `n_steps` fixed steps."""
    dt = 1.0 / n_steps
    y = y0
    for i in range(n_steps):
        t = torch.tensor(i * dt, device=y.device, dtype=y.dtype)
        k1 = func(t, y)
        k2 = func(t + dt / 2, y + dt * k1 / 2)
        k3 = func(t + dt / 2, y + dt * k2 / 2)
        k4 = func(t + dt, y + dt * k3)
        y = y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return y


# ============================================================
# 3. Neural ODE classifier
# ============================================================
class ODEFunc(nn.Module):
    """Vector field f_θ(t, h) = MLP([LN(h), sin(2πt), cos(2πt)])."""

    def __init__(self, hidden: int, mid: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden + 2, mid),
            nn.SiLU(),
            nn.Linear(mid, mid),
            nn.SiLU(),
            nn.Linear(mid, hidden),
        )
        self.norm = nn.LayerNorm(hidden)

    def forward(self, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        B = h.shape[0]
        ts = torch.stack([torch.sin(2 * math.pi * t), torch.cos(2 * math.pi * t)])
        ts = ts.expand(B, -1)
        h_in = torch.cat([self.norm(h), ts], dim=-1)
        return self.net(h_in)


class NODEClassifier(nn.Module):
    def __init__(self, in_dim: int, n_classes: int = 4,
                 hidden: int = 128, mid: int = 256, n_steps: int = 10,
                 dropout: float = 0.2):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.odefunc = ODEFunc(hidden, mid)
        self.n_steps = n_steps
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.embed(x)
        h_final = integrate_rk4(self.odefunc, h0, n_steps=self.n_steps)
        return self.head(h_final)


# ============================================================
# 4. Data prep — task-dependent
# ============================================================
def build_data(task: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    raw_ds = MimicDataset(out_fs=OUT_FS, length=MAX_LENGTH_SEC, return_if_short=False)
    kept_idx, kept_lab, kept_pat = [], [], []

    for idx in range(len(raw_ds)):
        rows = mimic_key.loc[mimic_key["scan_number"] == idx, ["ICD9", "patient"]]
        if len(rows) == 0: continue
        code_str = rows["ICD9"].values[0]

        if task == "multi4":
            y = code_string_to_multihot4(code_str)
            if y.sum() == 0: continue                      # keep only scans w/ ≥1 of 4 classes
        elif task == "binary_resp":
            label, has = code_string_to_binary_resp(code_str)
            if not has: continue                           # keep any scan w/ any valid ICD
            y = np.array([label], dtype=np.float32)
        else:
            raise ValueError(f"unknown task {task}")

        scan, _ = raw_ds[idx]
        if scan is None: continue
        kept_idx.append(idx)
        kept_lab.append(y)
        kept_pat.append(int(rows["patient"].values[0]))

    Y = np.stack(kept_lab, axis=0)
    P = np.array(kept_pat, dtype=np.int64)
    X_raw = np.empty((len(kept_idx), SCAN_LEN), dtype=np.float32)
    for i, idx in enumerate(kept_idx):
        scan, _ = raw_ds[idx]
        X_raw[i] = scan.numpy()
    print(f"[build] kept {len(kept_idx)} scans  Y {Y.shape}")
    if task == "binary_resp":
        n_pos = int(Y.sum())
        n_neg = len(Y) - n_pos
        print(f"[build] respiratory positive: {n_pos}  negative: {n_neg}  "
              f"(prevalence {n_pos/len(Y):.1%})")
    else:
        print(f"[build] per-class positives: "
              f"{[int(c) for c in Y.sum(0)]} ({CLASS_NAMES_4})")

    # notebook-style split (sklearn GroupShuffleSplit ×2, seed 42)
    from sklearn.model_selection import GroupShuffleSplit
    positions = np.arange(len(kept_idx))
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_pos, temp_pos = next(gss1.split(positions, groups=P))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
    val_rel, test_rel = next(gss2.split(temp_pos, groups=P[temp_pos]))
    val_pos = temp_pos[val_rel]
    test_pos = temp_pos[test_rel]
    split = {"train": train_pos, "val": val_pos, "test": test_pos}
    for name, pos in split.items():
        n_pat = len(np.unique(P[pos]))
        if task == "binary_resp":
            prev = float(Y[pos].mean())
            print(f"[split] {name}: {len(pos)} scans, {n_pat} patients, prevalence {prev:.1%}")
        else:
            print(f"[split] {name}: {len(pos)} scans, {n_pat} patients")
    return X_raw, Y, P, split


@torch.no_grad()
def encode_with_ae(K: int, X_raw: torch.Tensor, device: torch.device, batch: int = 256) -> torch.Tensor:
    ae = load_frozen_ae(K, device)
    N = X_raw.shape[0]
    out = torch.empty(N, K)
    for i in range(0, N, batch):
        chunk = X_raw[i:i + batch].to(device)
        z = ae.encode(chunk).detach().cpu()
        out[i:i + batch] = z
    return out


def load_real_latents(K: int, task: str, device: torch.device, input_kind: str = "latent"):
    """input_kind = 'latent' (encode through AE, K=150) or 'raw' (z-scored 1500-D scans)."""
    X_raw, Y, P, split = build_data(task)
    X_tr = torch.from_numpy(X_raw[split["train"]])
    X_va = torch.from_numpy(X_raw[split["val"]])
    X_te = torch.from_numpy(X_raw[split["test"]])
    Y_tr = torch.from_numpy(Y[split["train"]])
    Y_va = torch.from_numpy(Y[split["val"]])
    Y_te = torch.from_numpy(Y[split["test"]])

    if input_kind == "latent":
        print(f"\n[encode] running real scans through Elias's AE (K={K})...")
        Z_tr = encode_with_ae(K, X_tr, device)
        Z_va = encode_with_ae(K, X_va, device)
        Z_te = encode_with_ae(K, X_te, device)
        mu, sd = Z_tr.mean(0), Z_tr.std(0).clamp_min(1e-6)
    elif input_kind == "raw":
        # Per-scan z-score, matching classifier.ipynb's preprocessing
        def zscore(x):
            mu = x.mean(dim=-1, keepdim=True)
            sd = x.std(dim=-1, keepdim=True).clamp_min(1e-8)
            return (x - mu) / sd
        Z_tr, Z_va, Z_te = zscore(X_tr), zscore(X_va), zscore(X_te)
        mu, sd = Z_tr.mean(0), Z_tr.std(0).clamp_min(1e-6)
    else:
        raise ValueError(input_kind)

    Z_tr = (Z_tr - mu) / sd
    Z_va = (Z_va - mu) / sd
    Z_te = (Z_te - mu) / sd
    return {"Z_tr": Z_tr, "Z_va": Z_va, "Z_te": Z_te,
            "Y_tr": Y_tr, "Y_va": Y_va, "Y_te": Y_te,
            "mean": mu, "std": sd, "input_kind": input_kind}


def load_synth_latents(K: int, task: str, real_mean, real_std,
                       path: str = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load synth latents and convert labels to match the active task."""
    if path is None:
        path = os.path.join(CKPT_DIR, f"synth_K{K}.pt")
    syn = torch.load(path, map_location="cpu", weights_only=False)
    Z = syn["z0"].float()                 # (N, K) — sample.py saved DENORMALIZED z0
    Y4 = syn["y"].float()                  # (N, 4) — Pneumonia / COPD / OtherLung / HeartFailure

    Z_norm = (Z - real_mean) / real_std    # match real-latent normalization

    if task == "multi4":
        Y_out = Y4
    elif task == "binary_resp":
        # positive if any of the 3 respiratory classes is set
        Y_out = (Y4[:, :3].sum(dim=1, keepdim=True) > 0).float()
    else:
        raise ValueError(task)

    n_pos = int(Y_out.sum()) if task == "binary_resp" else None
    msg = (f"[synth] {path}  Z {tuple(Z_norm.shape)}  Y {tuple(Y_out.shape)}")
    if task == "binary_resp":
        msg += f"  pos={n_pos}/{len(Y_out)} ({n_pos/len(Y_out):.0%})"
    else:
        msg += f"  per-class {Y_out.sum(0).tolist()}"
    print(msg)
    return Z_norm, Y_out


# ============================================================
# 5. Train / eval (binary or multi-label)
# ============================================================
def evaluate(model, z, y, device, task):
    from sklearn.metrics import roc_auc_score, f1_score
    model.eval()
    with torch.no_grad():
        outs = []
        for i in range(0, z.shape[0], 512):
            outs.append(torch.sigmoid(model(z[i:i + 512].to(device))).cpu())
        p = torch.cat(outs, 0).numpy()
    y_np = y.numpy()
    if task == "binary_resp":
        # y is (N, 1)
        try: au = roc_auc_score(y_np[:, 0], p[:, 0])
        except ValueError: au = float("nan")
        f1 = f1_score(y_np[:, 0], (p[:, 0] > 0.5).astype(np.float32), zero_division=0)
        per = [au]
    else:
        try: au = roc_auc_score(y_np, p, average="macro")
        except ValueError: au = float("nan")
        f1 = f1_score(y_np, (p > 0.5).astype(np.float32), average="macro", zero_division=0)
        per = []
        for i in range(y_np.shape[1]):
            try: per.append(roc_auc_score(y_np[:, i], p[:, i]))
            except ValueError: per.append(float("nan"))
    return au, f1, per


def train_node(z_tr, y_tr, z_va, y_va, z_te, y_te, *, task: str,
               K=150, epochs=80, batch=128, lr=1e-3, wd=1e-4,
               n_ode_steps=10, hidden=128, mid=256,
               device=torch.device("cpu"), label="?", patience=15) -> Dict:
    n_classes = 1 if task == "binary_resp" else 4
    torch.manual_seed(SEED)
    model = NODEClassifier(K, n_classes=n_classes, hidden=hidden, mid=mid,
                            n_steps=n_ode_steps).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{label}] NODE params: {n_params/1e3:.1f}K  "
          f"(hidden={hidden}, mid={mid}, ode_steps={n_ode_steps}, n_classes={n_classes})")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCEWithLogitsLoss()
    train_loader = DataLoader(TensorDataset(z_tr, y_tr), batch_size=batch,
                                shuffle=True, drop_last=True)

    best = {"val_auroc": -1.0, "test_auroc": float("nan"), "epoch": 0, "per_class_test": None}
    stale = 0
    for ep in range(1, epochs + 1):
        model.train()
        run = 0.0; n = 0
        for zb, yb in train_loader:
            zb = zb.to(device); yb = yb.to(device)
            logits = model(zb)
            loss = crit(logits, yb)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += loss.item() * zb.size(0); n += zb.size(0)
        sch.step()
        va_au, _, _ = evaluate(model, z_va, y_va, device, task)
        te_au, te_f1, te_per = evaluate(model, z_te, y_te, device, task)
        improved = va_au > best["val_auroc"]
        if improved:
            best = {"val_auroc": float(va_au), "test_auroc": float(te_au),
                    "test_macro_f1": float(te_f1), "epoch": ep,
                    "per_class_test": [float(x) for x in te_per]}
            stale = 0
        else:
            stale += 1
        if ep <= 5 or ep % 5 == 0 or improved:
            print(f"[{label}] ep {ep:3d}  tr_loss {run/max(n,1):.3f}  "
                  f"val_AUROC {va_au:.3f}  test_AUROC {te_au:.3f}{'  ⭐' if improved else ''}")
        if stale >= patience:
            print(f"[{label}] early stop @ ep {ep}, best val ep {best['epoch']}")
            break
    print(f"[{label}] BEST  val_AUROC={best['val_auroc']:.3f}  test_AUROC={best['test_auroc']:.3f}")
    return best


# ============================================================
# 6. Driver
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="binary_resp", choices=["multi4", "binary_resp"])
    ap.add_argument("--input", default="latent", choices=["latent", "raw"],
                    help="latent = K=150 AE encoding; raw = z-scored 1500-D scan")
    ap.add_argument("--no-tstr", action="store_true", help="skip TSTR (only run TRTR ceiling)")
    ap.add_argument("--K", type=int, default=150)
    ap.add_argument("--synth", default=None, help="path to synth_K{K}.pt (default: checkpoints/synth_K{K}.pt)")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--ode-steps", type=int, default=10)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--mid", type=int, default=256)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out is None:
        args.out = os.path.join(CKPT_DIR, f"node_classifier_{args.task}_{args.input}.json")

    device = pick_device()
    K = args.K
    in_dim = K if args.input == "latent" else SCAN_LEN
    print(f"[node] task={args.task}  input={args.input}  in_dim={in_dim}  "
          f"device={device}  ODE-steps={args.ode_steps}  hidden={args.hidden}")

    real = load_real_latents(K, args.task, device, input_kind=args.input)
    Z_tr, Z_va, Z_te = real["Z_tr"], real["Z_va"], real["Z_te"]
    Y_tr, Y_va, Y_te = real["Y_tr"], real["Y_va"], real["Y_te"]
    print(f"[real] train {tuple(Z_tr.shape)}  val {tuple(Z_va.shape)}  test {tuple(Z_te.shape)}")

    results = {}

    # ===== TRTR =====
    print("\n========================== TRTR (train REAL, test REAL) ==========================")
    t0 = time.time()
    results["trtr"] = train_node(Z_tr, Y_tr, Z_va, Y_va, Z_te, Y_te, task=args.task,
                                   K=in_dim, epochs=args.epochs,
                                   n_ode_steps=args.ode_steps,
                                   hidden=args.hidden, mid=args.mid,
                                   device=device, label="TRTR")
    t_trtr = time.time() - t0
    t_tstr = 0.0

    # ===== TSTR (skip if requested or if input is raw — synth is in latent space) =====
    if args.no_tstr or args.input == "raw":
        if args.input == "raw":
            print("\n[note] skipping TSTR: synth latents live in K=150 AE space, "
                  "not raw 1500-D scan space. Run --input latent for TSTR.")
        results["tstr"] = None
    else:
        print("\n========================== TSTR (train SYNTH, test REAL) ==========================")
        Zs, Ys = load_synth_latents(K, args.task, real["mean"], real["std"], path=args.synth)
        t0 = time.time()
        results["tstr"] = train_node(Zs, Ys, Z_va, Y_va, Z_te, Y_te, task=args.task,
                                       K=in_dim, epochs=args.epochs,
                                       n_ode_steps=args.ode_steps,
                                       hidden=args.hidden, mid=args.mid,
                                       device=device, label="TSTR")
        t_tstr = time.time() - t0

    # ===== Summary =====
    print("\n\n========================== SUMMARY ==========================")
    print(f"task: {args.task}  input: {args.input}")
    print(f"{'run':<8} {'val AUROC':>10} {'test AUROC':>11} {'test F1':>10} {'wall':>8}")
    print("-" * 50)
    print(f"{'TRTR':<8} {results['trtr']['val_auroc']:>10.3f} "
          f"{results['trtr']['test_auroc']:>11.3f} "
          f"{results['trtr']['test_macro_f1']:>10.3f} {t_trtr:>7.0f}s")
    if results["tstr"] is not None:
        print(f"{'TSTR':<8} {results['tstr']['val_auroc']:>10.3f} "
              f"{results['tstr']['test_auroc']:>11.3f} "
              f"{results['tstr']['test_macro_f1']:>10.3f} {t_tstr:>7.0f}s")
        if results["trtr"]["test_auroc"] > 0:
            ratio = results["tstr"]["test_auroc"] / results["trtr"]["test_auroc"]
            print(f"\nTSTR / TRTR ratio: {ratio:.3f}")

    if args.task == "multi4":
        print("\nPer-class test AUROC:")
        print(f"{'class':<14} {'TRTR':>8} {'TSTR':>8}")
        for i, name in enumerate(CLASS_NAMES_4):
            tr = results["trtr"]["per_class_test"][i]
            ts = results["tstr"]["per_class_test"][i]
            print(f"{name:<14} {tr:>8.3f} {ts:>8.3f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"task": args.task, "K": K,
                    "ode_steps": args.ode_steps, "hidden": args.hidden,
                    "trtr": results["trtr"], "tstr": results["tstr"]}, f, indent=2)
    print(f"\n[node] saved -> {args.out}")


if __name__ == "__main__":
    main()
