"""
diagnose_classifier.py — sweep latent-space classifiers on the notebook-style
patient-stratified split.

All classifiers operate on Elias's frozen AE encoding (K=150). This is the
cleaner evaluation for our diffusion pipeline: TSTR / TRTR are measured in the
same space the diffusion generates in, so we don't confound generator quality
with AE reconstruction error.

Models tested:
    1. LATENT_LINEAR — logistic regression on (K,) latents (sanity floor)
    2. LATENT_MLP    — small MLP (~150K params) with dropout
    3. LATENT_GBM    — gradient boosted trees, captures non-linear boundaries

Usage:
    python3 generative-model/diagnose_classifier.py            # all 3 latent models
    python3 generative-model/diagnose_classifier.py --models latent_mlp
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN_DIR = os.path.dirname(os.path.abspath(__file__))
if GEN_DIR not in sys.path: sys.path.insert(0, GEN_DIR)
if REPO_ROOT not in sys.path: sys.path.insert(0, REPO_ROOT)

from data.utils import MimicDataset, key as mimic_key  # noqa: E402
from config import OUT_FS, MAX_LENGTH_SEC, SCAN_LEN, SEED, pick_device, CKPT_DIR  # noqa: E402

# ============================================================
# 1. Labels (replica of classifier.ipynb cell 12)
# ============================================================
RESP_LABELS = [
    ("Pneumonia",    lambda n: 480 <= n <= 488),
    ("COPD_Asthma",  lambda n: 490 <= n <= 496),
    ("OtherLung",    lambda n: 510 <= n <= 519),
    ("HeartFailure", lambda n: n == 428),
]
CLASS_NAMES = [n for n, _ in RESP_LABELS]
N_CLASSES = len(CLASS_NAMES)


def code_string_to_multihot(code_str: str) -> np.ndarray:
    y = np.zeros(N_CLASSES, dtype=np.float32)
    if code_str is None: return y
    s = str(code_str).strip()
    if not s: return y
    for c in s.split("-"):
        cs = c.strip().upper()
        if not cs or cs.startswith("V") or cs.startswith("E") or len(cs) < 3: continue
        try: cat = int(cs[:3])
        except ValueError: continue
        for i, (_, pred) in enumerate(RESP_LABELS):
            if pred(cat):
                y[i] = 1.0; break
    return y


# ============================================================
# 2. Build index + EXACT notebook-style split (sklearn GroupShuffleSplit ×2)
# ============================================================
def build_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    raw_ds = MimicDataset(out_fs=OUT_FS, length=MAX_LENGTH_SEC, return_if_short=False)
    kept_idx, kept_lab, kept_pat = [], [], []
    for idx in range(len(raw_ds)):
        rows = mimic_key.loc[mimic_key["scan_number"] == idx, ["ICD9", "patient"]]
        if len(rows) == 0: continue
        y = code_string_to_multihot(rows["ICD9"].values[0])
        if y.sum() == 0: continue
        scan, _ = raw_ds[idx]
        if scan is None: continue
        kept_idx.append(idx)
        kept_lab.append(y)
        kept_pat.append(int(rows["patient"].values[0]))

    print(f"[build] kept {len(kept_idx)} scans")
    Y = np.stack(kept_lab, axis=0)
    P = np.array(kept_pat, dtype=np.int64)

    X_raw = np.empty((len(kept_idx), SCAN_LEN), dtype=np.float32)
    for i, idx in enumerate(kept_idx):
        scan, _ = raw_ds[idx]
        X_raw[i] = scan.numpy()
    print(f"[build] X_raw {X_raw.shape}, Y {Y.shape}")

    # === EXACT notebook-style split (replicates classifier.ipynb cell 24) ===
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
        print(f"[split] {name}: {len(pos)} scans, {n_pat} patients")
    return X_raw, Y, P, split


# ============================================================
# 3. Latent-space classifiers
# ============================================================
class LatentMLP(nn.Module):
    """Small MLP over (B, K) latents with LayerNorm + dropout."""

    def __init__(self, K: int, n_classes: int = 4, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(K, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def encode_with_ae(K: int, X_raw: torch.Tensor, device: torch.device, batch: int = 256) -> torch.Tensor:
    """Encode raw 1500-D scans through Elias's frozen AE. Returns (N, K) on CPU."""
    from ae_loader import load_frozen_ae
    ae = load_frozen_ae(K, device)
    N = X_raw.shape[0]
    out = torch.empty(N, K)
    for i in range(0, N, batch):
        chunk = X_raw[i:i + batch].to(device)
        z = ae.encode(chunk).detach().cpu()
        out[i:i + batch] = z
    return out


def train_latent_nn(model, z_tr, y_tr, z_va, y_va, z_te, y_te, *,
                     epochs=100, batch=256, lr=1e-3, wd=1e-4,
                     device=torch.device("cpu"), label="?", patience=15) -> Dict:
    from sklearn.metrics import roc_auc_score, f1_score
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCEWithLogitsLoss()

    train_loader = DataLoader(TensorDataset(z_tr, y_tr), batch_size=batch, shuffle=True, drop_last=True)

    @torch.no_grad()
    def eval_set(z, y):
        model.eval()
        logits = model(z.to(device))
        p = torch.sigmoid(logits).cpu().numpy()
        y_np = y.numpy()
        try: au = roc_auc_score(y_np, p, average="macro")
        except ValueError: au = float("nan")
        f1 = f1_score(y_np, (p > 0.5).astype(np.float32), average="macro", zero_division=0)
        per = []
        for i in range(y_np.shape[1]):
            try: per.append(roc_auc_score(y_np[:, i], p[:, i]))
            except ValueError: per.append(float("nan"))
        return au, f1, per

    best = {"val_auroc": -1.0, "test_auroc": float("nan"), "epoch": 0, "per_class_test": None}
    stale = 0
    for ep in range(1, epochs + 1):
        model.train()
        run = 0.0; n = 0
        for zb, yb in train_loader:
            zb = zb.to(device); yb = yb.to(device)
            logits = model(zb)
            loss = crit(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            run += loss.item() * zb.size(0); n += zb.size(0)
        sch.step()
        va_au, _, _ = eval_set(z_va, y_va)
        te_au, te_f1, te_per = eval_set(z_te, y_te)
        improved = va_au > best["val_auroc"]
        if improved:
            best = {"val_auroc": float(va_au), "test_auroc": float(te_au),
                    "test_macro_f1": float(te_f1), "epoch": ep,
                    "per_class_test": [float(x) for x in te_per]}
            stale = 0
        else:
            stale += 1
        if ep <= 5 or ep % 10 == 0 or improved:
            print(f"[{label}] ep {ep:3d}  tr_loss {run/max(n,1):.3f}  "
                  f"val_AUROC {va_au:.3f}  test_AUROC {te_au:.3f}{'  ⭐' if improved else ''}")
        if stale >= patience:
            print(f"[{label}] early stop @ ep {ep}, best val ep {best['epoch']}")
            break
    print(f"[{label}] BEST  val_AUROC={best['val_auroc']:.3f}  test_AUROC={best['test_auroc']:.3f}  "
          f"per_class_test={[f'{x:.3f}' for x in best['per_class_test']]}")
    return best


def train_latent_logreg(z_tr, y_tr, z_va, y_va, z_te, y_te) -> Dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, f1_score
    Z_tr, Z_va, Z_te = z_tr.numpy(), z_va.numpy(), z_te.numpy()
    Y_tr, Y_va, Y_te = y_tr.numpy(), y_va.numpy(), y_te.numpy()
    p_te = np.zeros_like(Y_te, dtype=np.float32)
    p_va = np.zeros_like(Y_va, dtype=np.float32)
    for c in range(Y_tr.shape[1]):
        if Y_tr[:, c].sum() < 5: continue
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED)
        clf.fit(Z_tr, Y_tr[:, c])
        p_te[:, c] = clf.predict_proba(Z_te)[:, 1]
        p_va[:, c] = clf.predict_proba(Z_va)[:, 1]
    try: te_au = roc_auc_score(Y_te, p_te, average="macro")
    except ValueError: te_au = float("nan")
    try: va_au = roc_auc_score(Y_va, p_va, average="macro")
    except ValueError: va_au = float("nan")
    f1 = f1_score(Y_te, (p_te > 0.5).astype(np.float32), average="macro", zero_division=0)
    per = []
    for i in range(Y_te.shape[1]):
        try: per.append(roc_auc_score(Y_te[:, i], p_te[:, i]))
        except ValueError: per.append(float("nan"))
    return {"val_auroc": float(va_au), "test_auroc": float(te_au),
            "test_macro_f1": float(f1), "epoch": 0,
            "per_class_test": [float(x) for x in per]}


def train_latent_gbm(z_tr, y_tr, z_va, y_va, z_te, y_te) -> Dict:
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import roc_auc_score, f1_score
    Z_tr, Z_va, Z_te = z_tr.numpy(), z_va.numpy(), z_te.numpy()
    Y_tr, Y_va, Y_te = y_tr.numpy(), y_va.numpy(), y_te.numpy()
    p_te = np.zeros_like(Y_te, dtype=np.float32)
    p_va = np.zeros_like(Y_va, dtype=np.float32)
    for c in range(Y_tr.shape[1]):
        if Y_tr[:, c].sum() < 5: continue
        clf = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=SEED)
        clf.fit(Z_tr, Y_tr[:, c])
        p_te[:, c] = clf.predict_proba(Z_te)[:, 1]
        p_va[:, c] = clf.predict_proba(Z_va)[:, 1]
        print(f"[LATENT_GBM] class {c} ({CLASS_NAMES[c]}): trained")
    try: te_au = roc_auc_score(Y_te, p_te, average="macro")
    except ValueError: te_au = float("nan")
    try: va_au = roc_auc_score(Y_va, p_va, average="macro")
    except ValueError: va_au = float("nan")
    f1 = f1_score(Y_te, (p_te > 0.5).astype(np.float32), average="macro", zero_division=0)
    per = []
    for i in range(Y_te.shape[1]):
        try: per.append(roc_auc_score(Y_te[:, i], p_te[:, i]))
        except ValueError: per.append(float("nan"))
    return {"val_auroc": float(va_au), "test_auroc": float(te_au),
            "test_macro_f1": float(f1), "epoch": 0,
            "per_class_test": [float(x) for x in per]}


# ============================================================
# 4. Driver
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="all",
                    help="comma-separated subset: latent_linear,latent_mlp,latent_gbm")
    ap.add_argument("--K", type=int, default=150, help="AE bottleneck dim")
    ap.add_argument("--out", default=os.path.join(CKPT_DIR, "diagnose_classifier_report.json"))
    args = ap.parse_args()

    all_models = "latent_linear,latent_mlp,latent_gbm"
    requested = (all_models if args.models == "all" else args.models).split(",")

    device = pick_device()
    K = args.K
    print(f"[diag] device={device}  K={K}  models={requested}")

    X_raw, Y, P, split = build_data()
    X_tr = torch.from_numpy(X_raw[split["train"]])
    X_va = torch.from_numpy(X_raw[split["val"]])
    X_te = torch.from_numpy(X_raw[split["test"]])
    Y_tr = torch.from_numpy(Y[split["train"]])
    Y_va = torch.from_numpy(Y[split["val"]])
    Y_te = torch.from_numpy(Y[split["test"]])
    print(f"[diag] train pos counts: {Y_tr.sum(0).tolist()}")

    print(f"\n[latent] encoding all scans through Elias's frozen AE (K={K})...")
    Z_tr = encode_with_ae(K, X_tr, device)
    Z_va = encode_with_ae(K, X_va, device)
    Z_te = encode_with_ae(K, X_te, device)
    # Normalize using train-set mean/std (matches diffusion pipeline)
    mu, sd = Z_tr.mean(0), Z_tr.std(0).clamp_min(1e-6)
    Z_tr = (Z_tr - mu) / sd
    Z_va = (Z_va - mu) / sd
    Z_te = (Z_te - mu) / sd
    print(f"[latent] Z_tr {tuple(Z_tr.shape)}  Z_va {tuple(Z_va.shape)}  Z_te {tuple(Z_te.shape)}")

    results = {}
    t_start = time.time()

    if "latent_linear" in requested:
        print("\n========== LATENT_LINEAR (logistic regression on latents) ==========")
        results["latent_linear"] = train_latent_logreg(Z_tr, Y_tr, Z_va, Y_va, Z_te, Y_te)

    if "latent_mlp" in requested:
        print("\n========== LATENT_MLP (small MLP on latents) ==========")
        torch.manual_seed(SEED)
        results["latent_mlp"] = train_latent_nn(LatentMLP(K, N_CLASSES), Z_tr, Y_tr, Z_va, Y_va, Z_te, Y_te,
                                                  epochs=100, lr=1e-3, wd=1e-4,
                                                  device=device, label="LATENT_MLP")

    if "latent_gbm" in requested:
        print("\n========== LATENT_GBM (gradient boosted trees on latents) ==========")
        results["latent_gbm"] = train_latent_gbm(Z_tr, Y_tr, Z_va, Y_va, Z_te, Y_te)

    # ===== summary =====
    print("\n\n=========== SUMMARY ===========")
    print(f"{'model':<14} {'val AUROC':>10} {'test AUROC':>11} {'macro-F1':>10}")
    print("-" * 50)
    for name, r in results.items():
        print(f"{name:<14} {r['val_auroc']:>10.3f} {r['test_auroc']:>11.3f} "
              f"{r.get('test_macro_f1', float('nan')):>10.3f}")
    print(f"\nTotal wall: {(time.time() - t_start) / 60:.1f} min")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"models": results, "class_names": CLASS_NAMES, "K": K,
                    "n_train": len(X_tr), "n_val": len(X_va), "n_test": len(X_te)}, f, indent=2)
    print(f"[diag] saved -> {args.out}")


if __name__ == "__main__":
    main()
