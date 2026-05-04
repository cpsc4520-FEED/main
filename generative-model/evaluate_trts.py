"""
evaluate_trts.py — train CNN1D on synthetic, test on real (TRTS).
            Also runs the TSTR ceiling (train on real, test on real).

Usage:
    python generative-model/evaluate_trts.py \\
        --K 150 --synth generative-model/checkpoints/synth_K150.pt
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, f1_score

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN_DIR = os.path.dirname(os.path.abspath(__file__))
if GEN_DIR not in sys.path:
    sys.path.insert(0, GEN_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from data.utils import MimicDataset  # noqa: E402

from config import CKPT_DIR, CLASS_NAMES, OUT_FS, MAX_LENGTH_SEC, pick_device, split_path  # noqa: E402
from latents import LatentDataset  # noqa: E402
from cnn1d import CNN1D, make_2channel_input  # noqa: E402


# ---------- helpers -----------------------------------------------------------
def load_real_split(K: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (x_train, y_train, x_test, y_test) of REAL 1500-D scans matching the
    same patient-stratified split used in `latents.py`."""
    raw_ds = MimicDataset(out_fs=OUT_FS, length=MAX_LENGTH_SEC, return_if_short=False)
    with open(split_path()) as f:
        split = json.load(f)
    scan_idx = split["scan_indices"]

    def gather(positions):
        xs = []
        for p in positions:
            scan, _ = raw_ds[scan_idx[p]]
            xs.append(scan)
        return torch.stack(xs, dim=0)

    # We use the train Y from the cached LatentDataset (deterministic)
    ds_tr = LatentDataset(K, "train")
    ds_te = LatentDataset(K, "test")

    print(f"[real-split] gathering {len(ds_tr)} train + {len(ds_te)} test raw scans")
    x_tr = gather(split["train"])
    x_te = gather(split["test"])
    return x_tr, ds_tr.Y.clone(), x_te, ds_te.Y.clone()


def train_classifier(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    epochs: int = 40,
    batch: int = 64,
    lr: float = 1e-3,
    device: torch.device = torch.device("cpu"),
    label: str = "",
) -> dict:
    """Train CNN1D on (x_train, y_train) and report metrics on (x_test, y_test)."""
    model = CNN1D(n_classes=y_train.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = torch.nn.BCEWithLogitsLoss()

    train_loader = DataLoader(
        TensorDataset(x_train, y_train), batch_size=batch, shuffle=True, drop_last=True
    )

    best = {"auroc": -1.0}
    for ep in range(1, epochs + 1):
        model.train()
        run_loss = 0.0
        n = 0
        for xb, yb in train_loader:
            xb = make_2channel_input(xb.to(device))
            yb = yb.to(device)
            logits = model(xb)
            loss = crit(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run_loss += loss.item() * xb.size(0)
            n += xb.size(0)
        sch.step()

        # eval
        model.eval()
        with torch.no_grad():
            te_in = make_2channel_input(x_test.to(device))
            logits_te = model(te_in)
            probs = torch.sigmoid(logits_te).cpu().numpy()
        y_np = y_test.cpu().numpy()
        try:
            auroc = roc_auc_score(y_np, probs, average="macro")
        except ValueError:
            auroc = float("nan")
        per_class = []
        for i in range(y_np.shape[1]):
            try:
                per_class.append(roc_auc_score(y_np[:, i], probs[:, i]))
            except ValueError:
                per_class.append(float("nan"))
        macro_f1 = f1_score(y_np, (probs >= 0.5).astype(int), average="macro", zero_division=0)
        if auroc > best["auroc"]:
            best = {"epoch": ep, "auroc": float(auroc), "per_class_auroc": per_class,
                    "macro_f1": float(macro_f1)}
        print(f"[{label}] ep {ep:>2d}  train_loss {run_loss / max(n, 1):.4f}  "
              f"test_auroc {auroc:.3f}  test_macro_f1 {macro_f1:.3f}")
    print(f"[{label}] BEST  ep={best['epoch']}  AUROC={best['auroc']:.3f}  "
          f"per_class={[f'{x:.3f}' for x in best['per_class_auroc']]}")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--synth", required=True, help="path to synth_K*.pt from sample.py")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = pick_device()
    print(f"[trts] device={device}")

    # synthetic data
    syn = torch.load(args.synth, map_location="cpu", weights_only=False)
    x_syn, y_syn = syn["x"], syn["y"]
    print(f"[trts] synth: x {tuple(x_syn.shape)}  y {tuple(y_syn.shape)}  "
          f"per-class {y_syn.sum(0).tolist()}")

    # real splits
    x_tr_real, y_tr_real, x_te_real, y_te_real = load_real_split(args.K)
    print(f"[trts] real:  train {tuple(x_tr_real.shape)}  test {tuple(x_te_real.shape)}")

    print("\n=== TRTS (train synthetic, test real) ===")
    trts = train_classifier(x_syn, y_syn, x_te_real, y_te_real,
                             epochs=args.epochs, device=device, label="TRTS")
    print("\n=== TSTR (train real, test real) — ceiling ===")
    tstr = train_classifier(x_tr_real, y_tr_real, x_te_real, y_te_real,
                             epochs=args.epochs, device=device, label="TSTR")

    report = {
        "K": args.K,
        "synth_path": args.synth,
        "class_names": list(CLASS_NAMES),
        "trts": trts,
        "tstr": tstr,
        "trts_over_tstr_ratio": (trts["auroc"] / tstr["auroc"]) if tstr["auroc"] > 0 else None,
    }
    out = args.out or os.path.join(CKPT_DIR, f"trts_report_K{args.K}.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[trts] report saved -> {out}")
    print(f"        TRTS AUROC: {trts['auroc']:.3f}  | TSTR ceiling: {tstr['auroc']:.3f}  "
          f"| ratio: {report['trts_over_tstr_ratio']:.3f}")


if __name__ == "__main__":
    main()
