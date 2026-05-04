"""
run_paper_24_figures.py — produce all figures + numeric results for §2.4.

Generates (saves to generative-model/figures/):
  paper24_mmd.png            — per-class MMD: real-test-vs-generated and real-vs-real null baseline
  paper24_pr_dc.png          — per-class precision/recall and density/coverage (k=5)
  paper24_memorization.png   — NN-distance histograms + CDF (real-test→train vs gen→train)
  paper24_tsne.png           — 2-D t-SNE of real test vs generated latents (K=150)

Plus paper24_results.json with the raw numbers.

Inputs (already on disk):
  generative-model/checkpoints/latents_K150.pt       — real latents (denormalized) + multi-hot Y
  generative-model/checkpoints/synth_K150.pt          — generated latents (z0) + 4-class one-hot Y
  generative-model/checkpoints/split.json             — train/val/test patient-stratified split

Usage:
  python3 generative-model/run_paper_24_figures.py
"""
from __future__ import annotations
import json
import os
import sys
import time
from typing import Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

GEN_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, GEN_DIR)
from config import CKPT_DIR, FIG_DIR  # noqa: E402

CLASSES = ["Pneumonia", "COPD_Asthma", "OtherLung", "HeartFailure"]
N_CLASSES = len(CLASSES)
SEED = 42
rng = np.random.default_rng(SEED)


# =============================================================================
# 1. Loaders
# =============================================================================
def load_artifacts():
    print("[load] reading cached real + generated latents...")
    real_bundle = torch.load(os.path.join(CKPT_DIR, "latents_K150.pt"),
                                map_location="cpu", weights_only=False)
    Z_real_all = real_bundle["Z"].numpy()           # (N, 150) denormalized
    Y_real_all = real_bundle["Y"].numpy()           # (N, 4) multi-hot
    with open(os.path.join(CKPT_DIR, "split.json")) as f:
        split = json.load(f)
    Z_train = Z_real_all[split["train"]]
    Y_train = Y_real_all[split["train"]]
    Z_test = Z_real_all[split["test"]]
    Y_test = Y_real_all[split["test"]]

    syn = torch.load(os.path.join(CKPT_DIR, "synth_K150.pt"),
                      map_location="cpu", weights_only=False)
    Z_gen = syn["z0"].numpy()                       # (2000, 150) denormalized
    Y_gen = syn["y"].numpy()                        # (2000, 4) one-hot
    print(f"[load] real train {Z_train.shape}  test {Z_test.shape}  generated {Z_gen.shape}")
    return Z_train, Y_train, Z_test, Y_test, Z_gen, Y_gen, syn


def class_pos(Y: np.ndarray, c: int) -> np.ndarray:
    return np.where(Y[:, c] > 0)[0]


# =============================================================================
# 2. MMD (RBF, biased)
# =============================================================================
def rbf_mmd(X: np.ndarray, Y: np.ndarray, gamma: float = None) -> Tuple[float, float]:
    if gamma is None:
        d = cdist(np.vstack([X, Y]), np.vstack([X, Y]))
        med = np.median(d[d > 0])
        gamma = 1.0 / (2.0 * (med ** 2 + 1e-9))
    Kxx = np.exp(-gamma * cdist(X, X) ** 2).mean()
    Kyy = np.exp(-gamma * cdist(Y, Y) ** 2).mean()
    Kxy = np.exp(-gamma * cdist(X, Y) ** 2).mean()
    return float(Kxx + Kyy - 2 * Kxy), float(gamma)


def per_class_mmd(Z_train, Y_train, Z_test, Y_test, Z_gen, Y_gen,
                   max_per_class: int = 250, n_null_seeds: int = 5):
    results = []
    for c, name in enumerate(CLASSES):
        idx_test = class_pos(Y_test, c)
        idx_gen = class_pos(Y_gen, c)
        idx_train = class_pos(Y_train, c)
        if len(idx_test) < 10 or len(idx_gen) < 10:
            results.append({"class": name, "mmd_real_gen": None, "mmd_null": None,
                            "n_real_test": int(len(idx_test)), "n_gen": int(len(idx_gen))})
            continue
        n = min(len(idx_test), len(idx_gen), max_per_class)
        rt = Z_test[rng.choice(idx_test, n, replace=False)]
        gn = Z_gen[rng.choice(idx_gen, n, replace=False)]
        mmd_rg, gamma = rbf_mmd(rt, gn)

        # null baseline: split real test set in half and MMD between halves (avg over seeds)
        nulls = []
        if len(idx_test) >= 20:
            for seed in range(n_null_seeds):
                rng_local = np.random.default_rng(seed)
                idx_perm = rng_local.permutation(idx_test)
                half = len(idx_perm) // 2
                a = Z_test[idx_perm[:half]]
                b = Z_test[idx_perm[half:half + half]]
                if len(a) >= 5 and len(b) >= 5:
                    a_sub = a[rng_local.choice(len(a), min(len(a), max_per_class), replace=False)]
                    b_sub = b[rng_local.choice(len(b), min(len(b), max_per_class), replace=False)]
                    nulls.append(rbf_mmd(a_sub, b_sub, gamma=gamma)[0])
        mmd_null = float(np.mean(nulls)) if nulls else None
        results.append({
            "class": name, "mmd_real_gen": mmd_rg, "mmd_null": mmd_null,
            "n_real_test": int(len(idx_test)), "n_gen": int(len(idx_gen)),
            "n_real_train": int(len(idx_train)), "gamma": float(gamma),
        })
        null_str = f"{mmd_null:.4f}" if mmd_null is not None else "n/a"
        print(f"   [MMD] {name:14s}  real-vs-gen={mmd_rg:.4f}  null≈{null_str}  "
              f"(n_test={len(idx_test)}, n_gen={len(idx_gen)})")
    return results


def plot_mmd(results, out_path):
    valid = [r for r in results if r["mmd_real_gen"] is not None]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    xs = np.arange(len(valid))
    w = 0.38
    ax.bar(xs - w / 2, [r["mmd_real_gen"] for r in valid], w,
           label="real test ↔ §2.4 generated", color="#1f77b4")
    ax.bar(xs + w / 2, [r["mmd_null"] for r in valid], w,
           label="real ↔ real null", color="#7f7f7f", alpha=0.85)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["class"] for r in valid], rotation=12)
    ax.set_ylabel("MMD (RBF, biased)")
    ax.set_title("Per-class MMD: §2.4 generated vs real test (lower = closer to real)")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"[fig] saved {out_path}")


# =============================================================================
# 3. Precision / Recall (Kynkäänniemi 2019) + Density / Coverage (Naeem 2020)
# =============================================================================
def pr_dc(real: np.ndarray, gen: np.ndarray, k: int = 5):
    if len(real) < k + 1 or len(gen) < k + 1:
        return None
    nn_real = NearestNeighbors(n_neighbors=k + 1).fit(real)
    real_rad = nn_real.kneighbors(real)[0][:, k]
    nn_gen = NearestNeighbors(n_neighbors=k + 1).fit(gen)
    gen_rad = nn_gen.kneighbors(gen)[0][:, k]
    D_gr = cdist(gen, real)
    D_rg = D_gr.T

    inside_real = (D_gr <= real_rad[None, :]).any(axis=1)
    precision = float(inside_real.mean())
    inside_gen = (D_rg <= gen_rad[None, :]).any(axis=1)
    recall = float(inside_gen.mean())

    inside_count = (D_gr <= real_rad[None, :]).sum(axis=1)
    density = float(inside_count.mean() / k)
    coverage = float((D_rg.min(axis=1) <= real_rad).mean())
    return {"precision": precision, "recall": recall,
            "density": density, "coverage": coverage}


def per_class_pr_dc(Z_test, Y_test, Z_gen, Y_gen, k: int = 5,
                     max_per_class: int = 400):
    results = []
    for c, name in enumerate(CLASSES):
        rt = Z_test[class_pos(Y_test, c)]
        gn = Z_gen[class_pos(Y_gen, c)]
        if len(rt) > max_per_class:
            rt = rt[rng.choice(len(rt), max_per_class, replace=False)]
        if len(gn) > max_per_class:
            gn = gn[rng.choice(len(gn), max_per_class, replace=False)]
        m = pr_dc(rt, gn, k=k)
        if m is None:
            results.append({"class": name, **{kk: None for kk in ("precision", "recall", "density", "coverage")},
                              "n_real": int(len(rt)), "n_gen": int(len(gn))})
            continue
        m["class"] = name
        m["n_real"] = int(len(rt))
        m["n_gen"] = int(len(gn))
        results.append(m)
        print(f"   [P/R-D/C] {name:14s}  P={m['precision']:.3f}  R={m['recall']:.3f}  "
              f"D={m['density']:.3f}  C={m['coverage']:.3f}")
    return results


def plot_pr_dc(results, out_path):
    valid = [r for r in results if r.get("precision") is not None]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    xs = np.arange(len(valid))
    w = 0.38
    axes[0].bar(xs - w / 2, [r["precision"] for r in valid], w, label="precision", color="#1f77b4")
    axes[0].bar(xs + w / 2, [r["recall"] for r in valid], w, label="recall", color="#ff7f0e")
    for i, r in enumerate(valid):
        axes[0].text(i - w / 2, r["precision"] + 0.01, f"{r['precision']:.2f}", ha="center", fontsize=8)
        axes[0].text(i + w / 2, r["recall"] + 0.01, f"{r['recall']:.2f}", ha="center", fontsize=8)
    axes[0].set_xticks(xs); axes[0].set_xticklabels([r["class"] for r in valid], rotation=12)
    axes[0].set_ylim(0, 1.05); axes[0].set_ylabel("score")
    axes[0].set_title("Per-class Precision / Recall (k=5)")
    axes[0].legend(fontsize=9); axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(xs - w / 2, [r["density"] for r in valid], w, label="density", color="#2ca02c")
    axes[1].bar(xs + w / 2, [r["coverage"] for r in valid], w, label="coverage", color="#d62728")
    for i, r in enumerate(valid):
        axes[1].text(i - w / 2, r["density"] + 0.02, f"{r['density']:.2f}", ha="center", fontsize=8)
        axes[1].text(i + w / 2, r["coverage"] + 0.02, f"{r['coverage']:.2f}", ha="center", fontsize=8)
    axes[1].set_xticks(xs); axes[1].set_xticklabels([r["class"] for r in valid], rotation=12)
    axes[1].set_ylabel("score")
    axes[1].set_title("Per-class Density / Coverage (k=5)")
    axes[1].legend(fontsize=9); axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"[fig] saved {out_path}")


# =============================================================================
# 4. Memorization check (NN distance histograms)
# =============================================================================
def memorization(Z_train, Z_test, Z_gen):
    nn_train = NearestNeighbors(n_neighbors=1).fit(Z_train)
    d_gen = nn_train.kneighbors(Z_gen)[0][:, 0]
    d_real_test = nn_train.kneighbors(Z_test)[0][:, 0]
    return d_gen, d_real_test


def plot_memorization(d_gen, d_real_test, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    bins = np.linspace(0, max(np.percentile(d_gen, 99), np.percentile(d_real_test, 99)), 40)
    axes[0].hist(d_real_test, bins=bins, alpha=0.55, label=f"real test → train (n={len(d_real_test)})", color="#1f77b4")
    axes[0].hist(d_gen, bins=bins, alpha=0.55, label=f"generated → train (n={len(d_gen)})", color="#ff7f0e")
    axes[0].axvline(np.median(d_real_test), color="#1f77b4", linestyle="--", linewidth=1)
    axes[0].axvline(np.median(d_gen), color="#ff7f0e", linestyle="--", linewidth=1)
    axes[0].set_xlabel("NN distance to training set (latent space)")
    axes[0].set_ylabel("count")
    axes[0].set_title("Memorization Check: NN-distance Histograms")
    axes[0].legend(fontsize=9)

    # CDFs
    sg = np.sort(d_gen); st = np.sort(d_real_test)
    axes[1].plot(st, np.linspace(0, 1, len(st)), label="real test → train", color="#1f77b4")
    axes[1].plot(sg, np.linspace(0, 1, len(sg)), label="generated → train", color="#ff7f0e")
    axes[1].set_xlabel("NN distance"); axes[1].set_ylabel("CDF")
    axes[1].set_title("CDF of NN distances")
    axes[1].legend(fontsize=9); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"[fig] saved {out_path}")


# =============================================================================
# 5. 2-D embedding (t-SNE — PHATE/UMAP fall back if absent)
# =============================================================================
def embed_2d(X: np.ndarray, method: str = "auto") -> Tuple[np.ndarray, str]:
    if method in ("auto", "phate"):
        try:
            import phate
            return phate.PHATE(n_jobs=-1, verbose=0).fit_transform(X), "phate"
        except ImportError:
            pass
    if method in ("auto", "umap"):
        try:
            import umap
            return umap.UMAP(n_components=2, random_state=SEED).fit_transform(X), "umap"
        except ImportError:
            pass
    return TSNE(n_components=2, perplexity=30, random_state=SEED, init="pca",
                learning_rate="auto").fit_transform(X), "tsne"


def plot_embedding(Z_test, Y_test, Z_gen, Y_gen, out_path, n_per_side: int = 800):
    n_real = min(n_per_side, len(Z_test))
    n_gen = min(n_per_side, len(Z_gen))
    real_idx = rng.choice(len(Z_test), n_real, replace=False)
    gen_idx = rng.choice(len(Z_gen), n_gen, replace=False)
    XR = Z_test[real_idx]
    YR = Y_test[real_idx]
    XG = Z_gen[gen_idx]
    YG = Y_gen[gen_idx]

    print(f"[embed] computing 2D embedding ({n_real} real + {n_gen} gen)...")
    t0 = time.time()
    emb, method = embed_2d(np.vstack([XR, XG]))
    print(f"[embed] {method} done in {time.time() - t0:.1f}s")
    eR = emb[:n_real]; eG = emb[n_real:]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    real_arg = YR.argmax(axis=1)
    gen_arg = YG.argmax(axis=1)
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for c, name in enumerate(CLASSES):
        m = real_arg == c
        if m.any():
            axes[0].scatter(eR[m, 0], eR[m, 1], s=10, alpha=0.7, color=palette[c], label=name)
        m = gen_arg == c
        if m.any():
            axes[1].scatter(eG[m, 0], eG[m, 1], s=10, alpha=0.7, color=palette[c], label=name)
    axes[0].set_title(f"Real test latents (K=150)  —  {method.upper()} 2D")
    axes[1].set_title("§2.4 generated latents (K=150)")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([]); ax.legend(fontsize=8, loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"[fig] saved {out_path}")
    return method


# =============================================================================
# 6. Driver
# =============================================================================
def main():
    os.makedirs(FIG_DIR, exist_ok=True)

    Z_train, Y_train, Z_test, Y_test, Z_gen, Y_gen, syn = load_artifacts()

    print("\n=== MMD (per class) ===")
    mmd = per_class_mmd(Z_train, Y_train, Z_test, Y_test, Z_gen, Y_gen)
    plot_mmd(mmd, os.path.join(FIG_DIR, "paper24_mmd.png"))

    print("\n=== Precision / Recall + Density / Coverage (per class) ===")
    prdc = per_class_pr_dc(Z_test, Y_test, Z_gen, Y_gen, k=5)
    plot_pr_dc(prdc, os.path.join(FIG_DIR, "paper24_pr_dc.png"))

    print("\n=== Memorization NN distances ===")
    d_gen, d_real = memorization(Z_train, Z_test, Z_gen)
    plot_memorization(d_gen, d_real, os.path.join(FIG_DIR, "paper24_memorization.png"))
    mem_summary = {
        "median_real_test_to_train": float(np.median(d_real)),
        "median_gen_to_train": float(np.median(d_gen)),
        "ratio_gen_over_real": float(np.median(d_gen) / np.median(d_real)),
        "n_real_test": int(len(d_real)),
        "n_gen": int(len(d_gen)),
    }
    print(f"   median d(real_test → train) = {mem_summary['median_real_test_to_train']:.3f}")
    print(f"   median d(gen → train)        = {mem_summary['median_gen_to_train']:.3f}")
    print(f"   gen/real ratio               = {mem_summary['ratio_gen_over_real']:.3f}  (≈1.0 ⇒ no memorization)")

    print("\n=== 2-D embedding (PHATE/UMAP/t-SNE) ===")
    method = plot_embedding(Z_test, Y_test, Z_gen, Y_gen,
                              os.path.join(FIG_DIR, "paper24_tsne.png"))

    out = {
        "K": 150,
        "n_real_train": int(len(Z_train)),
        "n_real_test": int(len(Z_test)),
        "n_gen": int(len(Z_gen)),
        "synth_meta": {"cfg_scale": float(syn["cfg_scale"]), "ddim_steps": int(syn["ddim_steps"]),
                        "class_names_synth": syn["class_names"]},
        "embedding_method": method,
        "mmd_per_class": mmd,
        "pr_dc_per_class": prdc,
        "memorization": mem_summary,
        "classes_used": CLASSES,
    }
    out_path = os.path.join(CKPT_DIR, "paper24_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[done] all figures in {FIG_DIR}")
    print(f"[done] numeric results -> {out_path}")


if __name__ == "__main__":
    main()
