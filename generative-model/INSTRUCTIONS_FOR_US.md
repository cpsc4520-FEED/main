# INSTRUCTIONS_FOR_US.md — How to run the latent DDPM

All commands run from the **project root** (the directory that contains
`generative-model/`, `embeddings/`, `data/`, `classifier.ipynb`, …).

> The folder is named `generative-model/` (with a hyphen), so we invoke scripts as
> `python3 generative-model/<file>.py …` rather than `python -m`.

---

## 0. One-time prerequisites

```bash
# verify Elias's AE checkpoints exist (they should already be in embeddings/)
ls embeddings/{50,75,100,125,150}b_RELUa_1000hs_1hl_ae.pth

# verify Python deps
python3 -c "import torch, numpy, pandas, sklearn, matplotlib; print(torch.__version__)"
```

---

## 1. Precompute latents (≈ 1 min)

Encodes every kept scan with the frozen AE; builds the patient-stratified
80/10/10 split; computes train-set μ, σ for normalization. Cache: `generative-model/checkpoints/`.

```bash
python3 generative-model/latents.py --K 150
```

You only need to run this **once per K**. The split (`split.json`) is K-agnostic
and is reused by `evaluate_trts.py` and `visualize.py`.

---

## 2. Smoke test the pipeline (≈ 30 sec on MPS)

Trains a tiny K=50 model for 300 steps and confirms loss decreases.

```bash
python3 generative-model/latents.py --K 50            # if not done already
python3 generative-model/train.py --K 50 --preset smoke
```

Expected: train loss drops from ~0.97 to ~0.50.

---

## 3. Train DDPM (overnight on Mac at K=150)

```bash
python3 generative-model/train.py --K 150 --preset mid
```

50 000 steps, EMA, periodic val + checkpoints to `generative-model/checkpoints/`.
Resume:

```bash
python3 generative-model/train.py --K 150 --preset mid \
    --resume generative-model/checkpoints/K150_mid_step25000.pt
```

---

## 4. Sample synthetic scans

```bash
python3 generative-model/sample.py \
    --K 150 \
    --ckpt generative-model/checkpoints/K150_mid_ema_step50000.pt \
    --n-per-class 500 \
    --cfg 2.0 --steps 100 \
    --out generative-model/checkpoints/synth_K150.pt
```

Output is a torch dict `{x, y, z0}` ready for downstream eval / augmentation.
`--mode paired` also generates each two-class combination.

---

## 5. Evaluate TRTS AUROC (paper headline number)

```bash
python3 generative-model/evaluate_trts.py \
    --K 150 \
    --synth generative-model/checkpoints/synth_K150.pt \
    --epochs 25
```

Trains a fresh CNN1D on synthetic, tests on real-held-out, and also runs the
TSTR ceiling. Writes `checkpoints/trts_report_K150.json`.

**What to expect** (rough targets — update in `ARCHITECTURE.md` §13 with actuals):

| run            | macro AUROC |
| -------------- | ----------: |
| TSTR (ceiling) |       ~0.61 |
| TRTS (mid)     |      ≥ 0.55 |
| TRTS (full)    |      ≥ 0.58 |

---

## 6. Visualize

```bash
# real vs synthetic time-domain scans, per class
python3 generative-model/visualize.py gallery --K 150 \
    --ckpt generative-model/checkpoints/K150_mid_ema_step50000.pt

# DDIM denoising trajectory, decoded at intermediate timesteps
python3 generative-model/visualize.py denoise-trajectory --K 150 \
    --ckpt generative-model/checkpoints/K150_mid_ema_step50000.pt

# 2-D PCA of real vs synthetic latents (per-class)
python3 generative-model/visualize.py latent-pca --K 150 \
    --ckpt generative-model/checkpoints/K150_mid_ema_step50000.pt --per-class 500

# training loss curve
python3 generative-model/visualize.py loss-curve --K 150 --preset mid
```

All figures saved to `generative-model/figures/`.

---

## Tips & gotchas

- **MPS NaN:** `tensor.to(device, non_blocking=True)` is broken on torch 2.10 + MPS
  (uninitialized memory, NaN propagates). Always use `tensor.to(device)`. The
  training script already does this.
- **Cache invalidation:** if you change preprocessing in `latents.py`, rerun with
  `--force`.
- **Different K:** call `latents.py --K <K>` once for that K before training.
- **YCRC cluster:** swap `--preset full`; the rest is unchanged.
- **Backend swap:** to use a different encoder (e.g., PCA-AE), edit `ae_loader.py:load_frozen_ae`.

---

## Quick all-in-one (overnight Mac, K=150)

```bash
python3 generative-model/latents.py --K 150 \
  && python3 generative-model/train.py --K 150 --preset mid \
  && python3 generative-model/sample.py --K 150 \
       --ckpt generative-model/checkpoints/K150_mid_ema_step50000.pt \
       --n-per-class 500 --cfg 2.0 --steps 100 \
  && python3 generative-model/evaluate_trts.py --K 150 \
       --synth generative-model/checkpoints/synth_K150.pt \
  && python3 generative-model/visualize.py gallery --K 150 \
       --ckpt generative-model/checkpoints/K150_mid_ema_step50000.pt \
  && python3 generative-model/visualize.py denoise-trajectory --K 150 \
       --ckpt generative-model/checkpoints/K150_mid_ema_step50000.pt \
  && python3 generative-model/visualize.py latent-pca --K 150 \
       --ckpt generative-model/checkpoints/K150_mid_ema_step50000.pt \
  && python3 generative-model/visualize.py loss-curve --K 150 --preset mid
```
