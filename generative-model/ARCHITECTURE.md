# ARCHITECTURE.md — Class-conditional Latent DDPM for MIMIC IP Scans

> Living document. Update with new ablations, numbers, and decisions as the
> project evolves toward a publishable artifact (CPSC-4520 paper → ICLR / NeurIPS
> biomedical track / similar venue).

## 1. Problem & motivation

We are given **MIMIC ECG-impedance scans** (1500-D 1-D waveforms, 25 Hz × 60 s)
labeled with multi-hot ICD-9 chapters. The downstream evaluator is a small CNN1D
multi-label classifier over 4 respiratory-focused classes:

| idx | name          | rule (ICD-9)   |
|----:|---------------|----------------|
|  0  | Pneumonia     | 480 ≤ n ≤ 488  |
|  1  | COPD_Asthma   | 490 ≤ n ≤ 496  |
|  2  | OtherLung     | 510 ≤ n ≤ 519  |
|  3  | HeartFailure  | n == 428       |

The MIMIC dataset is small (≈9.4 k labeled scans after filtering) and class-imbalanced.
Synthetic-data augmentation via a **class-conditional generative model** is a natural
remedy. The proposal grade explicitly recommended this:

> "You could think about creating a low-dimensional latent space for the data
> (using an autoencoder) and using diffusion in that space."  — proposal feedback (`proposal/`)

## 2. Pipeline

```
   raw scan x (1500)
        │
        ▼
   ┌──────────────────────┐
   │  Elias's frozen AE   │  bottleneck K ∈ {50, 75, 100, 125, 150}
   │  (1500 → K → 1500)   │  test MSE 0.015 at K=150
   └──────────────────────┘
        │
        ▼  z₀ ∈ ℝ^K
   ┌──────────────────────┐
   │ latent normalization │  μ, σ from TRAIN split only
   │ z̃₀ = (z₀ - μ) / σ    │
   └──────────────────────┘
        │
        ▼  z̃₀  ──── (forward)  z̃_t = √ᾱ_t z̃₀ + √(1-ᾱ_t) ε
   ┌──────────────────────┐
   │  ConditionalUNet1D   │  predicts ε
   │  (FiLM cond on t, y) │  ~3M (mid) / 7M (full) params
   └──────────────────────┘
```

For sampling, we run DDIM in reverse over the trained UNet, with classifier-free
guidance (CFG); the predicted z̃₀ is denormalized then decoded through the AE to
produce a synthetic scan x̂ ∈ ℝ^1500.

## 3. Latent encoder (frozen AE)

We use Elias's pretrained `AE` (`embeddings/ae_embedding.py`). Architecture:

| layer | shape |
|-------|-------|
| Linear | 1500 → 1000 |
| ReLU |  |
| Linear | 1000 → K |
| (decoder mirrors) | K → 1000 → 1500 |

We load `embeddings/{K}b_RELUa_1000hs_1hl_ae.pth` with `requires_grad=False` and
`eval()`, so its weights are never updated. Default K=150 (best reconstruction).

The interface used: `AE.encode(x_batch)` returns `z (B, K)`; `AE.decode(z_batch)`
returns `x̂ (B, 1500)`.

## 4. Diffusion formulation

**Forward.** Standard DDPM (Ho et al. 2020):

> q(z̃_t | z̃₀) = 𝒩(z̃_t ; √ᾱ_t z̃₀, (1 - ᾱ_t) I)

with linear β-schedule β ∈ [1e-4, 2e-2], T=1000 (mid/full) or T=200 (smoke).

**Reverse.** ε-prediction parameterization. The trained UNet is queried at
sub-sampled DDIM timesteps (η=0, deterministic) to produce ẑ₀.

**Classifier-free guidance.** During training we randomly replace y with a zero
vector (the unconditional class) with probability p_drop = 0.1. At sample time:

> ε̂ = (1 + w) ε_θ(z̃_t, t, y) − w ε_θ(z̃_t, t, ∅)

with default w = 2.0.

## 5. Denoising network — `ConditionalUNet1D`

The K-D latent is treated as a length-K, 1-channel "signal" and zero-padded
right to the next multiple of 4 (so 3 stages of stride-2 pooling work cleanly).

| stage | resolution | channels (mid) | channels (full) |
|-------|-----------:|--------------:|--------------:|
| input  | K_padded  | 1 → 64       | 1 → 96        |
| down 1 | K/1       | 64           | 96            |
| down 2 | K/2       | 128          | 192           |
| down 3 | K/4 (bot) | 256 + attn   | 384 + attn    |
| up 2   | K/2       | 128          | 192           |
| up 1   | K/1       | 64           | 96            |
| output | K_padded  | 64 → 1       | 96 → 1        |

Each stage has 2 ResBlocks (GroupNorm → SiLU → Conv1d → FiLM → GroupNorm → SiLU →
Dropout(0.1) → Conv1d + skip). The bottleneck has a single self-attention head.

The **final conv is zero-initialized** so the network output is ε̂ ≈ 0 at start of
training (initial loss ≈ ‖noise‖² ≈ 1.0); this gives stable early dynamics.

## 6. Conditioning protocol

```
t  ─▶ sinusoidal-emb  ─▶ MLP  ──┐
                                 ├─▶ Linear ─▶ FiLM (γ, β) per ResBlock
y  ─▶ Linear            ────────┘
```

`y` is the 4-D multi-hot class vector (zeros for unconditional). FiLM applies
`x*(1+γ) + β` per channel inside every ResBlock.

## 7. Latent normalization

We compute per-dimension mean μ and std σ of z₀ over the **train split only**.
At training time, the diffusion operates on z̃₀ = (z₀ − μ) / σ. At sample time
we denormalize before decoding. This is the same trick Stable Diffusion uses
to make the latents approximately N(0, 1).

Cached as `checkpoints/latent_stats_K{K}.pt`.

## 8. Training

| knob | smoke | mid | full |
|---|---|---|---|
| T (diffusion steps) | 200 | 1000 | 1000 |
| base_ch / mults | 32 / (1,2,2) | 64 / (1,2,4) | 96 / (1,2,4) |
| time / class emb | 128 | 256 | 384 |
| optimizer | AdamW | AdamW | AdamW |
| weight decay | 0 | 0 | 0 |
| lr (cosine) | 2e-4 | 1e-4 | 1e-4 |
| batch | 64 | 256 | 512 |
| steps | 300 | 50 000 | 200 000 |
| EMA decay | 0.999 | 0.999 | 0.9995 |
| CFG drop | 0.1 | 0.1 | 0.1 |
| grad clip | 1.0 | 1.0 | 1.0 |
| ddim steps (sample) | 25 | 100 | 200 |
| CFG scale (sample) | 1.5 | 2.0 | 2.5 |

Optimizer is **AdamW** with weight_decay=0 (the diffusion ε-prediction loss is
self-regularizing). Cosine LR decays to 10% of base over the full training.
EMA is applied every step on a shadow copy; sampling uses EMA weights.

**Apple Silicon note.** `tensor.to(device, non_blocking=True)` on torch 2.10 + MPS
returns uninitialized device memory on the first batch and produces NaN
training. `train.py` uses blocking copies. Documented inline.

## 9. Sampling

DDIM (η=0) over a uniform sub-grid of the T-step schedule. With CFG scale w:

```
ẑ_{t-1} = √ᾱ_{t-1} ẑ₀ + √(1-ᾱ_{t-1}) ε̂
ẑ₀      = (z̃_t - √(1-ᾱ_t) ε̂) / √ᾱ_t
ε̂        = (1+w) ε_θ(z̃_t, t, y) - w ε_θ(z̃_t, t, ∅)
```

After all DDIM steps, denormalize: z₀ = σ ⊙ ẑ₀ + μ. Decode: x̂ = AE.decode(z₀).

`sample.py` supports `--mode single` (one positive class per scan) and
`--mode paired` (each pair of two positive classes too — for combinatorial
augmentation).

## 10. Evaluation: TRTS / TSTR

Both runs use the patient-stratified split saved in `checkpoints/split.json`.

- **TSTR (ceiling):** train CNN1D on real-train, test on real-test.
- **TRTS (the headline):** train CNN1D on synthetic data, test on real-test.

Reported metrics:
- macro-AUROC (primary)
- per-class AUROC (sanity per label)
- macro-F1 @ threshold 0.5

The CNN1D classifier (`cnn1d.py`) is a 1-to-1 reproduction of the architecture
from `classifier.ipynb` — 3 Conv1d blocks (32 → 64 → 128) with BN+ReLU, MaxPool
stride-2, AdaptiveAvgPool, FC(128, 4). Two-channel input: z-scored time + z-scored
FFT magnitude.

## 11. Limitations & next steps

- **AE bottleneck imposes a fidelity ceiling.** Reconstruction MSE 0.015 at K=150
  is good but not zero — TRTS AUROC is upper-bounded by what an AE-decoded scan
  can encode. Headroom is in (a) higher K, (b) a better encoder.
- **Encoder is frozen.** Future ablation: finetune AE jointly with diffusion.
- **No frequency-domain conditioning.** Proposal feedback suggested generating
  in frequency or wavelet space — easy to swap behind the `load_frozen_ae` interface.
- **Class imbalance.** OtherLung is over-represented. Add weighted sampling at
  training and at synthesis time.
- **Single GPU / MPS.** No DDP; single-device training.

## 12. Reproduction

See `INSTRUCTIONS_FOR_US.md` for exact commands. Pinned packages:
torch 2.10, numpy 2.4, scikit-learn 1.8, matplotlib 3.10.

## 13. Running log of decisions

- **2026-05-02** — initial commit. Decision: **K=150**, default preset = `mid`.
  Pipeline tested end-to-end at K=50 / smoke preset; loss decreased 0.97 → 0.49
  in 300 steps on MPS.
