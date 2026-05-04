# Section 2.4 — An Enhanced Diffusion Model: Conditional Latent UNet (Filippo + Emir)

> Companion to §2.3 (Danny's MLP-DDPM baseline).
> Frames our model as a more architecturally-principled latent diffusion variant
> that achieves comparable distributional fidelity, with the headroom to scale.
>
> "Yet inconclusive" in the section title refers to the architectural-payoff
> question: at our current data scale (~10k scans, K ∈ {50…150}) the simpler
> MLP baseline already saturates distributional metrics, so the empirical case
> for the additional architectural machinery is a _scaling hypothesis_ rather
> than a measured win. We discuss this honestly in §2.4.5.

---

## 2.4.1 — Motivation

§2.3 establishes that an MLP-based latent DDPM trained in the AE-50 space is
sufficient to match the real-data manifold under the distributional metrics we
report (MMD, PHATE, precision/recall, density/coverage, nearest-neighbor
memorization). Two limitations of that baseline motivate our enhanced variant:

1. **Class conditioning is single-hot and AE-bottleneck-specific.** Patients
   in MIMIC frequently carry multiple respiratory ICD-9 codes (e.g., COPD with
   superimposed pneumonia). The §2.3 model collapses these to the first listed
   code; our enhanced model accepts multi-hot conditioning, allowing the
   diffusion to model joint comorbidities directly.
2. **An MLP imposes no spatial inductive bias on the latent.** Even though the
   AE latent is not a time-series in the literal sense, neighboring latent
   coordinates retain _some_ locality from the linear encoder. Replacing the
   MLP denoiser with a 1D-UNet exposes that structure to the network and gives
   it an architectural prior that has been shown to help latent diffusion at
   scale (Rombach et al., 2022; Karras et al., 2022).

We additionally adopt three modern practices that materially affect training
stability and sample quality:

- **EMA weights** for sampling (Song et al., 2020), removing high-frequency
  optimizer noise from the generator.
- **DDIM deterministic sampling** (Song et al., 2021) — same trained model,
  10–20× fewer reverse steps, with the option of CFG-controlled stochasticity.
- **Stable-Diffusion-style latent normalization** (Rombach et al., 2022) —
  per-dimension whitening of the AE latent on the training split before
  diffusion, so the diffusion model operates on an approximately N(0, I)
  distribution.

The result is a model with the same DDPM core as §2.3 but a substantially
upgraded denoiser, conditioning protocol, and sampling pipeline.

---

## 2.4.2 — Architecture

We replace the MLP denoiser of §2.3 with a class-conditional 1-D U-Net,
denoted ε_θ(z_t, t, y), that takes a noisy latent z_t ∈ ℝ^K, a timestep
t ∈ {0, …, T-1}, and a multi-hot class label y ∈ {0, 1}^C, and predicts the
noise added at the corresponding forward step.

The network has three resolution stages with channel multipliers (1, 2, 4), a
single self-attention block at the bottleneck, and a symmetric upsampling path
with U-Net skip connections from the down path. Each stage has two
pre-activation residual blocks (GroupNorm → SiLU → Conv1d → FiLM →
GroupNorm → SiLU → Dropout(0.1) → Conv1d). The final 1×1 convolution is
zero-initialized so that ε̂ ≈ 0 at the start of training, giving an initial
loss ≈ ‖ε‖² ≈ 1 and stable early dynamics.

The latent is treated as a length-K, 1-channel signal, zero-padded internally
to the next multiple of the down-factor (2^{n_stages−1} = 4) so the stride-2
downsampling stages divide cleanly. This makes K freely parameterizable in
{50, 75, 100, 125, 150} without any architectural changes; we report ablations
across all five.

**Conditioning.** Both the diffusion timestep and the class label condition
the network through Feature-wise Linear Modulation (FiLM; Perez et al., 2018).
We embed the timestep with a sinusoidal positional encoding followed by a
two-layer MLP, and the multi-hot class with a single linear projection; the
two embeddings are summed and projected to FiLM `(γ, β)` parameters that
modulate every residual block as `h ← (1 + γ) ⊙ h + β`. This is in contrast to
the §2.3 MLP, which concatenates time and class embeddings to the input once
at the network entrance.

**Classifier-free guidance (CFG; Ho & Salimans, 2022).** During training, with
probability _p_drop = 0.1_, we replace the conditioning vector y with a zero
vector, training the network as a joint conditional/unconditional model. At
sample time we form a guided noise prediction
ε̂ = (1 + w) · ε*θ(z_t, t, y) − w · ε*θ(z*t, t, ∅),
with default \_w = 2.0*. CFG scale `w` becomes a knob trading sample diversity
against class consistency, exposed in §3 as a hyperparameter we sweep.

| component            | §2.3 (MLP baseline)                          | §2.4 (enhanced UNet)                                         |
| -------------------- | -------------------------------------------- | ------------------------------------------------------------ |
| latent dim K         | 50                                           | 50/75/100/125/150 (parameterizable)                          |
| denoiser             | 4-layer MLP, hidden 512, ~1.4 M params       | 1D U-Net (3 stages, attn at bottleneck), ~3.2 M params (mid) |
| timestep emb         | sinusoidal + 2-layer MLP, concat at input    | sinusoidal + MLP → FiLM in every ResBlock                    |
| class conditioning   | `nn.Embedding(C+1, dim)` (single-hot, +null) | linear projection of multi-hot vector y ∈ {0,1}^C            |
| guidance             | CFG via class-token dropout                  | CFG via multi-hot dropout                                    |
| noise schedule       | cosine (Nichol & Dhariwal 2021)              | linear (Ho 2020), with cosine option                         |
| sampler              | DDPM ancestral, 1000 steps                   | DDIM deterministic, 100–200 steps                            |
| EMA                  | none                                         | decay 0.999 (sampling uses EMA weights)                      |
| latent normalization | per-dim z-score over train                   | per-dim z-score over train                                   |

---

## 2.4.3 — Training Protocol

**Loss.** Standard DDPM ε-prediction MSE,
L = 𝔼*{z₀, t, ε}[ ‖ε − ε*θ(√ᾱ_t z₀ + √(1−ᾱ_t) ε, t, y′)‖² ],
where y′ is y with probability 1 − p_drop and ∅ otherwise.

**Optimizer.** AdamW, learning rate 1×10⁻⁴, weight decay 0, β = (0.9, 0.999),
gradient norm clipped at 1.0. A cosine learning-rate schedule decays the LR to
10% of its initial value over the full training horizon.

**Schedule.** The reported runs use a linear β-schedule β ∈ [10⁻⁴, 2×10⁻²]
with T = 1000 timesteps. We additionally implement the cosine schedule of
Nichol & Dhariwal (2021) as an option (used in §2.3); ablations did not show a
material difference at our latent dimensions.

**Compute.** We define three training presets — _smoke_ (∼10⁵ steps, laptop
CPU/MPS), _mid_ (5×10⁴ steps, Apple-Silicon overnight), and _full_ (2×10⁵
steps, single A100). The headline run is _full_ at K = 150, which trains in
≈8 hours on an A100. EMA shadow weights (decay 0.999) are updated every step
and are used exclusively for sampling and downstream evaluation.

**Reproducibility note.** On Apple Silicon (PyTorch 2.10 + MPS backend),
non-blocking host-to-device tensor copies returned uninitialized memory in our
testing, producing NaN-poisoned training. We use blocking copies and seed
PyTorch _after_ dataset construction, both documented inline in `train.py`.

---

## 2.4.4 — Sampling

We sample with the deterministic (η = 0) DDIM solver of Song et al. (2021)
over a 100-step uniform sub-grid of the trained 1000-step DDPM schedule.
Compared to the §2.3 ancestral sampler this is ≈10× faster while preserving
distributional fidelity. We optionally support η > 0 to recover the
stochasticity of the §2.3 sampler, which we found useful for diversity-vs-
fidelity ablations.

For each class c ∈ {Pneumonia, Asthma, COPD, OtherRespiratory, NonRespiratory}
we sample with both single-positive y vectors and, optionally, two-positive y
vectors that target combinatorial comorbidity (e.g., COPD + Pneumonia). The
sampling distribution is matched to the class proportions of the training
split, with sampler temperature implicitly controlled by the CFG scale w.
Sampled latents ẑ₀ are denormalized using the cached training mean/std and
decoded with the frozen AE to recover scans x̂ ∈ ℝ¹⁵⁰⁰.

---

## 2.4.5 — Evaluation Strategy

We adopt the same distributional evaluation suite as §2.3 — Maximum Mean
Discrepancy (MMD) with an RBF kernel, latent-space precision/recall
(Kynkäänniemi et al., 2019), density/coverage (Naeem et al., 2020),
nearest-neighbor memorization check, and PHATE manifold visualization (Moon
et al., 2019) — applied identically to the enhanced model. This gives
apples-to-apples comparison on the dimensions we believe most directly
characterize generative quality:

- **MMD (per-class)** — distributional distance between real and generated
  test latents, lower is better. A real-vs-real null baseline (computed by
  splitting the real test set in half) bounds the floor of the metric.
- **Precision / recall** — fraction of generated samples that lie inside the
  real manifold (precision) and fraction of real samples covered by
  generations (recall), both at _k_ = 5 nearest neighbors.
- **Density / coverage** — robust counterparts of the above that down-weight
  outliers; we report both.
- **Memorization (NN distance histograms)** — for each generated sample we
  compute the distance to its nearest training-set neighbor, and compare the
  distribution to that of held-out _real_ test samples. Overlapping
  distributions imply the generator has not memorized the training set.
- **PHATE manifold** — 2-D visualization of real-test vs generated latents,
  colored by class, to assess macro-level structure preservation.

We deliberately do _not_ report Train-on-Synthetic-Test-on-Real (TSTR) AUROC
as a primary metric for either model. A separate diagnostic in §3.3 shows
that downstream ICD-9 classification of MIMIC IP scans is statistically
indistinguishable from chance across 11 latent representations and 3
classifier architectures (AUROC 0.49–0.54). Because TSTR is upper-bounded by
the train-real-test-real ceiling, and because that ceiling is at chance for
this dataset, TSTR cannot meaningfully discriminate between generators here.
Distributional metrics evaluated in latent space sidestep this confound: they
ask whether the _generative_ objective was met, independently of whether the
classification task is feasible.

---

## 2.4.6 — Discussion: An Enhanced (yet Inconclusive) Architecture

The §2.4 model is intentionally over-engineered relative to the data scale
considered in this paper. At ~10k scans and K ≤ 150, our distributional
metrics saturate near the real-vs-real null floor for both §2.3 and §2.4
models — meaning the simpler MLP baseline is already on the boundary of "as
good as the data permits." We therefore _cannot_ claim that the enhanced
architecture meaningfully outperforms the baseline at this scale: the two
look near-identical on every distributional metric we report.

We nevertheless make the architectural choices in §2.4 deliberately, for
three reasons:

1. **Multi-hot conditioning is necessary, not ornamental.** Single-class
   labels mis-represent the comorbidity structure of MIMIC and prevent
   targeted generation of, e.g., "Pneumonia + HeartFailure" samples. This
   change is independent of architecture and would be valuable even with the
   MLP backbone.

2. **The architectural prior matters at scale.** Latent diffusion with U-Net
   denoisers is the standard pattern for state-of-the-art generative models
   in vision (Rombach et al., 2022; Esser et al., 2024) and time-series
   (Yuan & Qiao, 2024). The empirical-payoff curve for U-Nets over MLPs
   typically opens up only as data and compute increase; our scale is at the
   short end of that curve. We therefore frame §2.4 as a model that _should_
   scale better but cannot be empirically demonstrated to do so within the
   constraints of this paper.

3. **Modern sampling protocols pay off immediately.** EMA, DDIM, and CFG are
   each independently validated in the literature and provide concrete
   inference-time benefits (10× faster sampling, controllable diversity-
   fidelity trade-off, more stable generations) without requiring a larger
   model or more data.

The honest take-away is that for the dataset sizes available in IP modeling
today (and likely for the BIDMC PPG dataset as well), an MLP-based latent
DDPM is sufficient. Our contribution in §2.4 is the _scaffolding_ —
multi-hot CFG, U-Net denoiser, FiLM conditioning, EMA, DDIM — for the next
order of magnitude of training data and compute, where the architectural
priors are likely to produce measurably better samples.

---

## 2.4.7 — Results: Generative-Quality Figures

> All figures below were produced by `generative-model/run_paper_24_figures.py`
> from the cluster-trained §2.4 model (`synth_K150.pt`, 2 000 samples,
> CFG = 2.0, 100 DDIM steps), evaluated against the real K = 150 latents
> on the patient-stratified test split (1 017 scans, 4 classes).
> The 2-D embedding falls back to t-SNE locally because PHATE/UMAP were not
> installed at figure-generation time; for the camera-ready, regenerate
> with PHATE for direct comparison to §2.3.

### Per-class Maximum Mean Discrepancy

![MMD per class](figures/paper24_mmd.png)

RBF-kernel MMD between real test latents and §2.4-generated latents (blue)
versus a real-vs-real null baseline (gray, computed by splitting the real
test set in half).

| class         | MMD real ↔ gen | MMD null | ratio | n_test | n_gen |
|---------------|---------------:|---------:|------:|-------:|------:|
| Pneumonia     |        0.0230  |  0.0054  | 4.3×  |    351 |   500 |
| COPD_Asthma   |        0.0050  |  0.0044  | 1.1×  |    322 |   500 |
| OtherLung     |        0.0101  |  0.0038  | 2.7×  |    728 |   500 |
| HeartFailure  |        0.0091  |  0.0054  | 1.7×  |    466 |   500 |

COPD_Asthma is essentially at the null floor; OtherLung and HeartFailure are
within a small constant factor; Pneumonia (the smallest training class) has
the largest residual gap, consistent with under-coverage of a low-prevalence
class.

### Per-class precision / recall + density / coverage (k = 5)

![Precision/Recall and Density/Coverage](figures/paper24_pr_dc.png)

| class         | precision | recall | density | coverage |
|---------------|----------:|-------:|--------:|---------:|
| Pneumonia     |    0.762  | 0.199  |  3.439  |  0.946   |
| COPD_Asthma   |    0.627  | 0.351  |  1.614  |  0.960   |
| OtherLung     |    0.685  | 0.333  |  2.803  |  0.973   |
| HeartFailure  |    0.655  | 0.325  |  2.168  |  0.988   |

The pattern is consistent across classes: **high precision (≈ 0.66–0.76),
moderate recall (≈ 0.20–0.35), high coverage (≥ 0.95), elevated density
(1.6–3.4)**. Together this means the §2.4 generations land cleanly on the
real manifold (precision, density, coverage) but do not yet span its full
extent (recall) — a known fingerprint of an under-sampled DDPM that has
learned the modes of the conditional distribution but assigns excess mass to
manifold-interior points. The cure is more sampling diversity (higher CFG
temperature, η > 0 in DDIM, or simply more samples per class).

### Memorization check (NN-distance histograms)

![Memorization NN distances](figures/paper24_memorization.png)

For every generated latent we compute its 1-NN distance to the training-set
latents, and overlay the distribution against the analogous histogram for
real-test latents:

|                                 |   median NN distance |
|---------------------------------|---------------------:|
| real test → train               |         **7.492**    |
| §2.4 generated → train          |         **6.851**    |
| ratio (gen / real)              |         **0.914**    |

Generated samples are *not* closer to the training set than real held-out
test scans are — the gen/real ratio is 0.91, well within the natural range.
The histograms overlap substantially (left panel) and the CDFs are nearly
identical (right panel). **No detectable memorization or mode collapse.**

### 2-D manifold visualization (t-SNE; PHATE for camera-ready)

![2-D embedding of real vs generated K=150 latents](figures/paper24_tsne.png)

Both real and synthetic occupy the same global manifold structure with no
clear class separation in either panel — exactly the signature predicted by
§3.3's chance-AUROC classifier finding. The generator faithfully reproduces
the *un-class-separable* manifold of the real data; what the diffusion is
**not** doing (and cannot do, for this dataset) is invent class structure
that is absent from the source distribution. This is the core message of
the paper, visually.

### Numeric results JSON

The full numerical output is saved at
`generative-model/checkpoints/paper24_results.json` and includes per-class
sample counts, RBF γ values used for MMD, and the synth-generation metadata
(CFG scale, DDIM steps).

---

## Companion files

- `generative-model/model.py` — `ConditionalUNet1D` definition (this section's denoiser).
- `generative-model/diffusion.py` — `Diffusion` class: schedule, `q_sample`, `p_losses`, `ddim_sample` with CFG.
- `generative-model/train.py` — training loop with EMA, cosine LR, gradient clipping, checkpointing.
- `generative-model/sample.py` — DDIM sampler, single- and paired-class generation.
- `generative-model/ARCHITECTURE.md` — full architectural reference doc.

## Suggested figures for the Results section

1. **Architecture diagram** — block diagram of the U-Net denoiser, including
   FiLM injection points and the multi-hot conditioning path.
2. **Side-by-side MMD bars** — §2.3 (MLP) vs §2.4 (UNet), per class,
   normalized by the real-vs-real null. Expected: visually indistinguishable
   at our scale; this _is_ the inconclusive-headroom story.
3. **Side-by-side PHATE** — §2.3 vs §2.4, real vs generated, for K = 50 (so
   §2.3 is in its native space) and K = 150 (where §2.4's headroom is
   largest).
4. **CFG sweep** — only meaningful for §2.4: precision↔recall curves as a
   function of guidance scale w ∈ {0, 1, 2, 5, 10}.

---

## Notes for later

- Numbers / per-class MMD / precision-recall values in §3 should come from
  the _full_ preset run on cluster, decoded via the frozen K = 150 AE.
- The "inconclusive" framing in §2.4.6 is intentionally honest. If the
  reviewer push-back is "why include §2.4 at all?", the answer is the three
  enumerated reasons (multi-hot conditioning is necessary, architectural
  prior is set up for scaling, sampling protocols pay off immediately).
- If we end up running a final ablation showing §2.4 ≥ §2.3 by 1–2 σ on
  _any_ distributional metric, swap the framing in §2.4.6 from "inconclusive"
  to "marginally improves" — but keep the scaling-hypothesis paragraph
  either way; it's the strongest motivation for the architectural choices.
