# §2.4 (UNet DDPM) — Generative-Quality Metrics for the Eval Writeup

> these are the per-class distributional metrics for the §2.4
> enhanced UNet DDPM, computed against real K=150 test latents on the same
> patient-stratified split we've been using. Yes, we did Precision/Recall
> and Density/Coverage as well. Everything's below; figures live in
> `generative-model/figures/`, raw numbers in
> `generative-model/checkpoints/paper24_results.json`, and the script that
> produced them is `generative-model/run_paper_24_figures.py` if you want
> to re-run with different settings.

## Setup at a glance

|                                           |                                                    |
| ----------------------------------------- | -------------------------------------------------- |
| Model                                     | §2.4 UNet DDPM (cluster-trained, full preset)      |
| Latent dim                                | K = 150                                            |
| Sampling                                  | CFG = 2.0, 100 DDIM steps, η = 0                   |
| Generations evaluated                     | 2 000 (500 per class)                              |
| Real latents                              | encoded from test split (1 017 scans)              |
| Classes (4-hot during diffusion training) | Pneumonia / COPD_Asthma / OtherLung / HeartFailure |

> ⚠ Three caveats to mention if you cite these numbers verbatim in the paper:
>
> 1. Our §2.4 model was trained with **4 classes** (not the 5-class scheme used in §2.3 and the paper's §2.1). For an apples-to-apples table next to your MLP numbers, we'd need to re-train and re-sample under the 5-class scheme. The qualitative conclusions (no memorization, high precision, moderate recall) don't depend on the label granularity.
> 2. The split used here is `numpy.random.default_rng(42)` from `latents.py`, not the notebook's `sklearn.GroupShuffleSplit` ×2 — same patient-stratification principle, slightly different test patients. Sizes: 7 379 train / 965 val / 1 017 test.
> 3. 2-D embedding falls back to **t-SNE** (PHATE/UMAP not installed locally). For the camera-ready, regenerate with PHATE for direct visual comparison to your §2.3 panel.

---

## 1. Maximum Mean Discrepancy (per class)

![MMD per class](figures/paper24_mmd.png)

Biased RBF-kernel MMD between real test latents and §2.4-generated latents (blue), against a real-vs-real null computed by splitting the real test set in half (gray). Lower = closer to real.

| class        | MMD real ↔ §2.4-gen | MMD null (real ↔ real) | ratio | n_test | n_gen |
| ------------ | ------------------: | ---------------------: | ----: | -----: | ----: |
| Pneumonia    |              0.0230 |                 0.0054 |  4.3× |    351 |   500 |
| COPD_Asthma  |              0.0050 |                 0.0044 |  1.1× |    322 |   500 |
| OtherLung    |              0.0101 |                 0.0038 |  2.7× |    728 |   500 |
| HeartFailure |              0.0091 |                 0.0054 |  1.7× |    466 |   500 |

**Interpretation for the writeup:** COPD_Asthma is essentially at the null floor. OtherLung and HeartFailure are within a small constant factor. Pneumonia (smallest training class — only 9.6% of training set) has the largest residual gap, consistent with under-coverage of a low-prevalence class. Overall pattern: distributional fidelity in latent space is comparable to MLP, with a tail effect on minority classes.

---

## 2. Precision / Recall and Density / Coverage (k = 5)

![Precision/Recall and Density/Coverage](figures/paper24_pr_dc.png)

Both standard formulations: precision/recall as in Kynkäänniemi et al. 2019, density/coverage as in Naeem et al. 2020. k = 5 nearest neighbors. Per-class on real test vs §2.4-generated latents, K = 150.

| class        | Precision | Recall | Density | Coverage |
| ------------ | --------: | -----: | ------: | -------: |
| Pneumonia    |     0.762 |  0.199 |   3.439 |    0.946 |
| COPD_Asthma  |     0.627 |  0.351 |   1.614 |    0.960 |
| OtherLung    |     0.685 |  0.333 |   2.803 |    0.973 |
| HeartFailure |     0.655 |  0.325 |   2.168 |    0.988 |

**Interpretation for the writeup:** Consistent pattern across classes — high precision (0.63–0.76), moderate recall (0.20–0.35), excellent coverage (0.95–0.99), elevated density (1.6–3.4). Reads as: generations land cleanly on the real manifold (precision, density, coverage) but don't yet fully span it (recall). Standard signature of an under-sampled DDPM that has captured the modes of the conditional distribution but assigns excess mass to manifold-interior points; cure is more sampling diversity (η > 0 in DDIM, or higher CFG temperature). **No mode collapse** — the high coverage rules that out.

---

## 3. Memorization check

![Memorization NN distances](figures/paper24_memorization.png)

For every generated latent we compute its 1-NN distance to the **training** set, and overlay against the same statistic for real-test latents.

|                        | median NN distance to training set |
| ---------------------- | ---------------------------------: |
| real test → train      |                          **7.492** |
| §2.4 generated → train |                          **6.851** |
| ratio (gen / real)     |                          **0.914** |

**Interpretation for the writeup:** Generated samples are _not_ closer to the training set than real held-out test scans are — the gen/real ratio is 0.91, well within the natural range and substantially above any "the generator is reproducing training samples" red line. Histograms overlap heavily (left panel); CDFs are nearly identical (right panel). **No detectable memorization.** Together with the high coverage from §2 above, this is the clean "no mode collapse, no memorization" claim for the abstract.

---

## 4. Manifold visualization (t-SNE; PHATE for camera-ready)

![2-D embedding of real vs §2.4-generated latents](figures/paper24_tsne.png)

2-D t-SNE of 800 real test + 800 §2.4-generated K=150 latents, colored by class. Two side-by-side panels, real on the left, generated on the right.

**Interpretation for the writeup:** Both panels show the **same global manifold structure with no clear class separation**. The generator is faithfully reproducing the un-class-separable manifold of the real data — visually confirming the §3.3 chance-AUROC classifier finding. The diffusion is _not_ inventing class structure that's absent from the source distribution (which it can't, by construction). Strong visual support for the abstract's "this reflects an underlying property of the information carried in the signals" claim.

---

## TL;DR for the abstract / eval section

For §2.4 specifically:

- **MMD:** within 1.1×–4.3× of real-vs-real null floor, varying inversely with class prevalence
- **Precision / Recall:** P ≈ 0.66–0.76, R ≈ 0.20–0.35
- **Density / Coverage:** D ≈ 1.6–3.4, **C ≥ 0.95**
- **Memorization NN-distance ratio:** 0.91 (no memorization)
- **t-SNE:** same global manifold, no class separation in either real or synthetic — visual support for the abstract's claim

The high-precision-moderate-recall pattern, combined with strong coverage and the memorization null, supports the abstract sentence: _"effective generation with no detectable mode collapse or memorization."_

---

## Reproducibility

```bash
# regenerate all four figures + JSON in one shot
python3 generative-model/run_paper_24_figures.py
```

Inputs the script reads (all already on disk):

- `generative-model/checkpoints/synth_K150.pt` — cluster-generated samples
- `generative-model/checkpoints/latents_K150.pt` — real AE-encoded latents
- `generative-model/checkpoints/split.json` — patient split

Outputs it writes:

- `generative-model/figures/paper24_mmd.png`
- `generative-model/figures/paper24_pr_dc.png`
- `generative-model/figures/paper24_memorization.png`
- `generative-model/figures/paper24_tsne.png`
- `generative-model/checkpoints/paper24_results.json`

If you want to re-run with the **5-class scheme** for a clean side-by-side with §2.3, the cleanest path is: re-train §2.4 with `n_classes=5`, re-sample 500 per class, re-run the script. ETA ~10 hours on A100. Let me know if we should kick that off — otherwise these 4-class numbers are the best we have to ship.

---

— Filippo & Emir
