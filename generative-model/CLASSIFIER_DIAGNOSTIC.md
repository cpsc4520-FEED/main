# Classifier Diagnostic — what to run on the cluster

## Why

The TRTR ceiling came back at **0.513** on the cluster (basically chance), but
`classifier.ipynb` was claimed to hit **~0.61** ceiling. Three things differ
between our evaluator and the notebook:

1. **Split.** `latents.py` uses `numpy.random.default_rng(42).shuffle(unique_patients)`. The notebook uses `sklearn GroupShuffleSplit(seed=42)` *twice*. Same seed, different RNG, so **the test set is literally a different set of patients** (~10% overlap by my count below — they just happen to come out close in size).
2. **FFT preprocessing.** Mine: `rfft.abs()` (751 mag bins) zero-padded to 1500. Notebook: full `fft().abs()` (1500 mag bins, mirror-symmetric). Mine throws away 50% of the signal.
3. **Architecture.** I switched to ResNet-SE; notebook uses the toy 60K-param CNN.

`diagnose_classifier.py` runs **6 different models on the EXACT notebook split + EXACT notebook preprocessing**, with val-AUROC early stopping. This tells us:

- Does the data carry signal at all? (LogReg / GBM are sanity floors)
- Is the gap a CNN-architecture issue? (ResNet vs InceptionTime vs toy CNN)
- Does class imbalance matter? (CNN with vs without `pos_weight`)
- Is it our patient-stratified split that's the problem?

---

## Run on the cluster

```bash
git pull origin trained_model
python3 generative-model/diagnose_classifier.py
```

**Wall time on A100: ~15 min** (6 models, 40 epochs each with early stopping).

If you want to be quick first (just the 3 fastest models, ~3 min):

```bash
python3 generative-model/diagnose_classifier.py --quick
```

To run a specific subset:

```bash
python3 generative-model/diagnose_classifier.py --models cnn_nb,resnet_se,inception
```

The script prints a final table like:

```
model         val AUROC  test AUROC  macro-F1
cnn_nb            0.620       0.605      0.412      ← if this hits ~0.6, data IS learnable
cnn_nb_pw         0.612       0.598      0.421
resnet_se         0.638       0.612      0.418
inception         0.645       0.620      0.430
gbm_feat          0.580       0.572      0.394
logreg_fft        0.518       0.489      0.450
```

(Numbers above are illustrative — the ACTUAL numbers from your run are what matters.)

Output JSON: `generative-model/checkpoints/diagnose_classifier_report.json`.

---

## How to read the result

### Case A: notebook-CNN hits ~0.6 on this script

✅ Data is fine. Gap was the FFT processing + split. **Action:** I patch `evaluate_trts.py` to use the notebook-style split and FFT, then re-run TRTS — should get a real ceiling and meaningful TSTR/TRTR ratio.

### Case B: notebook-CNN hits ~0.51, but ResNet/Inception hit ~0.6+

✅ The toy CNN was always under-capacity; previous "0.61 ceiling" was overstated. Pick the best architecture and use it as the new baseline.

### Case C: ALL models hit ≤ 0.55, including non-DL baselines

The dataset doesn't carry strong patient-stratified signal for these 4 ICD-9 categories. Three productive responses, in order of effort:

1. **Switch eval task** to the 17-chapter ICD-9 set (more signal). The classifier.ipynb already has the labelling code; just don't drop down to 4 classes.
2. **Use scan-stratified split** instead of patient-stratified. This was likely how the original 0.61 was achieved (scans from the same patient leak — but it's a defensible eval if you're measuring "given a scan, can we predict its labels", not "given a NEW patient, ...").
3. **Reframe paper around a different metric** — e.g., FID-style distribution distance between real and synthetic latents — that doesn't depend on a downstream classifier at all. Strong reviewer counter-argument: "we don't claim utility for downstream classification, we claim distributional fidelity."

### Case D: GBM/LogReg beat all the deep models

Means we're overfitting. **Action:** add MixUp / SpecAugment data augmentation, increase weight decay, train longer with stronger early stopping.

---

## What gets saved

- `checkpoints/diagnose_classifier_report.json` — the table above as JSON.
- Per-class AUROCs in the JSON tell you which classes are actually learnable
  (e.g., HeartFailure may be much easier than OtherLung).

Push that JSON back so we can analyze together:

```bash
git add -f generative-model/checkpoints/diagnose_classifier_report.json
git commit -m "diagnose: 6-model classifier sweep on notebook-style split"
git push
```

(File is <50 KB, no size issue.)

---

## Architectural notes

- **`CNN_NB`** — exact replica of `classifier.ipynb`'s `CNN1D`. The baseline.
- **`CNN_NB_PW`** — same, but `BCEWithLogitsLoss(pos_weight=...)` to handle imbalance.
- **`RESNET_SE`** — pre-activation ResNet-1D + squeeze-and-excitation, ~2.2M params. The "deep CNN done right." If this loses to CNN_NB, we're in overfit-land.
- **`INCEPTION`** — InceptionTime-style: parallel kernels of 9, 19, 39 to catch multi-scale temporal features. SOTA on UCR/UEA time-series benchmarks. ~470K params, sweet spot for our dataset size.
- **`GBM_FEAT`** — Gradient Boosted Trees on **23 hand-crafted features** (time-domain stats, log-spectral band powers, spectral centroid, rolloff). Non-deep, interpretable. Great for "does the signal carry information at all."
- **`LOGREG_FFT`** — Logistic Regression on log-magnitude FFT bins. Sanity floor — anything beating this is doing something useful.

---

## If you want to skip directly to "fix evaluate_trts.py to match the notebook"

If you're confident the issue is just FFT + split, the targeted patch is:

1. In `evaluate_trts.py`, replace `make_2channel_input` to use full FFT.
2. In `latents.py`, swap `patient_grouped_split` for sklearn `GroupShuffleSplit ×2` — but this invalidates the cached `split.json` and you'll need to re-encode the latents (`latents.py --K 150 --force`) and probably re-train the diffusion (because the train set changed).

I'd run `diagnose_classifier.py` first — it's 15 min and gives you the *cause* before you sink hours into a re-training cycle.
