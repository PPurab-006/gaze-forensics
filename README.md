# `gaze-forensics`: Human Gaze vs. Forensic Detector Attribution Across Localized Edits and Whole-Image AI Realism

[![Tests](https://img.shields.io/badge/pytest-14%20passed-brightgreen)](tests/)
[![Protocol](https://img.shields.io/badge/Stage%200-PROTOCOL.md%20Frozen-blue)](PROTOCOL.md)
[![Status](https://img.shields.io/badge/Pipeline-Stages%200--4%20Complete%20(Part%201)-informational)](DEVIATIONS.md)

A pre-registered dual-regime study comparing **where humans look** during AI-image authenticity judgment against **where 5 pretrained forensic detectors attend**—combining eye-tracking spatial alignment, compression-confound stress-testing, and causal patch occlusion under strict zero-leakage protocols on a single 4 GB GPU (`RTX 3050`, `3.684 GiB`).

---

## Key Findings (Part 1: Stages 0–4)

1. **Human–Detector Spatial Alignment Fails Pre-Registered Criterion A1 in Both Regimes:**  
   Every detector falls well below out-of-sample `LOCO Centre Bias` (`NSS = 1.641` on Cartella; `1.455` on de Winter), stays below simple pure-Python `Spectral Residual` saliency (`NSS = 0.760` / `0.673`), and captures at most `32.25%` of the leave-one-observer-out human ceiling (`NSS_H = 2.321` on Cartella; `1.992` on de Winter).
2. **Stage 2C Forensics Confound Discovery on `de Winter et al. (2025)`:**  
   Although `SAFE` (`AUROC = 0.9969`, `100.0%` 2AFC) and `NPR` (`0.9909`, `98.75%` 2AFC) appear near-perfect on the raw PNG release, a matched-perturbation stress test uncovered asymmetric Photoshop-vs-Midjourney container/compression artifacts (`jpeg_blockiness_8x8` alone cleanly separates Real vs. AI). Under matched in-memory JPEG re-encoding (`Q = 95/85/75`), `SAFE` and `NPR` collapse to chance (`0.454–0.536`), whereas **CLIP-based `UniversalFakeDetect` stays robust** (`AUROC = 0.847` clean → `0.790` at `Q = 85`, `87.50%` 2AFC).
3. **Dual-Regime Causal Dissociation in Matched-Area Patch Occlusion (Experiment B):**  
   Ranking detector regions strictly from **raw unsmoothed ($\sigma = 0$) attribution maps** (preventing Experiment A gaze-tuned smoothing from leaking into occlusion):
   - **Regime 1 (Localized diffusion edits, `Cartella`):** On 4/5 detectors (`npr`, `safe`, `imlvit`, `ufd`), occluding top-20% model-attributed pixels causes a significantly larger true-class logit drop than occluding human gaze (`Model > Gaze`), and exact ground-truth edit-mask occlusion on `ufd` yields `GT − Random = +1.2253 [+1.0505, +1.4099]`.
   - **Regime 2 (Whole-image Midjourney v6.1, `de Winter`):** The pattern reverses on compression-robust `ufd`—occluding **human gaze** destroys significantly more forensic discrimination than both random blobs (`Gaze − Random = +0.0975 [+0.0430, +0.1536]`, $\Delta\text{AUROC} = +0.0227$, 2AFC `93.75% → 90.00%`) and `ufd`'s own raw Grad-CAM (`Gaze − Model = +0.3303 [+0.2562, +0.4067]`).

---

## Visual Sanity Preview

| Localized Edits (`Cartella`, Regime 1) | Whole-Image 2AFC (`de Winter`, Regime 2) |
| :---: | :---: |
| ![Experiment B Cartella Occlusion](outputs/experiment_b/figures/exp_b_occlusion_sanity_cartella.png) | ![Experiment B de Winter Occlusion](outputs/experiment_b/figures/exp_b_occlusion_sanity_dewinter.png) |

---

## Dual-Regime Architecture & Data-Cleaning Fixes

Regime 1 and Regime 2 are always normalized, stratified, and cluster-bootstrapped ($B = 10{,}000$, `seed = 42`) independently:

| Property | Regime 1: [Cartella et al. (2024)](https://github.com/aimagelab/unveiling-the-truth) | Regime 2: [de Winter et al. (2025)](https://doi.org/10.4121/96b5eb59-b9a4-4094-8c47-04c14d57af1a) |
| :--- | :--- | :--- |
| **Paradigm** | Single-image 5 s authenticity rating (`1–5` Likert) | Speeded `≤ 5 s` paired **2AFC** (`C2F`, `F2C`, `C2C`, `F2F`) |
| **Stimuli** | `400` images (`100` base scenes × `4`: `original`, `pix2pix_magicbrush`, `semantic_agnostic`, `semantic_aware`); `200` GT binary masks | `160` PNGs (`80` pairs: `40` car + `40` building; Real vs. Midjourney v6.1; `156/160` at `1344×896`) |
| **Observers** | `5` observer slots/image (`2,000` trials, ~`90 Hz`) | `241` valid EyeLink 1000 Plus participants (~`115–129`/pair, `2000 Hz`) |
| **Canonical 5-Fold Split** | `StratifiedGroupKFold` by `scene_id` × `source_dataset` (`ADE`/`COCO`/`LHQ`) | `StratifiedGroupKFold` by `pair_id` × (`pair_cat × obj_cat`) |
| **Verified Data Fixes** | Fixed **I-VT Saccade-start leakage** in `374/2,000` trials (recomputing centroids from raw `x_coords/y_coords`), corrected `3` `1000×` coordinate-scale outliers, and applied primary `d ≥ 50 ms` fixation filter (`0` empty trials) | Implemented deterministic Python EyeLink velocity filter (`30°/s`, `min_fix = 100 ms`), pre-response trimming, blink filtering, and proportional display-box (`896×597`) mapping onto native PNG coordinates |

---

## 5-Model Pretrained Forensic Stack & Leakage Controls

Fixed `CenterCrop(224/256)` is **banned** across the pipeline so peripheral edits and context always contribute (`src/detectors/`):

| Model | Source & Checkpoint | Zero-Overlap Status | Preprocessing & Attribution Rule |
| :--- | :--- | :--- | :--- |
| **UniversalFakeDetect (`ufd`)** | CLIP `ViT-L/14` + linear probe (`ufd_fc_weights.pth`) | **0%** COCO / ADE / LHQ / diffusion | Overlapping `224×224` tiles (`stride ≤ 112`), mean-tile logit; **hook `resblocks[-2]`** (fixing `∂logit/∂resblocks[-1]_patches == 0` where CLIP slices only `[CLS]`) |
| **NPR (`npr`)** | `NPR-DeepfakeDetection` (`npr_model_epoch_last_3090.pth`) | **0%** COCO / ADE / LHQ / diffusion | Native resolution (`--no_resize --no_crop`, trimmed ≤ 1 px to even dims), ImageNet norm; `layer2` Grad-CAM |
| **SAFE (`safe`)** | `ouxiang-li/safe` (`safe_checkpoint-best.pth`) | **0%** COCO / ADE / LHQ / diffusion | Native resolution (`--transform_mode 'source'`, pure `[0, 1]` `ToTensor`), `bior1.3` DWT HH + `layer2` Grad-CAM |
| **TruFor (`trufor`)** | `grip-unina/TruFor` (`trufor.pth.tar`, SHA256 verified) | **Stratified on Cartella:** `ADE+LHQ` (`n=65` zero-overlap) vs. `COCO` (`n=35` overlap); **0%** on de Winter | Native `(H, W)` (`RGB / 256.0`), `batch=1`; global `det` logit + softmax anomaly map (`pred` and confidence-weighted sensitivity) |
| **IML-ViT (`imlvit`)** | `SunnyHaze/IML-ViT` (`iml-vit_checkpoint_casiav2_20231014.pth` strictly) | **0%** COCO / ADE / LHQ / diffusion (`CASIA v2` only) | Top-left pad to `1024×1024` (`H, W ≤ 1024`); dynamic 2-tile linear-blended window for `W > 1024`; top-1% spatial mean score |

---

## Summary Results (Part 1)

### 1. Frozen Detection Benchmarks (Stage 2B, `FP32` CUDA)

| Detector | Cartella Single AUROC (95% CI) | Cartella `OOF` Youden Acc | de Winter Single AUROC (95% CI) | de Winter Exact 2AFC Acc (Human `0.7340`) | `C2F` / `F2C` 2AFC (Human `0.912` / `0.557`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ufd`** | **`0.8054 [0.7688, 0.8448]`** | **`0.7150`** | `0.8469 [0.7981, 0.8962]` | `0.9375 [0.8750, 0.9875]` | `0.900` / `0.950` |
| `npr` | `0.4285 [0.3940, 0.4578]` | `0.5375` | `0.9909 [0.9722, 1.0000]`\* | `0.9875 [0.9625, 1.0000]`\* | `1.000` / `0.950`\* |
| `safe` | `0.5139 [0.4799, 0.5497]` | `0.4475` | `0.9969 [0.9919, 1.0000]`\* | `1.0000 [1.0000, 1.0000]`\* | `1.000` / `1.000`\* |
| `trufor` | `0.4751` (`ADE+LHQ 65`: `0.4862`) | `0.6425` | `0.4355 [0.3672, 0.5030]` | `0.4125 [0.3000, 0.5250]` | `0.450` / `0.350` |
| `imlvit` | `0.4669 [0.4166, 0.5166]` | `0.6125` | `0.4253 [0.3447, 0.5095]` | `0.4000 [0.3000, 0.5125]` | `0.400` / `0.150` |

*\*Clean-PNG `de Winter` `npr`/`safe` scores reflect Stage 2C asymmetric compression history (`JPEG Q=85`: `npr` drops `0.9909 → 0.4770`, `safe` drops `0.9969 → 0.5219`; `ufd` retains `0.8467 → 0.7895` AUROC / `87.50%` 2AFC).*

### 2. Spatial Alignment vs. Human Gaze (Experiment A)

| Candidate / Baseline | Cartella CV NSS (Raw $\sigma=0$) | Cartella Human Ratio | Cartella Masked $\Delta\text{MiM}$ (`200`) | de Winter CV NSS (Raw $\sigma=0$) | de Winter Human Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Human Ceiling (`H`)** | `2.3210 [2.1894, 2.4592]` | `1.0000` | `+0.0789 [+0.0541, +0.1039]` | `1.9917 [1.8935, 2.0945]` | `1.0000` |
| **LOCO Centre Bias (`CB`)** | `1.6413 [1.5865, 1.6952]` | — | — | `1.4547 [1.3816, 1.5247]` | — |
| **Spectral Residual (`SR`)** | `0.7604` (`0.4985`) | `0.3276` | — | `0.6732` (`0.2908`) | `0.3380` |
| `ufd` | `0.2625` (`0.1785`) | `0.1131` | `+0.0110` (`+0.0114`) | `0.6424` (`0.2413`) | `0.3225` |
| `npr` | `0.3345` (`0.1255`) | `0.1441` | `+0.0828` (`+0.0930`) | `-0.0090` (`-0.0320`) | `-0.0045` |
| `safe` | `0.4416` (`0.1576`) | `0.1903` | `+0.0198` (`+0.0225`) | `0.5103` (`0.1235`) | `0.2562` |
| `trufor` (`all` / `ADE+LHQ 65`) | `0.5922` / `0.4680` (`0.5710`) | `0.2552` | `+0.0212` (`+0.0203`) | `0.3287` (`0.2200`) | `0.1650` |
| `imlvit` | `0.4894` (`0.4220`) | `0.2109` | `+0.0119` (`+0.0128`) | `0.2350` (`0.0928`) | `0.1180` |
| **Criterion Verdict** | **Criterion A1: PASS NULL** | | **Criterion A2: SELECTIVITY DETECTED** | **Criterion A1: PASS NULL** | |

### 3. Causal Patch Occlusion at `q = 20%` (Experiment B, Feathered Gaussian Blur)

| Detector | Cartella `Gaze − Random` $\Delta y_{\text{dir}}$ | Cartella `Model − Random` $\Delta y_{\text{dir}}$ | Cartella `GT − Random` $\Delta y_{\text{dir}}$ (`200`) | de Winter `Gaze − Random` $\Delta y_{\text{dir}}$ | de Winter `Model − Random` $\Delta y_{\text{dir}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ufd`** | `-0.3133 [-0.3825, -0.2470]` | **`+0.2356 [+0.1445, +0.3238]`** | **`+1.2253 [+1.0505, +1.4099]`** | **`+0.0975 [+0.0430, +0.1536]`** | `-0.2328 [-0.2949, -0.1719]` |
| `npr` | `-3.1959 [-4.0348, -2.3507]` | **`+4.8433 [+3.8458, +5.8447]`** | **`+4.3378 [+2.0436, +6.6460]`** | `-1.3235 [-2.5752, -0.1017]`\* | `-0.4102 [-2.0641, +1.2486]`\* |
| `safe` | **`+0.1418 [+0.1126, +0.1711]`** | **`+0.2650 [+0.2133, +0.3170]`** | `-0.1637 [-0.2285, -0.0992]` | `+0.0214 [-0.0041, +0.0476]`\* | `-0.2320 [-0.3140, -0.1438]`\* |
| `imlvit` | `+0.0751 [-0.0256, +0.1723]` | **`+0.3883 [+0.3031, +0.4721]`** | `-0.0146 [-0.1821, +0.1500]` | **`+0.1294 [+0.0216, +0.2471]`** | `-0.0606 [-0.2275, +0.1156]` |
| `trufor` (`n=100` / `65`) | `-0.1736` / `-0.1026` | `-0.4663` / `-0.3601` | `+0.1860` / `+0.2146` | `-0.0713 [-0.1358, -0.0076]` | `+0.0017 [-0.1124, +0.1197]` |

*(Feathering verification: unfeathered `sharp_mean` patches inflate `NPR`/`SAFE` `Model − Random` by `+16.44` on Cartella `npr` and `+1.28` on de Winter `safe`, confirming why `σ_edge = 1.0% D_i` feathering in `PROTOCOL.md §B.3` is essential.)*

---

## Repository Structure

```text
├── AUDIT.md                               # Initial study feasibility & literature audit
├── SCHEMA_CHECK.md                        # Stage 0.5 raw schema & detector license verification
├── PROTOCOL.md                            # Frozen pre-registered dual-regime experimental protocol
├── DEVIATIONS.md                          # Timestamped protocol refinements & engineering notes
├── src/
│   ├── detectors/                         # Unified PyTorch wrappers for all 5 detectors (no CenterCrop)
│   │   ├── ufd_wrapper.py                 # CLIP ViT-L/14 tiling + resblocks[-2] Grad-CAM
│   │   ├── npr_safe_wrappers.py           # Native-res stride-8 layer2 Grad-CAM for NPR & SAFE
│   │   ├── trufor_wrapper.py              # Native-res Noiseprint++ / CMX wrapper
│   │   └── imlvit_wrapper.py              # CASIAv2 top-left pad + dynamic 2-tile linear blend
│   ├── stage1_prepare_{cartella,dewinter}.py  # Data cleaning, EyeLink/I-VT parsing, 5-fold manifests
│   ├── stage1_overlays.py                 # Stage 1 visual sanity overlays
│   ├── exp_a_metrics.py                   # NSS, single-obs CC, tie-aware uniform AUC, LOCO CB, SR
│   ├── exp_b_occlusion.py                 # Deterministic smooth random blobs & feathered blur/mean fill
│   ├── stage2a_profile_and_sanity.py      # VRAM profiling, FP16/FP32 parity & logit-sign verification
│   ├── stage2b_cache_predictions.py       # Resumable 560-image FP32 prediction & attribution cache
│   ├── stage2b_frozen_benchmarks.py       # §P1.0 frozen detection & 2AFC benchmark suite
│   ├── stage2c_dewinter_stress_test.py    # Compression/shortcut confound stress-test suite
│   ├── stage3_experiment_a.py             # Experiment A full evaluation & disagreement galleries
│   └── stage4_experiment_b.py             # Experiment B resumable occlusion & bootstrap evaluation
├── tests/                                 # Automated pytest suite (data, metrics, detectors, occlusion)
└── outputs/                               # Committed JSON reports & figures (heavy parquets/npz gitignored)
```

---

## Reproducibility & Tests

```bash
# Run full unit & parity regression suite (14 tests across data cleaning, metrics, detectors, and occlusion)
MPLCONFIGDIR=/tmp/mpl_cache .venv/bin/pytest -v tests/
```

Stage runners expect raw datasets under `data/` and weights under `checkpoints/` (gitignored per dataset licensing):
```bash
# Stage 1 data preparation
.venv/bin/python -m src.stage1_prepare_cartella
.venv/bin/python -m src.stage1_prepare_dewinter

# Stage 2B caching & benchmarks -> Stage 2C stress test
.venv/bin/python -m src.stage2b_cache_predictions
.venv/bin/python -m src.stage2b_frozen_benchmarks
.venv/bin/python -m src.stage2c_dewinter_stress_test

# Stage 3 Experiment A -> Stage 4 Experiment B
.venv/bin/python -m src.stage3_experiment_a
.venv/bin/python -m src.stage4_experiment_b --phase summary
```
