# Frozen Experimental Protocol — `gaze-forensics` (Stage 0 / Pre-Registration Specification)

**Project:** `gaze-forensics` (Major Research Track)  
**Workspace:** `/home/purab/Purab/Projects/Research7`  
**Version:** Stage 0 Protocol Freeze (2026-12-07) — governs all Stage 1+ implementation, model evaluation, causal masking, learning-to-defer (L2D) training, and Study-2 stimulus triage.  
**Hardware Baseline:** NVIDIA GeForce RTX 3050 4GB Laptop GPU (`3.684 GiB` usable VRAM, `torch 2.15.0+cu132`).  
**Pre-Registered Constraints:** No detector tuning, threshold fitting, smoothing-bandwidth selection, or meta-router calibration may ever touch a held-out evaluation image, scene cluster, or pair cluster. All deviations after approval must be logged in [DEVIATIONS.md](file:///home/purab/Purab/Projects/Research7/DEVIATIONS.md).

---

## 1. Research Questions & Dual-Regime Architecture

### 1.1 Core Research Questions

1. **RQ1 (Spatial Alignment & Signal Overlap):** On authentic scenes versus AI-generated/edited images, do pretrained semantic (`UniversalFakeDetect`), spatial pixel-residual (`NPR`), frequency/wavelet (`SAFE`), noise-residual/CMX (`TruFor`), and clean manipulation-localization (`IML-ViT`) forensic detectors attend to the same image regions that human observers inspect during authenticity judgment—and do they exceed out-of-sample Centre Bias and low-level Spectral Residual saliency?
2. **RQ2 (Diagnostic Stratification & Look-But-Fail-to-See):** How does human–detector spatial alignment vary across real vs. fake images, edit regimes (localized vs. global; semantic-agnostic vs. semantic-aware vs. instruction-guided), human perceptual heuristics (*standard* vs. *futuristic* objects), and the **2×2 decision quadrants** (Human Correct/Wrong × Detector Correct/Wrong)?
3. **RQ3 (Causal Forensic Signal Test via Matched-Area Patch Occlusion):** Using Gaussian-feathered causal occlusion at matched spatial budgets ($10\%$ and $20\%$ of image area), do top human-fixated regions carry stronger or weaker causal forensic evidence ($\Delta \text{logit}$, $\Delta p$, $\Delta \text{AUROC}$) than top detector-attributed regions relative to matched-area Centre-Bias and smooth Random-Patch controls?
4. **RQ4 (Part 2 Trained Detection Fusion & Learning-to-Defer):** On identical strictly grouped cross-validation folds, using **zero human gaze at test time**, can trained meta-models combining Part 1 detector logits, cross-detector disagreement, and spatial attribution geometry (a) outperform the best individual frozen detector from Part 1 on detection AUROC (and 2AFC accuracy on Regime 2), and (b) outperform AI-alone, Human-alone, and single-detector confidence thresholding on human–AI deferral (`AURC`)—plus how much additional upper-bound gain resides in oracle human gaze features?

### 1.2 Complementary Dual-Regime Design

Regime 1 and Regime 2 probe fundamentally distinct perceptual and generative regimes and are **always analyzed, normalized, and bootstrapped separately** (never pooled into a single undifferentiated average):

#### Regime 1 — Localized Diffusion Edits + Ground-Truth Pixel Masks (`Cartella et al., 2024`)
- **Dataset:** *Unveiling the Truth* (`aimagelab/unveiling-the-truth`, `arXiv:2403.08933`, local archive [dataset.zip](file:///home/purab/Purab/Projects/Research7/data/cartella/dataset.zip)).
- **Stimuli (`400` images across `100` base scenes × `4` conditions):**
  - `original` (`100` real images: `35` `COCO_*`, `35` `ADE_*`, `30` `LHQ_*`)
  - `semantic_agnostic` (`100` SD v2.0 inpainted images; binary masks in `masks/semantic_agnostic/`, area fraction `0.498–0.520`)
  - `semantic_aware` (`100` SD v2.0 object-guided inpainted images; binary masks in `masks/semantic_aware/`, area fraction `0.018–0.946`)
  - `pix2pix_magicbrush` (`100` MagicBrush InstructPix2Pix images; **`0` binary masks** — excluded from GT-mask pixel localization metrics `Mass-in-Mask` and `IoU@GT-area`, retained in all image-level gaze-alignment, occlusion, and L2D analyses).
  - Resolutions span `14` unique `(W, H)` dimensions (`480..1024` px), identical across each 4-image scene tuple.
- **Human Data:** `5` anonymized per-stimulus observer slots (`user_1..user_5`, `2,000` trials total, 5s free authenticity viewing at ~90 Hz `dt ≈ 11.08 ms`, per-trial 5-point Likert rating `1..5`).
- **Pre-Registered Data-Cleaning Rules for `gaze_data.pickle` (Observed in Stage 0.5 & Section 1 Pre-Check):**
  1. **Critical I-VT Saccade-Leakage Fix (`374 / 2,000` trials):** Direct inspection of all `2,000` trials revealed that on all **`374` trials where `ivt_classification['classes'][0] == 'Saccade'`**, the published `x_fix` / `y_fix` arrays mistakenly store the **Saccade** segment means instead of the **Fixation** segment means (`1,620` Fixation-start trials match `'Fixation'` centroids to `< 1e-4` px; `374` Saccade-start trials match `'Saccade'` centroids).  
     *Locked Primary Fixation Extraction Rule:* Never trust raw `x_fix`/`y_fix` blindly when `classes[0] == 'Saccade'`. Instead, for every trial:
     - On the `6` anomalous raw-array trials where `max(x_coords) > 2000` while `max(x_fix) <= W_img` (all `6` start with `Fixation` and match image pixels cleanly in `x_fix`), take `(x_fix, y_fix)` as segment centroids paired by ordinal index to ordered `'Fixation'` segments in `ivt_classification`.
     - On all other `1,994` trials (`1,614` clean Fixation-start + `374` Saccade-start + `3` uniform `1000×` scaled trials), compute each `'Fixation'` segment centroid directly from raw `(x_coords, y_coords)` over consecutive run IDs in `ivt_classification['segments']` where `ivt_classification['classes'] == 'Fixation'`.
  2. **1000× Coordinate-Scale Outliers (`3 / 2,000` trials):** `ADE_00017019/semantic_agnostic/user_5` (`680×512`), `LHQ_0084399/original/user_5` (`1024×1024`), and `LHQ_0084399/pix2pix_magicbrush/user_1` (`1024×1024`) store both `x_coords`/`y_coords` and `x_fix`/`y_fix` scaled by `1000×`.  
     *Locked Rule:* **Primary:** divide coordinates by `1000.0` whenever `max(x) > W_img` or `max(y) > H_img` after Stage 1 visual overlay verification confirms alignment with semantic scene content, then assert `0 <= x <= W_img` and `0 <= y <= H_img` across 100% of fixations (`[0, W_img) × [0, H_img)` via boundary clipping by `1e-6` if needed). **Mandatory Sensitivity Check:** re-run primary alignment excluding those `3` outlier trials (and separately excluding all `9` scale-anomaly trials).
  3. **Minimum Fixation Duration Filter (`median = 42.04 ms`):** Of `78,099` raw `'Fixation'` segments across `2,000` trials, `20,514` (`26.27%`) are single-sample runs (`duration = 0.00 ms`), whereas `>= 50 ms` keeps `44.84%` of segments (`median = 18` fixations/trial, `0` empty trials), `>= 80 ms` keeps `33.40%` (`median = 13`/trial, `0` empty trials), and `>= 100 ms` drops `71.86%` leaving `1` zero-fixation trial.  
     *Locked Primary Rule:* Compute per-fixation duration `d = timestamp[end] - timestamp[start]` per consecutive `'Fixation'` run and enforce **`d >= 50.0 ms`** as **PRIMARY** (filtering single-sample `0 ms` velocity dips and `<50 ms` micro-glitches while preserving `100%` of `2,000` trials). **Mandatory Sensitivity Checks:** compare primary NSS against `d >= 0 ms` (all `'Fixation'` segments) and `d >= 80 ms`.

#### Regime 2 — Whole-Image Modern Diffusion + High Observer Density + CC BY 4.0 Study-2 Bridge (`de Winter et al., 2025`)
- **Dataset:** TU Delft Midjourney Eye-Tracking Study (`doi:10.4121/96b5eb59-b9a4-4094-8c47-04c14d57af1a`, **`CC BY 4.0`**).
- **Stimuli (`160` PNG images across `80` matched Real vs. Midjourney v6.1 pairs):**
  - `Set 1` (`40` pairs = `80` images, `129` participants assigned) + `Set 2` (`40` pairs = `80` images, `126` participants assigned); `40` car pairs + `40` building pairs spanning `4` semantic-heuristic pairings (`C2F`, `F2C`, `C2C`, `F2F`).
  - All `160` stimulus PNGs standardized at **`1344 × 896` RGB** (`3:2` aspect ratio).
- **Human Data & Screen-to-Image Mapping (`Code_and_Data/heatmap_overlay.m:23-98,255-263`, `read_and_process.m:141-174`):**
  - `241` valid EyeLink 1000 Plus participants (`14` IDs excluded a priori per `readme.txt`), ~`115–129` observers/pair at effective `2000 Hz` (`1` sample = `0.5 ms`, `1920 × 1080` screen).
  - Exact screen stimulus boxes (`896 × 597` display size): Left `[32, 242, width=896, height=597]` (`x ∈ [32, 928]`, `y ∈ [242, 839]`); Right `[992, 242, width=896, height=597]` (`x ∈ [992, 1888]`, `y ∈ [242, 839]`).
  - **Locked Remapping & Pre-Response Window Rule:** Restrict each trial `p, trial` to valid stimulus-viewing samples up to trial response: `samples = 1 .. min(10000, round(2 * RT_eff))` where `RT_eff = 5000` if `RT_image == 0` (`read_and_process.m:177`), exclude trials where `mean(is_NaN2(p, trial, 1:12000)) > 0.5` (`read_and_process.m:145`), run deterministic Python translation of `FixationFilterEyelink1000v112.m` (30 deg/s velocity threshold, `min_fix = 100 ms`, valid non-NaN gaze samples) per `(p, trial)`, assign each fixation centroid `(x_screen, y_screen)` to Real vs. AI image using `Left_real(p, trial)` and exact box bounds (`0 <= x_disp <= 896`, `0 <= y_disp <= 597`, excluding blink/gap-contaminated fixations where `mean(is_NaN2) > 0.5`), and scale `× 1.5` (`1344 / 896`) onto native `1344 × 896` PNG coordinates.
- **Paradigm Distinction:** Because Regime 2 uses a speeded **paired 2AFC** task (`≤ 5 s`), observers make comparative saccades between left and right images—introducing inter-stimulus saccadic entry bias near the inner edge closest to screen center (`[480, 540]` / `[1440, 540]`)—whereas Regime 1 uses single-image sequential presentation. Thus Regime 2 evaluates complementary generality across whole-image modern generative realism and high observer SNR (`~120` vs `5` observers/image) without conflating the two paradigms.

---

## 2. 5-Model Pretrained Forensic Stack, Leakage Controls & Preprocessing Parity

**Absolute Preprocessing Parity Rule:** Any fixed central crop that discards peripheral edited or scene content (`CenterCrop(224)` or `CenterCrop(256)`) is **explicitly BANNED as a primary protocol** on both regimes. Every pixel of every image must contribute to both detection scores and spatial attribution maps.

| # | Model | Repo & License | Exact Checkpoint Source | Training Set & Overlap Status | Locked Primary Inference & Attribution Rule (`file:line` verified) | RTX 3050 (`3.684 GiB`) Execution & Fallback |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **UniversalFakeDetect**<br>(Ojha et al., CVPR 2023) | `WisconsinAIVision/UniversalFakeDetect` (`MIT`) | `pretrained_weights/fc_weights.pth` (`4,083` B) + CLIP `ViT-L/14` (`models/clip_models.py:15-16`) | 20-class ProGAN/LSUN (**0%** diffusion/Midjourney/COCO/ADE20K/LHQ overlap) | **Override `validate.py:199` (`CenterCrop(224)` banned).** Partition each `H×W` image into an overlapping grid of `224×224` tiles (`stride <= 112` px; uniform integer grid touching bottom & right borders so 100% of pixels are covered without cropping), normalize each tile with `MEAN['clip']`/`STD['clip']` (`validate.py:33,38`). **Score:** mean tile fake logit `z = mean_t fc(encode_image(x_t))` (diagnostic sensitivity: max-tile logit + bicubic full-image resize to `224×224`). **Attribution (CRITICAL CLIP Hook Fix):** Because `VisionTransformer.forward` slices only `[CLS]` right after `self.transformer(x)` (`x = self.ln_post(x[:, 0, :])`, `models/clip/model.py:240-243`), spatial patch outputs of `resblocks[-1]` are discarded (`∂logit/∂resblocks[-1]_patches == 0`). Instead, hook the **output of `resblocks[-2]`** (equivalently the spatial token inputs `[1:, :, :]` to **`resblocks[-1].ln_1`**, `models/clip/model.py:189-190,204-205`, where `[CLS]` attends to all `16×16` patches in the final block), compute ViT Grad-CAM `ReLU(sum_d alpha_d A_d)` w.r.t. tile logit `z_t` (`models/clip_models.py:23`), upsample bilinearly to `224×224`, and count-average across tiles onto `(H, W)`. **Stage 1 Sanity Assertion:** assert spatial patch gradient norm `||∂z_t / ∂A_{resblocks[-2]}||_2 > 0`. | `FP16` autocast inference + gradient hook per tile (`batch=1`..`4` tiles) fits easily under `~1.0 GiB` (verified parity vs `FP32` on 10 images `< 1e-3`). |
| **2** | **NPR-DeepfakeDetection**<br>(Tan et al., CVPR 2024) | `chuangchuangtan/NPR-DeepfakeDetection` (no repo `LICENSE`; academic offline eval only) | `model_epoch_last_3090.pth` (`5,842,385` B, repo `checkpoints/`) | 4-class ProGAN (`car, cat, chair, horse`; **0%** diffusion/Midjourney/COCO/ADE/LHQ overlap; note `car` overlap tested cleanly against `building` subset in Regime 2) | **Pass `--no_resize --no_crop`** (`options/test_options.py:9-10`, `data/datasets.py:26-49`): native `(H, W)` trimmed by at most 1 px (`H - H%2, W - W%2` matching `networks/resnet.py:164-165` so `scale_factor=0.5` nearest residual `x - interpolate(x, 0.5)` never mismatches shape), `ToTensor()`, ImageNet `Normalize`. **Score:** scalar logit `fc1(x)` (`networks/resnet.py:178`). **Attribution:** **Grad-CAM on `layer2`** (`networks/resnet.py:174`, stride `8`), bilinearly upsampled to `(H, W)`. | `< 2M` params (`5.84 MB` ckpt); runs natively in `FP32` `batch=1` well under `0.5 GiB`. |
| **3** | **SAFE**<br>(Li et al., KDD 2025) | `ouxiang-li/safe` (`Apache-2.0`) | `checkpoint/checkpoint-best.pth` (`5,840,638` B, repo) | 4-class ProGAN (**0%** diffusion/Midjourney/COCO/ADE/LHQ overlap) | **Override `scripts/eval.sh:29` (`--transform_mode 'crop'` banned); use `--transform_mode 'source'`** (`data/datasets.py:134-140,154`: native resolution, pure `ToTensor()` `[0, 1]`, no ImageNet normalization; trim at most 1 px to even dims if `bior1.3` DWT odd-border mismatch occurs). **Score:** fake logit (`fc1` index-1 minus index-0 if `num_classes=2`, else scalar logit; verify `num_classes` when loading ckpt in Stage 1). **Attribution:** **Grad-CAM on `layer2`** (`models/resnet.py:199,207`, stride-8 DWT `bior1.3` HH residual branch), bilinearly upsampled to `(H, W)`. | `< 2M` params (`5.84 MB` ckpt); runs natively in `FP32` `batch=1` well under `0.5 GiB`. |
| **4** | **TruFor**<br>(Guillaro et al., CVPR 2023) | `grip-unina/TruFor` (GRIP-UNINA nonprofit `LICENSE_OPEN.txt`) | **HF Mirror** `DaniilOr/detect/resolve/main/weights/trufor.pth.tar` (`281,496,429` B, verify **SHA256 `ac1d90e329a72e0d66e8665e123a19e94bfae3209c3ef8a4f9ca3b91578c7844`**); official GDrive mirror `1iDogtuwsyMb1sVf6dBNXZQViz0f36-a_` | `CASIA v2`, `FantasticReality`, `IMD2020`, `tampCOCO`, `compRAISE`.<br>**CRITICAL LEAKAGE RULE:** `35/35` Cartella `COCO_*` images belong to `COCO train2017` (`tampCOCO` source). **Primary Cartella TruFor reporting is strictly stratified:**<br>• **Zero-Overlap Primary:** `ADE20K + LHQ` (`65` scenes / `260` images)<br>• **Overlap Diagnostic:** `COCO` (`35` scenes / `140` images)<br>Regime 2 (`160` PNGs): **0%** overlap. | Native `TestDataset` (`dataset/dataset_test.py:39`, `RGB / 256.0`, `batch_size=1`, **full native `(H, W)` resolution**, zero resize/crop; `test.py:119-139`). **Score:** global detection logit `det` (`sigmoid(det)` prob, `test.py:131`). **Attribution (Primary):** anomaly localization probability map `pred = softmax(out, dim=1)[0, 1]` (`test.py:134`) `[H, W]`. *(Sensitivity check: confidence-weighted anomaly `pred * sigmoid(conf)`.)* | Benchmark native `1024×1024` & `1344×896` in Stage 1. **Fallback hierarchy if >3.684 GiB OOM:** (1) `FP16` AMP on RTX 3050 (verify `< 0.005` max map diff vs `FP32` on `640×480`); (2) local CPU (`-g -1`) or Colab T4 (`16 GB`) with identical weights. |
| **5** | **IML-ViT**<br>(Ma et al., AAAI/arXiv 2023) | `SunnyHaze/IML-ViT` (`MIT`) | **Strictly `iml-vit_checkpoint_casiav2_20231014.pth`** (GDrive `1Ztyiy2cKJVmyusYMUlwuyPecBefTJCPT`). **BANNED:** `iml-vit_checkpoint_trufor_20231104.pth` (tampCOCO overlap). | Trained **strictly on `CASIA v2`** (**0%** COCO, ADE20K, LHQ, Midjourney, or diffusion overlap) | **Regime 1 (`H, W <= 1024`):** Exact native `get_albu_transforms(type_='pad', outputsize=1024)` (`utils/iml_transforms.py:231-243`: `top_left` zero-padding to `1024×1024`, ImageNet `Normalize`), then slice `mask_pred` back to `[:H, :W]` (**zero resizing**).<br>**Regime 2 (`1344×896`, `W > 1024`):** Default `Crop(0,0,1024,1024)` drops `x >= 1024` and is **banned**. Use **2-tile horizontal sliding window** (`x ∈ [0, 1024)` and `x ∈ [320, 1344)`, each top-left zero-padded vertically `896->1024`), blended via linear ramp over the `704`-px overlap `[320, 1024)`, cropped back to `(896, 1344)`.<br>**Attribution:** `sigmoid(mask_pred)` (`iml_vit_model.py:148`). **Image Score:** **Top-1% spatial mean** of `sigmoid(mask_pred)` (robust to isolated pixel noise; sensitivity: global `max` and global `mean`). | `Demo.ipynb` Cell 9 notes `>= 6 GB` GPU in `FP32`. **Fallback hierarchy:** (1) `torch.inference_mode()` + `FP16 AMP` on RTX 3050 (verify `< 0.01` map diff vs CPU `FP32` on 10 images); (2) **Colab T4 (`16 GB`) or local CPU `FP32` `batch=1`**. |

*(Note: Verify in Stage 1 whether `TruFor` runtime imports any compiled `mmcv` extensions or runs directly via PyTorch `timm` inside `.venv`; log in [DEVIATIONS.md](file:///home/purab/Purab/Projects/Research7/DEVIATIONS.md) only if an undocumented fallback is needed.)*

---

## 3. Pre-Specified Two-Part Experimental Pipeline

The study is structured cleanly into **Part 1 (Non-Trained Zero-Shot Benchmark)** establishing frozen detector accuracy, spatial alignment, and causal occlusion baselines, followed by **Part 2 (Trained ML Stage Targeting Part 1 Benchmarks)** testing whether trained detection-fusion and learning-to-defer models beat Part 1's frozen benchmarks on identical grouped folds.

---

### PART 1 — Non-Trained Zero-Shot Benchmark (Frozen Detectors + Experiments A & B)

#### P1.0 Frozen Pretrained Detector Benchmarks (Part 2 Targets)
- **Single-Image Detection (Regimes 1 & 2):** Held-out **AUROC**, **AP**, calibrated out-of-fold accuracy, and default `p > 0.5` accuracy for each of the 5 frozen detectors individually (`UniversalFakeDetect`, `NPR`, `SAFE`, `TruFor`, `IML-ViT`), establishing the **best individual frozen detector AUROC** benchmark that Part 2 Task C1 must beat.
- **Exact Pair-Level 2AFC Detection (Regime 2 Only, `n = 80` pairs):** Matching de Winter's true paired 2AFC task, evaluate each frozen detector on pair $(x_{\text{left}}, x_{\text{right}})$ via **argmax rule**: AI selects the side with higher fake logit $\hat{y}_{\text{2AFC}, m} = \arg\max(z_m(x_{\text{left}}), z_m(x_{\text{right}}))$ (**zero threshold calibration required**). Report frozen 2AFC accuracy alongside Human pair accuracy (`mean(Accuracy_image)`) across `C2F`, `F2C`, `C2C`, and `F2F`.
- **Zero-Meta-Training Deferral Benchmark:** **Single-Detector Confidence-Threshold Deferral** (`1 - |p_{m^*} - 0.5|` on single images; `|z_{m^*}(x_{\text{left}}) - z_{m^*}(x_{\text{right}})|` on Regime 2 2AFC pairs), plus **AI-alone ($d=0\%$)** and **Human-alone ($d=100\%$)** risk–coverage (`AURC` and accuracy at `d ∈ {10%, 20%, 30%}`).

### Experiment A — Spatial Alignment & Diagnostic Stratification

#### A.1 Identical Held-Out Observer Scoring Rule
For every image $i$ of size $(H_i, W_i)$ with $M_i$ valid observers ($M_i = 5$ on Cartella; $M_i \approx 115\text{--}129$ on de Winter):
- Let $F_{i,j} = \{(x_f, y_f)\}_{f=1}^{N_{i,j}} \subset \{0,\dots,W_i-1\} \times \{0,\dots,H_i-1\}$ be observer $j$'s rounded integer fixation coordinates (`duration >= 50 ms` on Cartella; EyeLink velocity-filtered pre-response fixations on de Winter).
- Let $S_i^{(m)} \in \mathbb{R}^{H_i \times W_i}$ be the evaluated map for image $i$ from candidate model/baseline $m$ after applying out-of-sample Gaussian smoothing $G_{\sigma_{m,f}}$ (Section A.2).
- Every detector $m$, mandatory baseline, and the leave-one-observer-out human ceiling is scored against the **identical** held-out fixations $F_{i,j}$ for $j = 1,\dots,M_i$, then averaged across observers $j$ to yield one scalar score per image $i$:

1. **NSS (Primary Metric):** Let $\hat{S}_i^{(m)} = (S_i^{(m)} - \mu(S_i^{(m)})) / \max(\sigma(S_i^{(m)}), 10^{-8})$.
   $$\text{NSS}_{i,j}^{(m)} = \frac{1}{|F_{i,j}|} \sum_{(x,y) \in F_{i,j}} \hat{S}_i^{(m)}(y, x), \qquad \text{NSS}_i^{(m)} = \frac{1}{M_i} \sum_{j=1}^{M_i} \text{NSS}_{i,j}^{(m)}$$
   *(If a detector outputs a strictly constant zero map—e.g., an all-zero localization map on a real image—define $\text{NSS}_{i,j} = 0.0$, $\text{CC}_{i,j} = 0.0$, $\text{AUC}_{i,j} = 0.5$.)*
2. **CC (Secondary Metric — Exact Empirical Map Correlation):** Build the held-out observer empirical fixation density map $T_{i,j} = G_{\sigma_H}(\text{hist}(F_{i,j}))$ (or pooled held-out density $T_{i,-j}$ matched against $S_i^{(m)}$—specifically, **evaluate Pearson correlation between $S_i^{(m)}$ and the single held-out observer's blurred map $T_{i,j} = G_{\sigma_{H,f}}(\delta_{F_{i,j}})$ averaged over $j=1\dots M_i$**, using the exact same $\sigma_{H,f}$ as the human ceiling so model and human ceiling face **identical sparse single-observer targets**; report pooled-$M_i$ CC only as a contextual footnote).
3. **Uniform-Negative AUC (Secondary Metric):** Exact Borji/MIT uniform-negative ROC AUC treating unique fixated pixels of observer $j$ as positives and **all image pixels** as the uniform negative reference distribution via fast empirical CDF (`rankdata` / histogrammed all-pixel CDF at exact fixated coordinates, zero Monte-Carlo sampling noise, identical to `pysaliency`'s exact uniform AUC).
4. **Ground-Truth Mask Alignment (`200` Masked Cartella Images: `semantic_agnostic` + `semantic_aware`):**
   Let $M_{\text{GT}, i} \in \{0, 1\}^{H_i \times W_i}$ be `mask > 0` (`|M_GT,i| = A_i`):
   - **Mass-in-Mask ($\text{MiM}_i^{(m)}$):** Normalize non-negative raw unsmoothed (and CV-smoothed) attribution map $\tilde{S}_i^{(m)} = S_i^{(m)} / (\sum S_i^{(m)} + \epsilon)$ and compute $\text{MiM}_i^{(m)} = \sum_{p \in M_{\text{GT}, i}} \tilde{S}_i^{(m)}(p)$, reported alongside excess over edit area fraction $\Delta \text{MiM}_i = \text{MiM}_i - A_i / (H_i W_i)$.
   - **Area-Matched IoU ($\text{IoU@GT-area}_i^{(m)}$):** Threshold $S_i^{(m)}$ at its top-$A_i$ pixels (deterministic tie-break) to form binary prediction $\hat{M}_i^{(m)}$ matching exact GT area $|\hat{M}_i| = A_i$, and compute $\text{IoU}(\hat{M}_i^{(m)}, M_{\text{GT},i})$ (threshold-free, immune to arbitrary binary calibration offsets).

#### A.2 Leave-One-Observer-Out Human Ceiling, Mandatory Baselines & Strictly Out-of-Sample Smoothing
- **Leave-One-Observer-Out Human Ceiling ($H_i$):** For held-out observer $j$, construct density $H_{i,-j} = G_{\sigma_{H,f}}\left(\sum_{r \ne j} \delta_{F_{i,r}}\right)$ using exact linear decomposition ($G(\sum_{\text{all}}) - G(\delta_{F_{i,j}})$ on `~120`-observer de Winter images), normalized identically and scored against $F_{i,j}$.
- **Mandatory Baseline 1 — Out-of-Sample Centre Bias (`CB`):** Fitted strictly via **leave-one-scene-out** on Cartella (training pool = all `4 × 99` images from the other `99` base scenes) and **leave-one-pair-out** on de Winter (training pool = all `2 × 79` images from the other `79` pairs). Fixations from the training pool are normalized to fractional image coordinates $(u, v) = (x / W, y / H) \in [0, 1]^2$, binned onto a fixed `128 × 128` normalized grid, smoothed by isotropic Gaussian $\sigma_{\text{CB}} \in \{0.02, 0.04, 0.06, 0.08, 0.10, 0.12\}$ selected by nested out-of-sample LOO NSS *inside the training fold*, and bilinearly resampled to $(H_i, W_i)$. *(For `TruFor`'s zero-overlap `n=65` `ADE20K+LHQ` diagnostic, refit CB within that `65`-scene subset via leave-one-scene-out.)*
- **Mandatory Baseline 2 — Deterministic Pure-Python Spectral Residual (`SR`):** Hou & Zhang (2007) saliency computed purely in NumPy/SciPy (convert RGB to grayscale luminance, downsample shorter side proportionally or work on canonical `256`-px spectral grid matching Hou & Zhang `64×64` spectrum, apply `3×3` uniform filter to $\log|FFT2|$, invert `exp(log_amp - avg_log_amp + i * phase)^2`, resize bilinearly to `(H_i, W_i)`, then smooth by $\sigma_{\text{SR}, f}$). Zero external OpenCV dependency; 100% deterministic.
- **Strictly Out-of-Sample Bandwidth ($\sigma$) Selection & Mandatory Raw Baseline:** Never tuned on scored images/scenes/pairs. Partition each regime using the **same canonical 5-fold `GroupKFold`** (`seed=42`, grouped by `100` scenes on Cartella, `80` pairs on de Winter). Inside each training fold (`4/5` of clusters), select the optimal smoothing width $\sigma_{m,f}$ from the pre-registered grid:
  $$\sigma \in \{0.0\%, 0.5\%, 1.0\%, 1.5\%, 2.0\%, 3.0\%, 4.0\%, 6.0\%, 8.0\%\} \times D_i, \qquad D_i = \sqrt{W_i^2 + H_i^2}$$
  maximizing mean training-fold LOO NSS (excluding $\sigma=0\%$ for point-delta human ceiling $H$), then apply that single $\sigma_{m,f}$ to evaluate the held-out fold! *(Percentage-of-diagonal parameterization guarantees scale invariance across Cartella's `14` resolutions and de Winter's `1344×896`.)*  
  **Mandatory Raw Unsmoothed Check (`σ = 0`):** While CV-smoothed ($\sigma_{m,f}$) maps remain **PRIMARY** for cross-architecture parity (harmonizing stride-8 Conv Grad-CAM, `14×14` ViT patches, and full-res segmentation outputs), **raw unsmoothed ($\sigma = 0$) `NSS`, `CC`, and uniform-negative `AUC` MUST be reported alongside CV-smoothed scores for all 5 detectors** (plus raw `Mass-in-Mask` and `IoU@GT-area` on Cartella) so post-hoc Gaussian smoothing cannot mask weak raw localization.

#### A.3 Pre-Specified Stratifications & 2×2 Outcome Quadrants
Evaluate all metrics stratified across:
1. **Real vs. Fake** (and by generator source: `ADE20K` vs `LHQ` vs `COCO` on Cartella for TruFor leakage control; `Car` vs `Building` on de Winter for NPR ProGAN-class check).
2. **Edit Type (Regime 1):** `original`, `pix2pix_magicbrush`, `semantic_agnostic`, `semantic_aware`.
3. **Visual Realism Heuristic (Regime 2):** `Standard` vs. `Futuristic` AI targets; paired comparison **`C2F` (Real Standard vs. AI Futuristic, human ~91% acc)** vs. **`F2C` (Real Futuristic vs. AI Standard, human ~55% acc)** + `C2C` / `F2F` (`PairCat 1..4` from `ImageCharacteristicsTable.xlsx`).
4. **2×2 Outcome Quadrants (Human Correct/Wrong × Detector Correct/Wrong):**
   - **Cartella Human Binary Decision Rule:** Primary = image-level mean Likert rating (`< 3.0` -> Human classifies **Fake**, `> 3.0` -> Human classifies **Real**; images with exact mean `== 3.0` excluded from binary quadrants and retained in continuous Spearman correlation). **Mandatory Sensitivity Checks:** (i) re-run grouping exact `3.0` as *Wrong/Uncertain*; (ii) re-run at **trial level** (`rating in {1,2}` vs `{4,5}`, excluding `3`) paired with that single observer's NSS!
   - **de Winter Human Decision Rules (Single-Image Parity + Exact 2AFC Pair-Level):**
     - *Single-Image Parity (`n = 160` images):* Assign pair-level human majority accuracy (`mean(Accuracy_image) >= 0.5` -> Human Correct, else Wrong) alongside single-image detector predictions for direct structural parity with Cartella.
     - *Exact 2AFC Pair-Level (`n = 80` pairs, primary behavioral match):* Pair `2×2` quadrants cross empirical human 2AFC decision (`mean(Accuracy_image) >= 0.5`) against detector **2AFC argmax accuracy** ($\arg\max(z_{\text{left}}, z_{\text{right}})$), evaluating pair-averaged spatial alignment (`NSS`, `CC`, `AUC`) across the true 2AFC errors.
   - **Detector Binary Decision Rule:** Report BOTH (a) uncalibrated default **`p > 0.5`** (`sigmoid(logit) > 0.5`) AND (b) **strictly out-of-fold 5-fold `GroupKFold` Youden-$J$ threshold** (`max(TPR - FPR)` fit on training folds only—required because zero-shot ProGAN logit offsets shift on unseen diffusion distributions).
   - **Continuous LBFS / Calibration Check:** Spearman rank correlation $\rho$ between image-level $\text{NSS}_i^{(m)}$ (and $\text{MiM}_i^{(m)}$ on masked edits) and continuous mean Likert / human accuracy across all images in each regime.

---

### Experiment B — Model-Agnostic Causal Patch Occlusion

Tests causally whether top human-fixated patches or top detector-attributed patches carry stronger true forensic signal.

1. **Matched-Area Budgets:** Evaluate fixed budgets **$q \in \{10\%, 20\%\}$** of image pixels ($H_i \times W_i$). *(On Cartella's `200` masked images, also evaluate an **exact GT-area-matched budget** $q_i = |M_{\text{GT},i}| / (H_i W_i)$ comparing `GT Mask` vs `Top Human-Gaze` vs `Top Model-Attribution` vs controls at identical per-image area!)*
2. **5 Spatial Conditions Compared at Identical Budget $q$ (per image $i$ and detector $m$):**
   1. **Top Human-Gaze (`Gaze`):** Top-$q\%$ pixels of the CV-smoothed all-observer human fixation map ($G_{\sigma_H}(\sum F_i)$).
   2. **Top Model-Attribution (`Model`):** Top-$q\%$ pixels of detector $m$'s CV-smoothed attribution map ($S_i^{(m)}$).
   3. **Ground-Truth Edit Mask (`GT`):** Exact binary mask $M_{\text{GT}, i}$ (`semantic_agnostic` + `semantic_aware` only, paired with exact-area $q_i$ `Gaze` and `Model` conditions).
   4. **Matched-Area Centre-Bias (`CB`):** Top-$q\%$ pixels of the leave-one-scene/pair-out Centre-Bias map.
   5. **Matched-Area Random Smooth Blobs (`Random`):** Average detector response over $K = 10$ seeded (`seed = 42 + k`) Gaussian-filtered white-noise fields ($\sigma_{\text{blob}} = 4.0\% \cdot D_i$), each thresholded at exact top-$q\%$ area. Using smooth Gaussian blobs rather than i.i.d. pixel Bernoulli noise prevents injecting artificial high-frequency pixel noise that would confound `NPR` (`scale=0.5` residual) and `SAFE` (`bior1.3` DWT)!
3. **High-Frequency Border-Artifact Mitigation (Primary vs. Sensitivity Fill):**
   - **PRIMARY Fill — Gaussian-Feathered Low-Pass Blur:** Compute blurred image $I_{\text{blur}} = G_{\sigma_{\text{occ}}}(I)$ ($\sigma_{\text{occ}} = 5.0\% \cdot D_i$, erasing local high-frequency texture and object identity) and blend smoothly using a feathered mask $m_{\text{soft}} = \text{clip}(G_{\sigma_{\text{edge}}}(M_{\text{bin}}), 0, 1)$ with $\sigma_{\text{edge}} = 1.0\% \cdot D_i$:
     $$I_{\text{occ}}^{\text{blur}} = (1 - m_{\text{soft}}) \odot I + m_{\text{soft}} \odot I_{\text{blur}}$$
   - **MANDATORY Sensitivity Fill — Feathered Image-Mean Gray-Out:** Replace $I_{\text{blur}}$ with per-image channel mean $\bar{I}$ using identical edge feathering $m_{\text{soft}}$: $I_{\text{occ}}^{\text{mean}} = (1 - m_{\text{soft}}) \odot I + m_{\text{soft}} \odot \bar{I}$, testing robustness against blur vs. constant-fill shifts.
4. **Causal Outcome Metrics (Reported Relative to `Random` and `CB` Controls):**
   - **Raw & Signed Logit Shift:** $\Delta z = z(I) - z(I_{\text{occ}})$ (separately for Real & Fake), and **signed true-class forensic drop** $\Delta y_{\text{dir}} = s_i \cdot (z(I) - z(I_{\text{occ}}))$ where $s_i = +1$ for Fake and $s_i = -1$ for Real (positive $\Delta y_{\text{dir}}$ = occlusion destroyed genuine class-discriminative evidence!).
   - **Probability Shift ($\Delta p$)** and **Image-Level Detection Degradation ($\Delta \text{AUROC} = \text{AUROC}_{\text{clean}} - \text{AUROC}_{\text{occ}}$)**, directly contrasting `Gaze − Random`, `Model − Random`, `Gaze − CB`, `Model − CB`, and `Gaze − Model`.

---

### PART 2 — Trained ML Stage Targeting Part 1 Benchmarks (Experiment C: Tasks C1–C3)

All Part 2 supervised models operate strictly out-of-fold on the **identical canonical 5-fold `GroupKFold`** partitions (`seed=42`) used in Part 1, benchmarked directly against Part 1's frozen detector and deferral baselines.

#### C.1 Strictly Grouped Cross-Validation & Zero-Leakage Calibration
- **Single-Image Evaluation (Regimes 1 & 2):** `5`-fold `GroupKFold` grouped strictly by **`100` base scenes** on Cartella (`20` scenes × `4` images = `80` test images/fold) and **`80` stimulus pairs** on de Winter (`16` pairs × `2` images = `32` test images/fold).
- **Exact 2AFC Pair-Level Evaluation (Regime 2 Only, `n = 80` pairs):** Identical `5`-fold `GroupKFold` over the `80` pairs (`16` test pairs/fold). For Task C1-2AFC, construct pairwise difference features comparing left vs. right stimulus images; for Task C2-2AFC, defer entire pairs directly to de Winter's empirical human pair accuracy (`mean(Accuracy_image)`).
- **Nested Inner Tuning:** Every `StandardScaler`, $L_2$ regularization `C`, shallow tree depth/leaf count, MLP early stopping, and Youden threshold is tuned **strictly inside each outer training fold via inner 4-fold `GroupKFold`**.

#### C.2 Compact Deployment-Realistic Feature Set & 3-Step Feature-Block Ablation (NO Test-Time Gaze)
To minimize multicollinearity on `n = 80 / 100` clusters, drop redundant raw $p_m = \sigma(z_m)$ probabilities from per-detector inputs and retain **`29` compact test-time features** (`10` logits/margins + `4` disagreement + `15` attribution geometry):
1. **Block 1 — Logits & Confidence Margins (`10` features):** raw fake logit $z_m$ and calibrated decision margin $|p_m - 0.5|$ for each of the $5$ detectors. *(Cartella leakage ablation: also evaluate the clean 4-detector `TruFor`-excluded set = `8` features.)*
2. **Block 2 — Cross-Detector Disagreement (`4` features):** std of z-scored logits across the 5 detectors, mean pairwise $|p_a - p_b|$, max pairwise $|p_a - p_b|$, and binary vote disagreement entropy $H(\bar{p}_{\text{vote}})$.
3. **Block 3 — Spatial Attribution Geometry (`15` features = `3 × 5` detectors):** per-detector normalized Shannon entropy of $\tilde{S}_i^{(m)}$, top-10% mass concentration ratio, and **centre-vs-periphery ratio** (mass inside central radius $r \le 0.25 D_i$ divided by outer mass).
- *(On Regime 2 2AFC pair-level models: Block 1 uses signed pair differences $\Delta z_m = z_m(x_{\text{left}}) - z_m(x_{\text{right}})$ and $|\Delta z_m|$ (`10` features); Block 2 uses std/mean/max/entropy of side choices across detectors (`4` features); Block 3 uses pair-average and signed difference of entropy/concentration/centre-periphery (`15` or compressed `10` summary features).)*
- **Mandatory 3-Step Feature-Block Ablation (Both Task C1 & Task C2):** Report strictly nested performance across:
  - **(i) Block 1 only** (Logits & Margins, `10` features)
  - **(ii) Blocks 1 + 2** (+ Cross-Detector Disagreement, `14` features)
  - **(iii) Blocks 1 + 2 + 3** (+ Spatial Attribution Geometry, `29` features)

#### C.3 Trained Model Families & Tasks C1–C3 (Fixed `seed = 42`)
Across all three tasks, train and compare: (1) `LogisticRegression` ($L_2$, inner-CV $C \in \{0.01, 0.1, 1.0, 10.0\}$), (2) `HistGradientBoostingClassifier` / `LGBMClassifier` (`max_depth ∈ {2, 3}`, `min_samples_leaf ∈ {10, 20}`, inner-CV), and (3) **Lightweight PyTorch MLP** (`d -> 32 -> 1`, ReLU, Dropout `0.3`, AdamW `wd=1e-2`, BCE loss on inner validation split).

- **Task C1 — Trained Detection Fusion (`Real vs. Fake` / `Left-AI vs. Right-AI` 2AFC):**
  - Predict ground-truth label ($y \in \{0, 1\}$ single-image; $y_{\text{2AFC}} = \mathbb{1}[\text{AI on left}]$ paired) using Part 1 zero-gaze features.
  - **Part 1 Benchmark to Beat:** Best individual frozen detector's held-out **AUROC** from §P1.0 (and best frozen **2AFC pair accuracy** on Regime 2 2AFC), tested via paired cluster bootstrap $\Delta\text{AUROC}$ ($\Delta\text{Acc}_{\text{2AFC}}$).
- **Task C2 — Trained Learning-to-Defer (L2D) Router:**
  - Predict AI error $y_{\text{err}, i} = \mathbb{1}[\hat{y}_{\text{AI}, i} \ne y_i]$ (targeting single-image best/ensemble AI error on both regimes, plus exact 2AFC AI error on Regime 2 pairs), outputting deferral score $r(x) = \hat{P}(\text{AI wrong} \mid x)$ (plus secondary utility score $\hat{P}(\text{AI wrong} \land \text{Human right} \mid x)$).
  - When deferred at rate $d$, route to the empirical human accuracy $a_i^{\text{hum}}$ (Cartella majority/trial Likert `<3`/`>3`; de Winter empirical human 2AFC trial accuracy `Accuracy_image`).
  - **Part 1 Benchmarks to Beat:** **AI-alone ($d=0\%$)**, **Human-alone ($d=100\%$)**, and **Part 1 Single-Detector Confidence-Threshold baseline**, scored on held-out **AURC** (lower is better) and **system accuracy at $d \in \{10\%, 20\%, 30\%\}$**.
- **Task C3 — Exploratory Oracle Gaze Ablation:**
  - Re-run identical 5-fold `GroupKFold` pipelines for **both Task C1 and Task C2** appending test-time human gaze statistics (`gaze saliency entropy`, `fixation count`, `median fixation duration`, `gaze centre-periphery ratio`, `human–detector NSS`) strictly as an upper-bound diagnostic quantifying extra detection/deferral headroom ($\Delta\text{AUROC}_{\text{C1}}$, $\Delta\text{AURC}_{\text{C2}}$).

#### C.4 Pre-Specified Study-2 Stimulus Selection Rule (`de Winter`, `CC BY 4.0`)
Select a candidate **`N = 40`-image balanced stimulus pool (`20` Real + `20` Midjourney v6.1, max 1 image per pair unless explicit pair-matched design)** for future human–AI Study 2 solely from de Winter's `CC BY 4.0` set using strict out-of-fold Part 1 / Task C1 predictions paired with empirical 2AFC human accuracy $a_i^{\text{hum}}$:
- **Bucket 1 — AI Catch / Human Fooled (`n = 20`: aim `10` Real, `10` AI):** Images/pairs where out-of-fold detector ensemble predicts accurately (`p_correct >= 0.65` and correct 2AFC argmax) while human accuracy $a_i^{\text{hum}} < 0.55$, ranked descending by `p_correct * (1 - a_i^{hum})` (expected enriched in `F2C` *Real Futuristic vs. AI Standard* heuristic traps).
- **Bucket 2 — Human Catch / AI Fooled (`n = 20`: aim `10` Real, `10` AI):** Images/pairs where detector ensemble misclassifies with high confidence (`p_wrong >= 0.65`) while human accuracy $a_i^{\text{hum}} \ge 0.70$, ranked descending by `a_i^{hum} * p_wrong`.
*(If either bucket contains `< 20` qualifying items meeting the `0.65` cutoff, relax confidence symmetrically from `0.65` to `0.55` before selection and log exact achieved counts.)*

---

## 4. Statistical Inference & Pre-Registered Negative-Result Criteria

### 4.1 Cluster Bootstrap Specification
- **Method:** Non-parametric **cluster percentile bootstrap**, **$B = 10,000$ resamples, `seed = 42`**, reporting point estimate and **`95%` percentile CIs** ($\text{CI}_{2.5\%}, \text{CI}_{97.5\%}$).
- **Resampling Unit (Zero Within-Cluster Independence Assumption):**
  - **Regime 1 (Cartella):** Resample **$n = 100$ base scenes** with replacement (carrying all 4 edit conditions—`original`, `pix2pix_magicbrush`, `semantic_agnostic`, `semantic_aware`—together as one cluster; for `TruFor` zero-overlap subset resample **$n = 65$ `ADE20K+LHQ` scenes**; for GT-mask metrics sample `n = 100` scenes and evaluate their masked images).
  - **Regime 2 (de Winter):** Resample **$n = 80$ stimulus pairs** with replacement (carrying both Real and AI images of the pair together).
- **Paired Differences:** Every method contrast ($\text{Detector} - \text{CB}$, $\text{Gaze} - \text{Model}$, $\text{Part2-Fusion} - \text{Part1-BestFrozen}$, $\text{L2D} - \text{Baseline}$) is computed **within each bootstrap resample** across identical sampled clusters. *(Note: On de Winter's 2×2, 2AFC, and L2D analyses where trial-level `~120`-observer human accuracy matters, cluster bootstrap at the pair level avoids anti-conservative observer-$N$ inflation.)*

### 4.2 Quantitative Negative-Result Criteria (No Vague Thresholds)

1. **Part 1 / Experiment A — Null Spatial Alignment (`Criterion A1`):**  
   Spatial alignment is declared **negative** in a regime if across **all 5 detectors** $m \in \{1\dots 5\}$:
   $$\text{NSS}_m < 0.25 \;\land\; \text{CI}_{97.5\%}(\text{NSS}_m) < 0.35, \qquad \text{OR} \qquad \text{CI}_{2.5\%}(\text{NSS}_m - \text{NSS}_{\text{CB}}) \le 0,$$
   OR if every detector's human-ceiling capture ratio fails $\rho_{\text{NSS}, m} = \text{NSS}_m / \text{NSS}_H < 0.30$ with $\text{CI}_{97.5\%}(\rho_{\text{NSS}, m}) < 0.40$ (capturing $< 30\text{--}40\%$ of explainable human consistency and failing to add signal beyond scene Centre Bias).
2. **Part 1 / Experiment A — Null Edit-Mask & LBFS Sensitivity (`Criterion A2`):**  
   Forensic-region selectivity is declared **negative** if on Cartella's `200` masked images no detector exceeds GT area chance by $0.05$: $\text{CI}_{2.5\%}(\Delta \text{MiM}_m) \le 0.05$ for all 5 detectors, AND in fake-image 2×2 LBFS quadrants $|\text{NSS}_{\text{HumanCorrect}} - \text{NSS}_{\text{HumanWrong}}| < 0.15$ with $95\%$ CI crossing $0$ across all 5 detectors.
3. **Part 1 / Experiment B — Null Causal Patch-Occlusion Signal (`Criterion B1`):**  
   Causal localization evidence is declared **negative** if under Primary feathered Gaussian-blur occlusion at $q = 20\%$ across all 5 detectors:
   $$\text{CI}_{2.5\%}(\Delta y_{\text{dir, Gaze}} - \Delta y_{\text{dir, Random}}) \le 0 \quad \land \quad \text{CI}_{2.5\%}(\Delta y_{\text{dir, Model}} - \Delta y_{\text{dir, Random}}) \le 0,$$
   AND $|\Delta \text{AUROC}_{20\%} - \Delta \text{AUROC}_{\text{Random}, 20\%}| < 0.03$ with $95\%$ CI spanning $0$. *(Distinct **Causal Dissociation** outcome: if `Model` clears `Random` while `Gaze` does not, i.e., $\text{CI}_{2.5\%}(\Delta y_{\text{dir, Model}} - \Delta y_{\text{dir, Gaze}}) > 0$ alongside negative Criterion A1, detectors extract non-human forensic cues rather than failing globally.)*
4. **Part 2 / Task C1 — Null Detection-Fusion Gain (`Criterion C1-Fusion`):**  
   Trained Part 2 multi-detector fusion is declared **negative** in a regime if all 3 trained models (`LogisticRegression`, `HistGradientBoosting/LightGBM`, `MLP`) fail to reliably improve over the **best individual frozen detector from Part 1**:
   $$\Delta \text{AUROC}_{\text{trained} - \text{best\_frozen}} \le 0.01 \quad \text{OR} \quad \text{CI}_{2.5\%}(\Delta \text{AUROC}_{\text{trained} - \text{best\_frozen}}) \le 0,$$
   (and on Regime 2 2AFC pairs, $\Delta \text{Acc}_{\text{2AFC, trained} - \text{best\_frozen}} \le +1.5$ percentage points or $\text{CI}_{2.5\%} \le 0$).
5. **Part 2 / Task C2 — Null Learning-to-Defer Utility (`Criterion C2-L2D`):**  
   Trained L2D routing is declared **negative** in a regime (tested both single-image and Regime 2 2AFC pair-level) if every trained router (`LogisticRegression`, `HistGradientBoosting/LightGBM`, `MLP`) fails **both** error prediction and selective deferral:
   - Error-prediction $\text{AUROC} < 0.65$ or $\text{CI}_{2.5\%}(\text{AUROC}) \le 0.55$, **AND**
   - $\Delta \text{AURC}_{\text{Baseline} - \text{L2D}} \le 0.005$ or $\text{CI}_{2.5\%}(\Delta \text{AURC}_{\text{Baseline} - \text{L2D}}) \le 0$ (plus $< +2.0$ percentage points accuracy gain at $d=20\%$ with $\text{CI}_{2.5\%} \le 0$ vs. Part 1 Single-Detector Confidence-Threshold, AI-alone, and Human-alone baselines).

---

## 5. Remaining `[UNVERIFIED]` Pre-Stage-1 Checklist

| Item | Current Status | Verification Plan at Start of Stage 1 |
| :--- | :--- | :--- |
| `Processed_data_task2c.mat` array storage version (`v7` vs `HDF5 v7.3`) & missingness | `[UNVERIFIED]` | Download 4TU `Code_and_Data.zip` (`1.16 GB`) + `Experiment_Material.zip` (`1.63 GB`) in Stage 1; test `scipy.io.loadmat` vs `h5py`, verify `Left_real`, `Accuracy_image`, `RT_image`, `is_NaN2`, and `160/160` PNG sizes (`1344×896`). |
| `TruFor` & `IML-ViT` exact peak VRAM on RTX 3050 (`3.684 GiB`) at `1024×1024` / `1344×896` | `[UNVERIFIED]` | Download checkpoints & run 10-image CUDA peak-memory profiler (`FP32` vs `FP16 AMP` parity `< 0.005` / `< 0.01`); trigger CPU/Colab T4 fallback if OOM. |
| `TruFor` runtime `mmcv` / `mmsegmentation` dependency requirement | `[UNVERIFIED]` | Inspect `TruFor_train_test/lib/models/cmx/` imports after Stage 1 clone; verify pure PyTorch + `timm` execution in `.venv` without brittle `mmcv-full` build. |
| `SAFE` checkpoint exact output dimension (`fc1` `out_features = 1` vs `2`) | `[UNVERIFIED]` | Inspect `checkpoint-best.pth` `state_dict['fc1.weight'].shape` on download to confirm logit sign/difference convention (`fc1[:,1]-fc1[:,0]` vs `fc1[:,0]`). |
| `UniversalFakeDetect` FP16 vs FP32 tile logit parity & optimal tile stride | `[UNVERIFIED]` | Verify `FP16` vs `FP32` max logit diff (`< 1e-3`) across 10 multi-resolution sample images in Stage 1 sanity check. |
| Noiseprint++ exact self-supervised camera-model training datasets | `[UNVERIFIED]` | Itemized camera list omitted from `arXiv:2212.10957` text; note as camera-model contrastive pretraining limitation (not manipulation-mask supervision). |
| Exact de Winter Study-2 bucket yield (`n=20` per bucket at `p >= 0.65`) | `[UNVERIFIED]` | Observed only once Stage 2/3 out-of-fold detector predictions run on the `160` CC BY 4.0 stimuli; fallback `0.65 -> 0.55` pre-specified in §C.4. |
