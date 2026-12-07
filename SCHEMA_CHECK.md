# Stage 0.5 — Schema & Model Feasibility Check (`gaze-forensics`)

**Date:** 2026-12-07  
**Workspace:** `/home/purab/Purab/Projects/Research7`  
**Scope:** Targeted verification of (1) Cartella et al. (2024) `dataset.zip` schema, (2) de Winter et al. (2025) 4TU dataset structure & coordinate mapping, and (3) `TruFor` + clean localization alternatives (without writing `PROTOCOL.md`, experiment code, or downloading detector weights).  
**Environment:** Python `.venv` with `torch 2.15.0+cu132`, CUDA available on `NVIDIA GeForce RTX 3050 4GB Laptop GPU` (`3.684 GiB` usable VRAM). `data/` confirmed ignored in [.gitignore](file:///home/purab/Purab/Projects/Research7/.gitignore#L1).

---

## Check 1: Cartella et al. (2024) — *Unveiling the Truth* (`dataset.zip`)

Archive downloaded strictly to [dataset.zip](file:///home/purab/Purab/Projects/Research7/data/cartella/dataset.zip) (`51,635,993` bytes, `617` zip entries; extracted in-memory read-only).

### 1.1 Directory Structure, Image Counts & Resolutions

- **Image subsets (`dataset/images/`, `.jpg`, 400 total images across 100 source scene IDs):**
  - `original/`: `100` images (`35` `COCO_*`, `35` `ADE_*`, `30` `LHQ_*`)
  - `pix2pix_magicbrush/`: `100` images
  - `semantic_agnostic/`: `100` images
  - `semantic_aware/`: `100` images
- **Resolutions (`W × H`):** Across **all 4 subsets identically**, there are **`14` unique resolutions**, ranging from `480` to `1024` pixels on each axis. Edited images match their corresponding `original` `(W, H)` dimensions 1:1. Top 5 sizes (accounting for `89/100` scenes):
  - `(1024, 1024)`: `30`
  - `(680, 512)`: `22`
  - `(640, 480)`: `21`
  - `(480, 640)`: `9`
  - `(768, 512)`: `7`
- **Prompt / Instruction Metadata JSONs (6 files):**
  - `dataset/ip2p_edit_instructions_{ADE,COCO,LHQ}_subset.json` (e.g., `'COCO_000000056413': 'replace road with a similar one'`). Note: actual filenames use plural `instructions`, whereas `dataset/readme.txt` writes singular `instruction`.
  - `dataset/semantic_aware_prompt_{ADE,COCO,LHQ}_subset.json`.

### 1.2 Binary Masks Coverage (`dataset/masks/`)

| Subset | Masks Present? | Count | Format & Unique Values | Size Mismatches vs. Image | Edited Area Fraction (`mask > 0`) |
| :--- | :---: | :---: | :--- | :---: | :--- |
| `semantic_agnostic` | **Yes** | `100` | `.png`, mode `'L'`, values `[0, 255]` | `0` | `min = 0.498`, `median = 0.500`, `max = 0.520` |
| `semantic_aware` | **Yes** | `100` | `.png`, mode `'L'`, values `[0, 255]` | `0` | `min = 0.018`, `median = 0.216`, `max = 0.946` |
| `pix2pix_magicbrush` | **NO** | **`0`** | Whole-image instruction edit (no mask dir) | N/A | N/A |
| `original` | N/A | `0` | Pristine | N/A | `0` |

> **Design implication:** Ground-truth mask localization alignment (`IoU` / `mass-in-mask` / inside-vs-outside edit masking) applies strictly to **`semantic_agnostic` + `semantic_aware` (`200` fake images)**; **`pix2pix_magicbrush` (`100` fake images)** lacks binary edit masks and must be analyzed via image-level gaze-vs-detector attribution metrics without pixel mask GT (or paired pixel difference maps if explored separately).

### 1.3 `gaze_data.pickle` Exact Schema & Fields

Top-level object: `dict[img_id][edit_type][user_slot]` -> trial `dict`.
- **Dimensions:** `100` image IDs × `4` edit types × **`5` observer slots (`user_1`..`user_5`)** = **`2,000` trials total**, `0` zero-fixation trials (`fixations/trial`: `min = 8`, `median = 38.0`, `max = 76`).
- **Observer ID caveat:** `user_1..user_5` are **per-stimulus anonymized slot keys (`user_1`..`user_5` appear 400 times each)**, not global participant IDs `1..20` across the experiment (`arXiv:2403.08933` §II-C reports 20 subjects each viewing 100 images across non-repeating `img_id`s). Cross-image subject random intercepts (`1 | subject_id`) therefore cannot be recovered from the public pickle.

Exact **7 keys per trial dictionary**:

| Key | Python Type | Verified Contents & Units |
| :--- | :--- | :--- |
| `rating` | `int` (`1..5`) | **Yes — stored directly inside `gaze_data.pickle`!** 5-point Likert authenticity score (`1` = confident fake .. `5` = confident real). Observed means/distributions (`n=500` trials/type):<br>• `original`: mean **`4.120`** `{1:17, 2:35, 3:62, 4:143, 5:243}`<br>• `pix2pix_magicbrush`: mean **`1.902`** `{1:284, 2:89, 3:55, 4:36, 5:36}`<br>• `semantic_agnostic`: mean **`2.350`** `{1:212, 2:100, 3:47, 4:83, 5:58}`<br>• `semantic_aware`: mean **`2.758`** `{1:147, 2:97, 3:73, 4:96, 5:87}` |
| `timestamp` | `list[float]` | Milliseconds (`ms`). Sample interval `median dt = 11.076 ms` (~90 Hz); trial span `ts[-1] - ts[0]`: `min = 3907.99 ms`, `median = 5040.04 ms`, `max = 5084.75 ms` (5s stimulus viewing). |
| `x_coords`, `y_coords` | `list[np.float64]` | Raw gaze sample coordinates (all fixations + saccades). |
| `x_fix`, `y_fix` | `list[np.float64]` | IVT fixation centroids (consecutive `'Fixation'` samples averaged per `dataset/readme.txt`). |
| `ivt_classification` | `dict` (`'segments'`, `'classes'`) | `'segments'`: `ndarray[int]` assigning consecutive run IDs (`0, 1, 2, ...`) to each raw sample index.<br>`'classes'`: `ndarray[object]` of `'Fixation'` / `'Saccade'` matching sample indices. **Precomputed fixation durations are NOT a separate key, but ARE directly derivable** from `timestamp` + `'segments'`/`'classes'`: across `78,099` fixation segments (`2,000` trials), `ts_seg[-1] - ts_seg[0]` spans `min = 0.0 ms` (single-sample fixations), `median = 42.04 ms`, `p95 = 243.77 ms`, `max = 1165.98 ms`. |

### 1.4 Coordinate Frame Proof & Data Hygiene Gotcha

- **Coordinate frame verified as IMAGE PIXELS (`x ∈ [0, W_img]`, `y ∈ [0, H_img]`), NOT `1920×1080` screen pixels:**
  - Across **`1,997 / 2,000` trials (`99.85%`)**, all fixation `(x_fix, y_fix)` coordinates lie strictly within each image's own `[0, W_img] × [0, H_img]` bounds (`0` negative coordinates across all 2,000 trials), tracking varying aspect ratios cleanly (e.g., `680×512`, `480×640`, `1024×1024`).
- **Critical `1000×` scaling bug found in `3 / 2,000` trials (`0.15%`):**
  1. `ADE_00017019` / `semantic_agnostic` / `user_5` (`680×512`): `x_fix ∈ [206.98, 415590.90]`, `y_fix ∈ [67051.63, 214051.31]` -> dividing by `1000` yields `[0.21, 415.59] × [67.05, 214.05]` px (valid inside `680×512`).
  2. `LHQ_0084399` / `original` / `user_5` (`1024×1024`): `x_fix ∈ [616.95, 1013768.90]`, `y_fix ∈ [279545.69, 994389.40]` -> `/1000` yields `[0.62, 1013.77] × [279.55, 994.39]` px.
  3. `LHQ_0084399` / `pix2pix_magicbrush` / `user_1` (`1024×1024`): `x_fix ∈ [188.15, 939964.84]`, `y_fix ∈ [525891.41, 1005401.81]` -> `/1000` yields `[0.19, 939.96] × [525.89, 1005.40]` px.
  - All `3` trials otherwise have normal duration (`~5028–5040 ms`), sample count (`371–403`), and fixation count (`29–49`). Protocol must explicitly normalize any trial whose raw max exceeds `(W_img, H_img)` by `1000.0` (or verify whether `rating`/`duration` exclusion is safer, though `÷ 1000` recovers exact image-frame bounds).

---

## Check 2: de Winter et al. (2025) — 4TU Midjourney Study (`doi:10.4121/96b5eb59-b9a4-4094-8c47-04c14d57af1a`)

Inspected directly via HTTP `GET` on `readme.txt` and HTTP byte-`Range` central-directory + member reads on `Code_and_Data.zip` (`1,161,253,090` bytes) and `Experiment_Material.zip` (`1,630,361,122` bytes) without downloading the 2.79 GB archives locally.

### 2.1 Self-Contained Structure & Verified File Inventory

- **`Code_and_Data.zip` (`15` entries):**
  - `Processed_data_task2c.mat` (`1,177,125,286` bytes): Pre-processed `255 × 40 × 14400` EyeLink gaze/pupil traces + behavioral arrays (`241` valid participants after excluding 14 IDs listed in `readme.txt`).
  - MATLAB scripts: `read_and_process.m`, `heatmap_overlay.m`, `determine_visual_characteristics_of_images.m`, `FixationFilterEyelink1000v112.m`, `process_o3_output.m`, `customcolormap.m`.
  - Tables & auxiliary files: `Scores_per_participant_and_trial.xlsx`, `corrMatrix.mat`, `strategies.mat`, `mat-files o3/*.mat`.
  - *(Note: `.mat` internal variable values in the 1.17 GB `Processed_data_task2c.mat` were NOT loaded into memory per Stage 0.5 size discipline; dimensions/variable meanings are verified from `readme.txt` + `read_and_process.m` + `heatmap_overlay.m`, and actual `.mat` array loading remains `[UNVERIFIED]` until Stage 1 download.)*
- **`Experiment_Material.zip` (`1,294` entries):**
  - `Image stimuli/Set 1/` (`80` `.png` files) and `Image stimuli/Set 2/` (`80` `.png` files) = **`160` PNGs total** (`80` real + `80` Midjourney v6.1 pairs).
  - `Image stimuli/readme resize real images.txt` & `Image stimuli/ImageCharacteristicsTable.xlsx`.
  - `Experiment Builder/` (SR Research runtime), `Demo video (Set 1).mp4`, `Questionnaire.pdf`.
  - **Minor archival discrepancy noted:** Top-level `readme.txt` mentions `Image generation process.pdf` and `Experiment_Material/Image_Characteristics.xlsx`; directory inspection confirms `ImageCharacteristicsTable.xlsx` resides under `Experiment_Material/Image stimuli/`, while `Image generation process.pdf` was absent from the `Experiment_Material/` root `[UNVERIFIED inside Experiment Builder subfolders]`.
- **Self-contained?** **Yes.** Together, `Code_and_Data.zip` + `Experiment_Material.zip` contain all 160 stimulus PNGs, full participant×trial 2,000 Hz gaze matrices, trial randomization/position flags (`Left_real`, `Random_image`), behavioral RT/accuracy/keypresses, and exact display geometry scripts needed to reconstruct single-image gaze maps.

### 2.2 Exact Screen Geometry & Mapping 2,000 Hz Gaze to Individual Images

Confirmed directly from `Code_and_Data/heatmap_overlay.m` (lines 23–98, 255–263), `FixationFilterEyelink1000v112.m` (lines 535–540), and `Experiment_Material/Image stimuli/readme resize real images.txt`:

- **Display & eye-tracker parameters:**
  - Full screen: **`1920 × 1080`** pixels, viewing distance `960 mm`, `2000 Hz` effective grid (`1 sample = 0.5 ms`, `12,000` samples = `6s` window; `Xtask2`/`Ytask2`/`P2`/`is_NaN2` stored as `255 × 40 × 14400`, with `TV = 1000:10000` / `IV = 1:10000` corresponding to the 5s viewing window in analysis scripts).
  - **Stored PNG resolution (`160/160` confirmed `1344 × 896` protocol; `6/6` sampled headers across Set 1 & Set 2 verified `(1344, 896) RGB PNG`):** Real photos were proportionally resized & center-cropped to `1344 × 896` px (`3:2` aspect ratio).
- **On-screen side-by-side bounding boxes (`896 × 597` displayed size = exact `1.5×` downscale of `1344 × 896`):**
  - Left image center: `[480, 540]` -> **`left_xmin = 32` (`33 - 1`), `left_ymin = 242` (`243 - 1`), width = `896`, height = `597`** (`x_screen ∈ [32, 928]`, `y_screen ∈ [242, 839]`).
  - Right image center: `[1440, 540]` -> **`right_xmin = 992` (`993 - 1`), `right_ymin = 242` (`243 - 1`), width = `896`, height = `597`** (`x_screen ∈ [992, 1888]`, `y_screen ∈ [242, 839]`).
- **Clean single-image coordinate remapping rule:**
  - Use `Left_real(p, trial)` (`1` = real image on left / AI on right; `0` = real image on right / AI on left):
    - Real image displayed coords: `x_disp = x_screen - (left_xmin if Left_real==1 else right_xmin)`, `y_disp = y_screen - 242`.
    - AI image displayed coords: `x_disp = x_screen - (right_xmin if Left_real==1 else left_xmin)`, `y_disp = y_screen - 242`.
    - Filter strictly `0 <= x_disp <= 896` and `0 <= y_disp <= 597` (plus `is_NaN2 == 0`), then multiply `(x_disp, y_disp)` by `1.5` (`1344/896`) to place gaze cleanly onto native `1344 × 896` PNG coordinates (or evaluate detectors on `896×597` / `1344×896` identically).
  - **Fixation extraction:** `Processed_data_task2c.mat` stores median-filtered `2,000 Hz` gaze samples (`Xtask2`, `Ytask2`, `is_NaN2`), while `FixationFilterEyelink1000v112.m` (Nyström & Holmqvist adaptive velocity threshold `30 deg/s`, `min_fix = 100 ms`, `p2mm = 0.2765625`) is included in `Code_and_Data.zip` so discrete fixations + durations can be extracted deterministically per trial and assigned cleanly to the Left vs. Right stimulus box!

### 2.3 Behavioral Columns & Trial Metadata

- **Inside `Processed_data_task2c.mat` (`readme.txt` & `read_and_process.m`):**
  - `image1`, `image2` (`255 × 40`): stimulus IDs on left and right.
  - `Accuracy_image` (`255 × 40`): `1` = correct, `0` = incorrect (`read_and_process.m` also coerces `-1` -> `0`).
  - `RT_image` (`255 × 40`): keypress reaction time (`ms`; `0` = late/no response, treated as `5000 ms` in `read_and_process.m`).
  - `Keypress_image`, `Random_image`, `Left_real` (`255 × 40`).
- **`Scores_per_participant_and_trial.xlsx` (verified `17` sheets, `40` stimulus columns `Stim_01..Stim_40`):**
  `Accuracy_by_trial`, `RT_by_trial`, `LeftEyeRT_by_trial`, `RightEyeRT_by_trial`, `AI_EyeRT_by_trial`, `Real_EyeRT_by_trial`, `AI_left_by_trial` (plus `_by_image` equivalents, `ImageNumber_per_trial`, `Participant_set`, `Image_category`).
- **`ImageCharacteristicsTable.xlsx` columns verified:**
  `idx, filename, setNum, pairIdx, pairCat, pairDesc (R-S vs AI-F etc.), objCat (1 car / 2 building), isFutur, isStand, isReal, isAI, Brightness, Contrast, Coloration, Saturation, Entropy`.

---

## Check 3: `TruFor` & Clean Localization Alternatives

### 3.1 `TruFor` Weight Hosting, Mirrors & License

- **Official URL (`https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip`):** **HTTP `502 Bad Gateway`** (down when checked; corroborated by open outage reports in `grip-unina/TruFor` Issue #31).
- **Verified Working Mirrors (HTTP `200` on 2026-12-07):**
  1. Official Issue #31 collaborator Google Drive (`@davin11`): `https://drive.google.com/file/d/1iDogtuwsyMb1sVf6dBNXZQViz0f36-a_/view`
  2. Community Hugging Face direct-fetch mirror: `https://huggingface.co/DaniilOr/detect/resolve/main/weights/trufor.pth.tar` (`281,496,429` bytes / `~268.5 MiB`, `Accept-Ranges: bytes`).
- **License:** **GRIP-UNINA proprietary non-commercial / nonprofit academic research license (`LICENSE_OPEN.txt`, Copyright 2023)** — allows nonprofit academic research (such as our benchmark + non-commercial academic Study 2), **prohibits commercial use**.

### 3.2 Architecture, Preprocessing & RTX 3050 (`3.684 GiB`) Feasibility

- **Architecture (`trufor_ph3.yaml`, `builder_np_conf.py`, `dual_segformer.py`, `arXiv:2212.10957`):**
  - **Noiseprint++ extractor (`NP++`):** DnCNN (`17` network levels / `15` hidden `64`-channel layers per paper §3.1 + `builder_np_conf.py`, `3 -> 1` noise residual at full `H × W`).
  - **Dual-branch CMX encoder (`mit_b2`):** Mix Transformer B2 (`patch_size=4, embed_dims=[64, 128, 320, 512], depths=[3, 4, 6, 3], num_heads=[1, 2, 5, 8], sr_ratios=[8, 4, 2, 1]`) with spatial/channel Cross-Modal Feature Rectification Modules (`CM-FRM`) + `FFM`, using **no fixed positional embeddings**.
  - **Dual Decoders & Detector Head:** `loc_head` (`MLPDecoder`, `embed_dim=512`), `conf_head` (`MLPDecoder`, `embed_dim=512`), and `det_head` (`confpool` MLP `8D -> 128D -> 1D` global integrity score).
- **Preprocessing (`dataset_test.py` & `test.py`):** Loads RGB directly via `PIL`, divides by `256.0` (normalization occurs inside the model), **`batch_size=1`, runs at full native resolution with zero forced crop/resize**. (`trufor_ph3.yaml` sets `VALID.MAX_SIZE: 2048` during training validation; test scripts pass native sizes up to GPU memory).
- **RTX 3050 (`3.684 GiB`) feasibility:** Checkpoint file is `281.5 MB` (~`68.7M` parameters inferred from `mit_b2` dual-stream CMX + dual decoders `[UNVERIFIED exact count without instantiating weights]`). In inference (`torch.no_grad()`, `batch_size=1`, optional FP16), Cartella sizes (`480×640` to `1024×1024`) and de Winter sizes (`896×597` / `1344×896`) are expected to fit inside `3.684 GiB` VRAM — **however, exact peak CUDA VRAM on RTX 3050 at `1024×1024` / `1344×896` (where `mit_b2` Stage-1 attention computes over `256×256` tokens with `sr_ratio=8`) remains `[UNVERIFIED]` until Stage 1 checkpoint profiling** (note `test.py` can also fall back to CPU `-g -1` or half-res / tiling only if OOM occurs, though native `FP16`/`FP32` test comes first). Also note `mmcv-full==1.5.3` / `mmsegmentation==0.25.0` appear in `trufor_conda.yaml` (check whether `TruFor_train_test` inference imports `mmcv` strictly `[UNVERIFIED]` vs pure PyTorch `builder_np_conf.py` + `timm`).

### 3.3 CRITICAL Training-Data Overlap Discovery (Cartella `COCO train2017` Split!)

| TruFor Component / Dataset | Real / Fake Images | Verified Overlap with Cartella (2024) | Verified Overlap with de Winter (2025) |
| :--- | :---: | :--- | :--- |
| **Noiseprint++ (Phase 1)** | Contrastive camera patches, 512 editing histories | Exact camera corpus list not itemized in paper `[UNVERIFIED]` (camera-model self-supervised, no manipulation masks) | Camera-model self-supervised only; zero Midjourney synthetic exposure |
| **Supervised Loc/Det (Phases 2 & 3)** | `CASIA v2` (7,491 / 5,105)<br>`FantasticReality` (16,592 / 19,423)<br>`IMD2020` (414 / 2,010)<br>**`tampCOCO` (- / 400K)**<br>`tampered RAISE` (24,462 / 400K) | **PARTIAL SCENE OVERLAP CONFIRMED:** Live `HEAD` checks against `images.cocodataset.org` prove **`35 / 35` of Cartella's `COCO_*` IDs come from `COCO train2017`** (`0 / 35` from `val2017`). `tampCOCO` was synthesized from the **COCO training set** + COCO masks! While **SD v2.0 inpainting and MagicBrush InstructPix2Pix forgeries are unseen**, those `35` COCO base scenes overlap `TruFor`'s pristine-background pixels.<br>**ZERO OVERLAP on the remaining `65 / 100` scenes (`35 ADE20K` + `30 LHQ`).** | **ZERO OVERLAP** (`80` Unsplash/Wikimedia photos + `80` Midjourney v6.1, all 2024–2025 stimuli unseen by 2022–2023 `TruFor`). |

> **Protocol Guardrail Required:** Because `35/100` Cartella base scenes (`COCO_*`) belong to `COCO train2017`, `TruFor` **cannot be claimed strictly zero-scene-overlap on all 100 Cartella images**. We must report `TruFor` results **stratified by `ADE20K + LHQ` (`n=65` scenes = `260` images, strictly zero-overlap)** vs. **`COCO` (`n=35` scenes = `140` images, shared `train2017` background distribution)**, AND pair `TruFor` with a clean `CASIAv2`-only localizer below.

### 3.4 Clean Zero-Overlap Localization Alternatives Audited

- **Why `CAT-Net`, `SAFIRE` (AAAI 2025), and `Mesorch` `ckpt_mesorch` share the exact same `tampCOCO` overlap:**
  - `CAT-Net` (original protocol), `SAFIRE` (`mjkwon2021/SAFIRE` README explicitly lists `FantasticReality`, `CASIA`, `IMD2020`, `TampCOCO`), and `Mesorch` (`scu-zjz/Mesorch` `balanced_dataset.json` lists `CASIA2.0`, `FantasticReality`, `IMD_20_1024`, `tampCOCO`) **all train on `tampCOCO` (`COCO train2017`)**. Note `Mesorch` (`ConvNeXt-Tiny + MiT-B3`, `512×512`) otherwise has clean GDrive/Baidu checkpoints (`mesorch-98.pth`, `mesorch_p-118.pth`).
- **Recommended Zero-COCO-Overlap Localization Companion: `IML-ViT` (`CASIAv2`-only checkpoint)**
  - **Repo & License:** `https://github.com/SunnyHaze/IML-ViT` (**`MIT` License** — clean for open academic research & Study 2 pipeline).
  - **Weights:** Official Google Drive folder `1Ztyiy2cKJVmyusYMUlwuyPecBefTJCPT` (HTTP `200`, hosted both `CASIAv2`-trained checkpoint and `CAT-Net`-protocol checkpoint `[exact filename inside GDrive folder UNVERIFIED without download]`).
  - **Clean Training Data (`CASIAv2`-only checkpoint):** Trained **strictly on `CASIA v2`** (MAE ViT-Base pretrained on ImageNet, `input_size=1024`, `patch_size=16`, `embed_dim=768`, `depth=12`, `num_heads=12`, zero-padded to `1024×1024` at inference) -> **0% overlap with `COCO`, `ADE20K`, `LHQ`, `RAISE`, Midjourney v6.1, SD v2.0, and InstructPix2Pix**.
  - **RTX 3050 feasibility:** Standard ViT-Base (`~86M` params + lightweight MLP/edge decoder) at `1024×1024` zero-padded input (`batch_size=1`); exact peak VRAM `[UNVERIFIED]` without checkpoint instantiation, feasible under FP16/AMP or full precision if attention buffers stay under `~2.8 GiB` `[UNVERIFIED]`.

---

## Summary Go/No-Go Readiness for `PROTOCOL.md`

| Check | Status | Actionable Adjustments Required Before `PROTOCOL.md` |
| :--- | :---: | :--- |
| **1. Cartella (`dataset.zip`)** | **GO** | 1. Exclude `pix2pix_magicbrush` from pixel-mask GT metrics (it has `0` masks; keep it in image-level attribution/realism analyses).<br>2. Rescale the `3 / 2,000` `~1000×` outlier trials (`÷ 1000`) with an explicit bounds assertion (`[0, W] × [0, H]`).<br>3. Derive fixation durations from `timestamp` + `ivt_classification`; treat `user_1..user_5` strictly as within-image observer slots (not global subject IDs). |
| **2. de Winter 4TU** | **GO** | 1. Extract single-image gaze/fixations via `Left_real` and exact boxes (`left=[32, 242, +896, +597]`, `right=[992, 242, +896, +597]`), scaled `× 1.5` to `1344 × 896` PNGs.<br>2. Re-extract EyeLink fixations using the included `FixationFilterEyelink1000v112.m` logic (filtering `is_NaN2==0`). |
| **3. `TruFor` + Companion** | **GO (with stratification)** | 1. Fetch `TruFor` checkpoint via HF mirror `DaniilOr/detect` or collaborator GDrive; document nonprofit license.<br>2. Stratify Cartella `TruFor` analysis into **`ADE20K + LHQ` (`n=65` zero-overlap)** vs. **`COCO train2017` (`n=35`)**, and include **`IML-ViT` (`CASIAv2`-only checkpoint)** (zero `COCO`/diffusion overlap) + `UniversalFakeDetect` / `NPR` / `SAFE` for global/local attribution comparison.<br>3. Benchmark `TruFor` (`1024×1024` / `1344×896`) & `IML-ViT` peak VRAM on RTX 3050 first thing in Stage 1 (`FP16`/`FP32`). |
