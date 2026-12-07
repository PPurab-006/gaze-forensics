# Study Protocol: `gaze-vs-model`

**Status:** Revised protocol awaiting review (no experiment code written, no packages installed, no datasets downloaded)  
**Workspace:** `/home/purab/Purab/Projects/Research7`  
**Primary Sources Verified (read-only source inspection):**
- `github.com/matthias-k/pysaliency` (cloned read-only at `/tmp/refs/pysaliency`)
- `github.com/matthias-k/DeepGaze` (cloned read-only at `/tmp/refs/DeepGaze`)
- Linardos et al. (ICCV 2021, arXiv:2105.12441); Borji & Itti (CVPRW 2015, CAT2000); Hou & Zhang (CVPR 2007, Spectral Residual).

---

## 1. Research Question

**Primary Confirmatory Question (Overall, $N = 200$ images):**  
Evaluated zero-shot without training or tuning on CAT2000, how accurately do spatial fixation predictions from pretrained **DeepGaze IIE** align with human free-viewing eye fixations across CAT2000 relative to:
1. An out-of-sample **CAT2000 centre-bias** baseline (primary baseline),
2. The **MIT1003 centre-bias** prior (`centerbias_mit1003.npy`, secondary spatial baseline),
3. A **Spectral Residual** low-level saliency baseline, and
4. The empirical **human inter-observer consistency ceiling** (leave-one-observer-out)?

**Secondary Questions (Exploratory per category, $n = 10$ images/category):**
1. Across the 20 CAT2000 categories, which categories show the smallest and largest gaps between DeepGaze IIE and the human ceiling?
2. How much of DeepGaze IIE's per-category NSS performance exceeds the CAT2000 centre-bias baseline and the Spectral Residual baseline?
3. Do model–baseline–human rankings agree between **NSS** (primary) and **CC** / **AUC** (secondary)?

---

## 2. Dataset and Sample

### 2.1 Dataset: CAT2000 (via `pysaliency`)
- **Loader:** `pysaliency.external_datasets.get_cat2000_train(location=..., version='1.1')` (`pysaliency/external_datasets/cat2000.py:89-134, 260-394`; re-exported in `pysaliency/__init__.py:87`).
- **Why `version='1.1'`:** `version='1'` is deprecated (`cat2000.py:125`) and retains repeated fixations and 1-based MATLAB coordinates; `version='1.1'` deduplicates repeated fixations and subtracts `1` from `x` and `y` (`cat2000.py:100-104, 366-377`).
- **Split Selection:** CAT2000 train split only (`2,000` images; `100` per category across `20` categories), because `get_cat2000_test` provides stimuli only with human fixations held out (`cat2000.py:24-35`).
- **Verified Stimulus & Fixation Structure (`pysaliency` source & tests):**
  - Uniform image resolution across all 2,000 train images: **`(1080, 1920)`** (`height = 1080`, `width = 1920`; `cat2000.py:263-264`, `tests/test_external_datasets.py:141-142`).
  - **18 subjects per image**, 5-second free-viewing presentation (`cat2000.py:265-266`); out-of-bounds fixations (`x < 0`, `y < 0`, `x >= 1920`, `y >= 1080`) and `NaN` entries are discarded (`cat2000.py:368-373`); `v1.1` contains `667,804` fixations (`tests/test_external_datasets.py:147`).
  - Category labels are stored as integer indices `0..19` in `stimuli.attributes['category']`, assigned from lexicographically sorted subdirectory names (`cat2000.py:317-320`, `tests/test_external_datasets.py:143-145`).
  - **Data-extraction primary path and fallback:** Primary loader is `get_cat2000_train(location=..., version='1.1')`, which invokes `run_matlab_cmd('load_cat2000;', cwd=temp_dir)` (`cat2000.py:281-282, 338`; `scripts/load_cat2000.m:1-16`), and `tests/test_external_datasets.py:125` marks the CAT2000 train test `@pytest.mark.skip_octave`. Whether MATLAB or GNU Octave can execute `load_cat2000.m` in the local environment is **`[UNVERIFIED]`**. **Pre-specified fallback (if MATLAB is unavailable and Octave fails on `load_cat2000.m`):** parse `trainSet/allFixData.mat` directly in Python (`scipy.io.loadmat` / `h5py`), replicate `cat2000.py:366-377` exactly (1-based to 0-based subtraction `new_x = x - 1`, `new_y = y - 1`, `NaN` and out-of-bounds `[0, 1920) × [0, 1080)` filtering, and consecutive duplicate fixation deduplication), and enforce an exact assertion that total extracted fixations `== 667,804` (`tests/test_external_datasets.py:147`).
- **Unverified Dataset Details:**
  - **`[UNVERIFIED]`** Exact 20 category directory strings inside `trainSet.zip` (discovered dynamically via `glob` in `cat2000.py:314-319`, not hardcoded in `pysaliency`; literature reports `Action`, `Affective`, `Art`, `BlackWhite`, `Cartoon`, `Fractal`, `Indoor`, `Inverted`, `Jumbled`, `LineDrawing`, `LowResolution`, `Noisy`, `Object`, `OutdoorManMade`, `OutdoorNatural`, `Pattern`, `Random`, `Satellite`, `Sketch`, `Social`).
  - **`[UNVERIFIED]`** Exact viewing geometry (`pixels_per_dva`, reported in external literature as ~38 px/dva) and exact gray-border padding geometry per category in `trainSet.zip`.

### 2.2 Sampling Plan (Seed `42`)
- **Evaluation Sample (`N = 200`):** Sample **10 images per category** across all 20 categories (`20 × 10 = 200` images).
- **Non-Sampled Pool (`N_rest = 1,800`):** The remaining **90 images per category** (`1,800` images total) are strictly reserved for fitting the primary CAT2000 centre-bias model and selecting smoothing bandwidths (Sections 5 and 6).
- **Deterministic Sampling Procedure:**
  1. Load `stimuli, fixations = pysaliency.get_cat2000_train(location=..., version='1.1')`.
  2. Partition stimulus indices by `stimuli.attributes['category']` (`0..19`, which are already ordered by sorted category directory name per `cat2000.py:318-320`).
  3. Within each category `c` (`0` to `19` in ascending order), sort stimuli lexicographically by their relative filename (or canonical `stimulus_ids` if in-memory `Stimuli`).
  4. Using a single generator `rng = np.random.default_rng(42)`, call `rng.choice(cat_indices, size=10, replace=False)` once per category in category order `0..19`.
  5. Freeze and save the 200 sampled indices/IDs and 1,800 non-sampled indices/IDs to a manifest before any model or baseline evaluation.

---

## 3. Input Resizing, Padding, and Pretrained Model Specification

### 3.1 Fixed Input Resizing and Padding Rule
- **Padding rule (all models, baselines, and human maps):** Preserve the full **`1080 × 1920`** CAT2000 frame as loaded by `pysaliency` with **no cropping of gray margins and no additional padding**.
  - *Justification:* Human fixations in `cat2000.py:368-371` are bounded and indexed in the full `1080 × 1920` presentation frame (`(1080, 1920)`), and `pysaliency` requires predicted maps to match each stimulus's shape (`saliency_map_models.py:336, 655, 672`). Cropping margins would change pixel counts, map means/standard deviations (`NSS`, `CC`), and negative-pixel denominators (`AUC`), breaking parity with the human ceiling and centre-bias baselines.
- **Resizing rule for `DeepGaze IIE`:** Wrap `DeepGazeIIE` in `pysaliency.FixedStimulusSizeModel(size=1024, parent_model=...)` (`pysaliency/models.py:884-927`):
  1. Downscale each `1080 × 1920` RGB stimulus isotropically so the longer side equals `1024` pixels — yielding **`576 × 1024`** (scale factor `1024 / 1920 = 8 / 15`) via `scipy.ndimage.zoom(stimulus, [factor, factor, 1.0], order=1, mode='nearest')` (`models.py:897-903`).
  2. Rescale the input `centerbias_mit1003.npy` template to `(576, 1024)` using `scipy.ndimage.zoom(..., order=0, mode='nearest')` and renormalize via `cb -= logsumexp(cb)` (`DeepGaze/README.md:118-122`).
  3. Run `DeepGazeIIE` on the `(576, 1024)` input to obtain a `(576, 1024)` normalized `log_density` map.
  4. Upsample the predicted `log_density` back to `(1080, 1920)` via `scipy.ndimage.zoom(..., [1080/576, 1920/1024], order=1, mode='nearest')` and renormalize via `log_density -= logsumexp(log_density)` (`models.py:909-916`).
  - *Justification:* `DeepGaze/README.md:191` states that all DeepGaze models prior to DeepGaze MSDB were trained on MIT1003 with images *"mostly 1024 pixel in the longer side"*, and `DeepGazeIIE` uses fixed pixel-space spatial constants (`downsample=2`, `readout_factor=16`, `Finalizer(sigma=8.0)`, `deepgaze2e.py:118, 126-127`). Passing native `1080 × 1920` images directly would shrink the model's effective receptive field and smoothing kernel by `1024 / 1920 ≈ 0.53×` relative to training. `FixedStimulusSizeModel(size=1024, ...)` is `pysaliency`'s built-in solution, preserves the `16:9` aspect ratio without distortion, and returns a properly normalized `(1080, 1920)` `log_density`.

### 3.2 DeepGaze IIE Model Specification
- **Implementation:** `pysaliency.external_models.deepgaze.DeepGazeIIE` (`pysaliency/external_models/deepgaze.py:54-70`), which calls `torch.hub.load('matthias-k/DeepGaze', 'DeepGazeIIE', pretrained=True)` (`deepgaze.py:67`), loads checkpoint `v1.0.0/deepgaze2e.pth` (`DeepGaze/deepgaze_pytorch/deepgaze2e.py:144-145`), and runs strictly with `pretrained=True` and **no training or tuning**.
- **Verified Architecture (`deepgaze2e.py:22-63, 133-145`):** Uniform `logsumexp` mixture (`modules.py:332-343`) over 4 backbones × 30 readout components (`3` instances × `10` CV folds per backbone):
  1. `RGBShapeNetC` (`resnet50_trained_on_SIN_and_IN_then_finetuned_on_IN`, `features/shapenet.py:21, 81-86`),
  2. `RGBEfficientNetB5` (`efficientnet-b5`, `features/efficientnet.py:15-20`),
  3. `RGBDenseNet201` (`densenet201`, `features/densenet.py:12-17`),
  4. `RGBResNext50` (`resnext50_32x4d`, `features/resnext.py:12-17`).
- **Model Centre-Bias Input:** Pass `centerbias_mit1003.npy` (downloaded from `github.com/matthias-k/DeepGaze/releases/download/v1.0.0/centerbias_mit1003.npy`, `DeepGaze/README.md:116`) rescaled per Section 3.1, matching how `DeepGazeIIE` was trained.

---

## 4. Evaluation Design, Held-Out Observer Alignment, and Metrics

### 4.1 Identical Held-Out Observer Scoring Rule
To guarantee that **DeepGaze IIE**, **all baselines**, and the **leave-one-observer-out human ceiling** are scored against the **exact same fixation targets and weights**:
1. For each sampled image $k \in \{1, \dots, 200\}$, let $O_k$ be the set of subjects (`fixations.subject`) with $\ge 1$ valid fixation on image $k$ (expected $|O_k| = 18$). Any subject with $0$ fixations on image $k$ is excluded from $O_k$ for all models and the human ceiling alike.
2. For each held-out observer $j \in O_k$, define $F_{k,j}$ as the array of integer fixation coordinates `(x_int, y_int)` (`pysaliency/datasets/fixations.py:273-280`) from subject $j$ on image $k$.
3. For every model/baseline $m$ (producing a single `(1080, 1920)` map $S_m(k)$) and for the leave-one-observer-out human map $H_{k,-j}$ (built from $O_k \setminus \{j\}$ on image $k$), compute the metric against $F_{k,j}$ and average equally over observers $j \in O_k$ to obtain one image-level score:
   $$\text{Score}_m(k) = \frac{1}{|O_k|} \sum_{j \in O_k} \text{Metric}\!\left(S_m(k),\, F_{k,j}\right)$$
   $$\text{Score}_{\text{Human}}(k) = \frac{1}{|O_k|} \sum_{j \in O_k} \text{Metric}\!\left(H_{k,-j},\, F_{k,j}\right)$$
4. **Aggregation:**
   - **Confirmatory overall score ($N = 200$):** Equal-weighted mean of $\text{Score}_m(k)$ across all 200 sampled images (since every category has $n = 10$, image-equal and category-equal averages are identical).
   - **Exploratory per-category score ($n = 10$):** Equal-weighted mean of $\text{Score}_m(k)$ across the 10 sampled images in each category $c \in \{0, \dots, 19\}$. Because $n = 10$ per category has low statistical power, **all per-category results are explicitly designated as exploratory**.

### 4.2 How Each Metric's Input Map Is Built
Every prediction map $S$ has shape `(1080, 1920)` (`float64`):
- **DeepGaze IIE prediction map:** Convert predicted `log_density` to linear probability density $S(x, y) = \exp(\log p(x, y))$ (`DensitySaliencyMapModel`, `pysaliency/saliency_map_models.py:1079-1086`, matching `DeepGaze/deepgaze_pytorch/metrics.py:40`).
- **CAT2000 Centre-Bias prediction map:** Convert `BaselineModel.log_density(stimulus)` to linear density $S(x, y) = \exp(\log p_{\text{CB-CAT}}(x, y))$ via `DensitySaliencyMapModel`.
- **MIT1003 Centre-Bias prediction map:** Rescale `centerbias_mit1003.npy` (`1024 × 1024`) to `(1080, 1920)` via `scipy.ndimage.zoom(..., order=0, mode='nearest')`, normalize $\text{cb} \leftarrow \text{cb} - \operatorname{logsumexp}(\text{cb})$ (`DeepGaze/README.md:120-122`), and convert to linear density $S(x, y) = \exp(\text{cb}(x, y))$.
- **Spectral Residual prediction map:** Continuous non-negative saliency map $S_{\text{SR}}(x, y) \ge 0$ at `(1080, 1920)` defined in Section 5.2.
- **Leave-one-observer-out human ceiling map $H_{k,-j}$:** Place all fixations on image $k$ from subjects $O_k \setminus \{j\}$ onto a `(1080, 1920)` zero array preserving fixation multiplicity (`pysaliency.numba_utils.fill_fixation_map`, `numba_utils.py:11-27`), convolve with a 2D Gaussian filter `scipy.ndimage.gaussian_filter(map, sigma=sigma_px, mode='reflect')` using the fixed bandwidth `sigma_px` selected in Section 6, and normalize $H_{k,-j} \leftarrow H_{k,-j} / \sum H_{k,-j}$.

### 4.3 Metrics (`pysaliency` Definitions)
1. **Primary Metric — NSS (Normalized Scanpath Saliency):**
   - Computed via `pysaliency.metrics.NSS(S, xs, ys)` (`pysaliency/metrics.py:38-52`):
     $$\text{NSS}(S, F_{k,j}) = \frac{1}{|F_{k,j}|} \sum_{(x, y) \in F_{k,j}} \frac{S(y, x) - \mu_S}{\sigma_S}$$
     where $\mu_S, \sigma_S$ are the pixel mean and standard deviation of the `(1080, 1920)` map $S$.
   - *Why primary:* Requires no target-side smoothing hyperparameter, evaluates linear density directly at fixation coordinates, and penalizes diffuse spread across non-fixated pixels.
2. **Secondary Metric — CC (Pearson Correlation Coefficient):**
   - Computed via `pysaliency.metrics.CC(S, T_{k,j})` (`pysaliency/metrics.py:55-72`), which z-scores both $S$ and the target map $T_{k,j}$ and computes Pearson's $r$ (`np.corrcoef`).
   - **Target map $T_{k,j}$ construction:** Built from held-out observer $j$'s fixations $F_{k,j}$ by placing $(x_{\text{int}}, y_{\text{int}}) \in F_{k,j}$ onto a `(1080, 1920)` zero array (`fill_fixation_map`), smoothing with the **same** `scipy.ndimage.gaussian_filter(..., sigma=sigma_px, mode='reflect')` bandwidth selected in Section 6, and normalizing to sum to `1`. Using identical $T_{k,j}$ across DeepGaze IIE, all baselines, and $H_{k,-j}$ ensures exact comparability.
   - *Interpretation note:* Evaluating CC against a single held-out observer's sparse target map $T_{k,j}$ (~18 fixations) preserves exact fairness with the human ceiling $H_{k,-j}$, but yields lower absolute CC values than published pooled-observer CAT2000 benchmark scores.
3. **Secondary Metric — AUC (Area Under the ROC Curve):**
   - Computed using `pysaliency`'s default `SaliencyMapModel.AUC` convention (`nonfixations='uniform'`, `thresholds='all'`; `saliency_map_models.py:420-439`, `numba_utils.py:56-74`): positives are $S[y_{\text{int}}, x_{\text{int}}]$ for $(x, y) \in F_{k,j}$ and negatives are `S.flatten()` (all `1080 × 1920` pixels), integrated via `general_roc_numba(positives, negatives, judd=0)`. *(Note: `AUC` is invariant to strictly monotonic transforms such as $\exp$; the same linear map $S$ is passed for consistency.)*

---

## 5. Baselines

1. **Primary Spatial Baseline (Mandatory) — Out-of-Sample CAT2000 Centre Bias (`CB-CAT2000`):**
   - Fitted strictly on the **1,800 non-sampled CAT2000 train images** and their fixations using `pysaliency.baseline_utils.BaselineModel(non_sampled_stimuli, non_sampled_fixations, bandwidth=bw_cb, eps=1e-3, keep_aspect=False)` (`baseline_utils.py:643-726`).
   - `bw_cb` is chosen by the cross-validation rule in Section 6 using only the 1,800 non-sampled images; `eps=1e-3` matches `DeepGaze/deepgaze_pytorch/custom_data.py:54`.
2. **Secondary Spatial Baseline (Mandatory Report) — MIT1003 Centre Bias (`CB-MIT1003`):**
   - `centerbias_mit1003.npy` (`github.com/matthias-k/DeepGaze/releases/download/v1.0.0/centerbias_mit1003.npy`), rescaled to `(1080, 1920)` and log-normalized per Section 4.2. Reporting both `CB-CAT2000` (dataset-matched) and `CB-MIT1003` (model-input prior) separates dataset spatial bias mismatch from image-content gains.
3. **Sole Low-Level Saliency Baseline — Spectral Residual (Hou & Zhang, CVPR 2007):**
   - No other low-level or MATLAB/Octave saliency model (`GBVS`, `IttiKoch`, `AIM`, etc.) will be run.
   - Deterministic pure-Python/NumPy/SciPy implementation wrapped as a `pysaliency.SaliencyMapModel` (`saliency_map_models.py:242-292`):
     1. Convert `(1080, 1920, 3)` RGB stimulus to grayscale luminance $I = 0.299 R + 0.587 G + 0.114 B$.
     2. Resize bilinearly (`order=1`) to `64 × 64` (Hou & Zhang, 2007 canonical scale).
     3. Compute 2D FFT $F = \mathcal{F}(I_{64})$, log amplitude $L = \log(|F| + 10^{-8})$, and phase $P = \arg(F)$.
     4. Subtract local $3 \times 3$ uniform average filter (`scipy.ndimage.uniform_filter(L, size=3)`): $R = L - L_{\text{avg}}$.
     5. Reconstruct $M_{64} = \left|\mathcal{F}^{-1}\{\exp(R + i P)\}\right|^2$ and smooth with 2D Gaussian $\sigma = 2.5$ pixels at `64 × 64` scale (`scipy.ndimage.gaussian_filter`, `mode='reflect'`, matching Hou & Zhang's `8`-px width / OpenCV default scale).
     6. Upsample $M_{64}$ bilinearly (`scipy.ndimage.zoom`, `order=1`, `mode='nearest'`) to `(1080, 1920)` and clip negative values at `0.0`.

---

## 6. Rule for Choosing Smoothing Bandwidths (Non-Sampled Images Only)

One unified cross-validation principle governs **both** smoothing bandwidths, using **only the 1,800 non-sampled CAT2000 train images** (zero overlap with the 200 evaluation images): **maximize mean held-out log-likelihood** via bounded scalar optimization (`scipy.optimize.minimize_scalar(..., method='bounded', options={'xatol': 0.02})` in $\log_{10}$ space, matching `DeepGaze/deepgaze_pytorch/custom_data.py:83-101`):

1. **CAT2000 Centre-Bias Bandwidth (`bw_cb`, normalized image-fraction units):**
   - Applied directly via `fit_centerbias(non_sampled_stimuli, non_sampled_fixations, bandwidth=None, crossvalidated=False, eps=1e-3, bandwidth_bounds=(0.005, 0.3))` (`DeepGaze/deepgaze_pytorch/custom_data.py:54-106`), which uses `ScikitLearnImageCrossValidationGenerator(..., leave_out_size=1)` and `CrossvalMultipleRegularizations` (`pysaliency/baseline_utils.py:85-130, 372-430`) to maximize **leave-one-image-out** cross-validated log-likelihood across the 1,800 non-sampled images.
2. **Within-Image Fixation-Map Gaussian Bandwidth (`sigma_px`, pixels on `1080 × 1920`):**
   - Used for the leave-one-observer-out human map $H_{k,-j}$ and the `CC` target map $T_{k,j}$.
   - **Compute-budgeted tuning subset (`N_tune = 200`, `seed = 43`):** Draw a fixed stratified tuning subset of **200 non-sampled images** (10 images per category from the 1,800 non-sampled pool, sorted identically to Section 2.2, using `numpy.random.default_rng(43)`), strictly maintaining zero overlap with the 200 evaluation images.
   - **Exact fast evaluation (linear decomposition + GPU separable 1D convolution):** Chosen on the 200 non-sampled tuning images to maximize mean **leave-one-observer-out** cross-validated log-likelihood across `(image, subject)` pairs (mirroring `ScikitLearnImageSubjectCrossValidationGenerator`, `baseline_utils.py:132-157`): for candidate $\sigma_{\text{px}}$ in `[5.0, 150.0]` px (searched over $\log_{10}\sigma_{\text{px}} \in [\log_{10} 5, \log_{10} 150]$, `xatol=0.02`), compute per-observer blurred maps $B_{k,j} = G_{\sigma_{\text{px}}} * F_{k,j}$ and $B_{k,\text{all}} = \sum_{m \in O_k} B_{k,m}$ via **GPU separable 1D Gaussian convolution** on the RTX 3050 (matching `scipy.ndimage.gaussian_filter(..., sigma=sigma_px, mode='reflect')`), obtain each leave-one-observer-out smoothed map by exact linear subtraction $B_{k,-j} = B_{k,\text{all}} - B_{k,j}$ and normalizing to sum to 1, mix with uniform regularization `eps = 1e-3` ($p = (1 - \epsilon) p_{\text{KDE}} + \epsilon / (1080 \times 1920)$, `baseline_utils.py:469-471`), and evaluate mean log-likelihood at the held-out observer's fixations averaged equally over observers per image and over the 200 non-sampled tuning images.
   - The resulting fixed scalar `sigma_px` is frozen before touching the 200 evaluation images.

---

## 7. Quantitative Negative-Result Criteria & Bootstrap Specification

### 7.1 Bootstrap Confidence Interval Protocol
- **Resampling unit:** Paired images (`N = 200` overall; `n = 10` per category for exploratory per-category intervals).
- **Overall confirmatory bootstrap (`N = 200`):** Stratified bootstrap resampling `10` images with replacement independently within each of the `20` categories per replicate (`200` images per replicate), preserving category balance.
- **Exploratory per-category bootstrap (`n = 10`):** Nonparametric bootstrap resampling `10` images with replacement within that category.
- **Number of resamples ($B$):** **`10,000`** replicates.
- **Bootstrap seed:** **`42`** (`numpy.random.default_rng(42)`).
- **Interval definition:** **95% percentile bootstrap confidence interval** ($[q_{0.025},\, q_{0.975}]$ of the $10{,}000$ replicate means).

### 7.2 Pre-Specified Negative-Result Criteria (Confirmatory Overall Analysis)
Any of the following outcomes on the `N = 200` evaluation sample constitutes a **negative result**:

1. **Failure to beat CAT2000 centre bias (NSS):**  
   $$\Delta\text{NSS}_{\text{CB-CAT}} = \text{NSS}_{\text{DeepGaze IIE}} - \text{NSS}_{\text{CB-CAT2000}} \le 0.00 \quad \text{or} \quad \text{CI}_{95\%,\text{lower}}(\Delta\text{NSS}_{\text{CB-CAT}}) \le 0.00$$
2. **Failure to beat MIT1003 input centre bias (NSS):**  
   $$\Delta\text{NSS}_{\text{CB-MIT}} = \text{NSS}_{\text{DeepGaze IIE}} - \text{NSS}_{\text{CB-MIT1003}} \le 0.00 \quad \text{or} \quad \text{CI}_{95\%,\text{lower}}(\Delta\text{NSS}_{\text{CB-MIT}}) \le 0.00$$
3. **Failure to beat Spectral Residual low-level baseline (NSS):**  
   $$\Delta\text{NSS}_{\text{SR}} = \text{NSS}_{\text{DeepGaze IIE}} - \text{NSS}_{\text{Spectral Residual}} \le 0.00 \quad \text{or} \quad \text{CI}_{95\%,\text{lower}}(\Delta\text{NSS}_{\text{SR}}) \le 0.00$$
4. **Majority-unexplained human headroom (NSS headroom ratio $< 0.50$):**  
   Define explainable human headroom above the CAT2000 centre bias as $\text{Headroom}_{\text{NSS}} = \text{NSS}_{\text{Human}} - \text{NSS}_{\text{CB-CAT2000}}$ and the fraction captured by DeepGaze IIE as:
   $$\rho_{\text{NSS}} = \frac{\text{NSS}_{\text{DeepGaze IIE}} - \text{NSS}_{\text{CB-CAT2000}}}{\text{NSS}_{\text{Human}} - \text{NSS}_{\text{CB-CAT2000}}}$$
   When $\text{CI}_{95\%,\text{lower}}(\text{Headroom}_{\text{NSS}}) > 0.00$, a negative result occurs if:
   $$\rho_{\text{NSS}} < 0.50 \quad \text{or} \quad \text{CI}_{95\%,\text{lower}}(\rho_{\text{NSS}}) < 0.50$$
   *(Failing to reliably capture at least 50% of explainable human headroom, matching Criteria 1–3. Justification for $0.50$ threshold: Replaces the unmotivated $25\%$ placeholder with the $50\%$ majority threshold—if DeepGaze IIE fails to reliably capture at least half of the explainable human gaze consistency above the dataset's spatial centre bias, the majority of human-specific attentional signal remains unexplained.)*
5. **AUC-only divergence without NSS and CC gain:**  
   $$\text{CI}_{95\%,\text{lower}}(\Delta\text{AUC}_{\text{CB-CAT}}) > 0.00 \quad \text{while both} \quad \text{CI}_{95\%,\text{lower}}(\Delta\text{NSS}_{\text{CB-CAT}}) \le 0.00 \;\text{and}\; \text{CI}_{95\%,\text{lower}}(\Delta\text{CC}_{\text{CB-CAT}}) \le 0.00$$

*(Exploratory per-category reporting: Criteria 1–5 will also be computed per category at $n = 10$ with $10{,}000$-resample 95% bootstrap CIs and reported strictly as **exploratory** indicators of category-level failure modes, alongside whether $\text{CI}_{95\%,\text{lower}}(\text{Headroom}_{\text{NSS}}) > 0.00$ in each category.)*

---

## 8. Overlap / Data Leakage Audit: DeepGaze IIE & Centre Bias vs. CAT2000

- **DeepGaze IIE readout & ensemble (`v1.0.0/deepgaze2e.pth`):**
  - `DeepGaze/README.md:191` states all DeepGaze models prior to DeepGaze MSDB were trained on **MIT1003** (`1024`-px longer side, `35` px/dva). In contrast, CAT2000 only appears in the repository inside `DeepGazeMSDB` (`MSDBDataset.CAT2000 = 1`, `deepgaze_pytorch/deepgazemsdb.py:39`, `README.md:52`, ICCV 2025).
  - Linardos et al. (ICCV 2021, arXiv:2105.12441, cited in `deepgaze2e.py:137`) pretrains backbones' readout heads on SALICON and fine-tunes on 10 MIT1003 cross-validation folds (matching `components=3 * 10` in `deepgaze2e.py:140-141`), treating CAT2000 as an out-of-domain test set.
  - **`[UNVERIFIED]`:** The `DeepGaze` repository does not contain the training script/config that produced `v1.0.0/deepgaze2e.pth`, so binary checkpoint provenance cannot be verified solely from repo source files.
- **MIT1003 Centre Bias (`centerbias_mit1003.npy`):**
  - `DeepGaze/README.md:115-116` confirms `centerbias_mit1003.npy` is a `1024 × 1024` log-density derived from **MIT1003**, not CAT2000.
  - **`[UNVERIFIED]`:** Exact KDE bandwidth, `eps`, and fold subset used to generate `v1.0.0/centerbias_mit1003.npy`.
- **CAT2000 Centre Bias (`CB-CAT2000`):**
  - Fitted exclusively on the 1,800 non-sampled CAT2000 train images, guaranteeing zero leakage with the 200 sampled evaluation images.
- **Upstream Backbone & Stimulus Image Overlap:**
  - Verified in `DeepGaze/deepgaze_pytorch/features/`: `RGBShapeNetC` was trained on Stylized-ImageNet + ImageNet and fine-tuned on ImageNet (`shapenet.py:21, 84`); `RGBEfficientNetB5` (`efficientnet.py:18`), `RGBDenseNet201` (`densenet.py:15`), and `RGBResNext50` (`resnext.py:15`) use ImageNet-pretrained weights. None use eye-fixation supervision.
  - **`[UNVERIFIED]`:** Whether any raw stimulus images in the 200 sampled CAT2000 images duplicate images in ImageNet, MS COCO (SALICON), or MIT1003 (must be checked via image hashing once CAT2000 is downloaded).

---

## 9. Remaining `[UNVERIFIED]` Items (Cannot Be Resolved From Source/Docs Alone)

Only items requiring access to the `trainSet.zip` archive, binary `.pth`/`.npy` release artifacts, or local MATLAB/Octave execution remain marked **`[UNVERIFIED]`**:

1. **`cat2000.py` MATLAB/Octave extraction:** Whether MATLAB or GNU Octave is installed locally and can run `scripts/load_cat2000.m` on `trainSet/allFixData.mat` (`cat2000.py:338`; `tests/test_external_datasets.py:125` skips Octave).
2. **CAT2000 archive contents:** Exact 20 subdirectory string names in `trainSet/Stimuli`, per-category gray-border padding geometry, and exact `pixels_per_dva` metadata (`cat2000.py` discovers folders dynamically and does not store DVA metadata).
3. **DeepGaze `v1.0.0` binary release provenance:** Exact training script parameters for `v1.0.0/deepgaze2e.pth` and exact KDE parameters for `v1.0.0/centerbias_mit1003.npy` (not committed as scripts in `matthias-k/DeepGaze`).
4. **Cross-dataset image overlap:** Whether exact/near-duplicate stimulus images exist between the 200 sampled CAT2000 images and ImageNet, SALICON (MS COCO), or MIT1003.
