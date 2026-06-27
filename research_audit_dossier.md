# LittleLife — Independent Technical & Scientific Audit Dossier

**Project:** LittleLife — Satellite-based, one-week-ahead flood extent forecasting for Pakistan
**Artifact audited:** `littlelife-ml` repository (`D:\littlelife-final\littlelife-ml`), commit working tree at audit time
**Document type:** Research audit / evidence dossier for downstream academic writing (IEEE-style)
**Auditor role:** Senior research scientist, ML auditor, remote-sensing reviewer
**Audit date:** 2026-12-12

> **Purpose of this document.** This dossier is *not* the research paper. It is a verified evidence base that another researcher or AI writer can use to produce a defensible IEEE-format manuscript. Every quantitative claim is tied to a file, notebook cell, screenshot, or log. Where evidence is missing or contradictory it is explicitly labelled. No training or inference was executed during this audit.

---

## Evidence Legend

| Tag | Meaning |
|---|---|
| **[VERIFIED]** | Directly observed in source code, a saved artifact, a log, or a screenshot in the repository. |
| **[DERIVED]** | Arithmetically inferred from verified values; the derivation is shown. |
| **[USER-REPORTED]** | Asserted by the project owner/documentation but not directly re-derivable from code or outputs. |
| **[NOT VERIFIED]** | No source in the repository supports the statement, or the required artifact is absent. |
| **[CONFLICTING EVIDENCE]** | Two or more repository sources disagree; both are cited. |
| **[PROPOSED EXPERIMENT]** | Recommended new work required before a claim can be published. |

**Critical global finding — notebook outputs.** Every `.ipynb` in the repository was parsed programmatically. **All notebooks contain zero saved cell outputs** (0 `output_type` entries across all files). Therefore no metric printed inside a notebook is self-evidencing; quantitative evidence must come from the separate screenshots/logs discussed below. This alone prevents the notebooks from serving as experimental records.

---

## 1. Executive Summary

LittleLife is an engineering-complete, end-to-end flood-forecasting pipeline: Google Earth Engine (GEE) acquisition → 500 m weekly composites → 128×128 patching with QA/boundary filters → 4-week temporal tensors → ResNet-34 encoder + ConvLSTM bottleneck + U-Net decoder → pure Dice training → thresholded probability masks → polygonised outputs → API ingestion. The codebase is unusually well documented and includes an honest "source-of-truth vs documentation" section.

However, the **scientific evidence base is substantially weaker than the documentation claims**. The central findings are:

1. **Only two experiments are designated** in this audit: Architecture 3 (ResNet-18 baseline, 7 bands, BCE+Dice) and Architecture 4 (ResNet-34 production, 6 bands, pure Dice). The repository also contains Architecture 1 and Architecture 2 notebooks, but the owner states the study comprises the two experiments in notebooks 03 and 04; this dossier follows that framing while recording 01/02 as non-designated demonstrations.
2. **The two designated architecture notebooks are synthetic demonstrations, not experiments.** Both `03_resnet18_convlstm_unet.ipynb` and `04_resnet34_convlstm_unet_production.ipynb` instantiate datasets from `np.random.randn(...)` and `np.random.rand(...)` (cells 3 and 3 respectively). Their headline "benchmark" percentages are prose, not computed outputs. They cannot be cited as experimental evidence.
3. **The real training code is `04_train_v2.ipynb`.** It specifies 30 epochs, batch 16, Adam, LR 1e-4, `ReduceLROnPlateau(factor=0.5, patience=2, mode="max")` on validation IoU, pure Dice, AMP, and `DataParallel`. Its markdown says "10 epochs" while its config says 30 — an internal contradiction.
4. **The shipped file is a best-validation checkpoint whose metadata records epoch 7**, with `best_val_iou = 0.758819174861908`. The project owner reports training ran to **30 epochs**. These are consistent: `04_train_v2.ipynb` exports `best.pt`, so the `epoch` field is the epoch at which the best validation IoU was written, not the total number of epochs trained. Total model size is **30,952,333 parameters**; the "21.8M" repeated in slide decks is the ResNet-34 *backbone* only. [VERIFIED checkpoint metadata; USER-REPORTED 30-epoch run]
5. **The primary 2022 holdout metrics are supported only by a screenshot, not by a saved metrics file.** `docs/reports/ResNet34-Test-Results.jpg` shows 19,964 samples (year 2022), Precision 0.6736, Recall **0.8406**, IoU 0.6384, 6,744 patches with flood. The baseline screenshot shows 0.5180 / 0.7420 / 0.4490 on the same 19,964 samples. `metrics.json` is referenced by both screenshots but **does not exist anywhere in the repository**.
6. **The README's headline table is a conflation of two different evaluations.** README reports production Recall 83.65% "2022 Mega-Flood Week 23". The 2022 screenshot recall is **84.06%**; 83.65% is exactly the **2026 operational W23 log** recall. README's F1 (74.62%) is reproducible only by combining 2022 precision (67.36%) with 2026 recall (83.65%). README's baseline row (76.12 / 61.20 / 52.80) does not match either the baseline screenshot (74.20 / 51.80 / 44.90) or the benchmark report. [CONFLICTING EVIDENCE]
7. **The 2026 evaluation is not the model's trained forecast week.** Standard training labels the 4-week input window with the label stored in the *last* input file, which GEE places two weeks ahead (a one-week gap after the observation window). For inputs W19–W22 the trained target is **W24**. `evaluate.py` and the W23 notebook instead score **W23** (2026-09-02 → 2026-09-09). The 2026 result is therefore an *operational smoke test with a one-week timing mismatch*, not a clean generalization test. [VERIFIED]
8. **The labels are algorithmically derived from Sentinel-1 VV (the same sensor family used as an input) plus JRC monthly water**, not independent ground truth. [VERIFIED]
9. **The ROC/PR curves and their AUCs are not real measurements and are excluded from this audit.** `notebooks/analysis/generate_training_graphs.ipynb`, cell 11, explicitly generates *"realistic parametric ROC & PR curves matching exact evaluation coordinates"*; cell 9 also hard-codes a 2×2 confusion matrix. The reported ROC-AUC / PR-AUC therefore have no empirical source and must not be used. The loss/metric-progression curves are reconstructions (`epochs = np.arange(1,31)`); they may reflect real logged values supplied by the owner, but no raw log is archived. [ROC/PR = VERIFIED fabricated and excluded]
10. **The baseline-versus-V2 comparison is not controlled** and cannot support a causal claim that "ResNet-34 + pure Dice caused the improvement". At least seven factors differ (encoder depth, ConvLSTM width, loss, rainfall product, soil-moisture removal, boundary threshold, decoder width), and the baseline's data export is not in the repository.

**Bottom line.** The implementation and pipeline are real and largely reproducible *given the missing data*, and the 2022 baseline/V2 Precision-Recall-IoU results are real experimental outputs (currently evidenced by terminal screenshots). The *research claims* are not yet publishable. The strongest defensible contributions are (a) a reproducible GEE→tensor flood-forecasting pipeline for Pakistan and (b) a documented 2022 holdout result of P 67.36 / R 84.06 / IoU 63.84 on 19,964 samples, provided the metrics are regenerated and archived. Claims of architectural causality, independent ground truth, ROC-AUC, and 2026 generalization must be removed or downgraded.

---

## 2. Repository Inventory

### 2.1 Top-level structure

```
littlelife-ml/
├── README.md
├── requirements.txt, pyproject.toml, .gitattributes, .gitignore
├── configs/            band_stats.json, patch_geo_index.json, last_processed_s1_date.json
├── data/raw/           week_0.tif … week_3.tif (2026 W19–W22) + gt_w23.tif
├── data/processed/     inference_data.npz, predictions_masks.npz, predictions.json
├── docs/               guide, ingestion guide, reports, presentations, diagrams
├── gee/                01_gee_full_export.js, 01a_gee_recent_update_export.js, visualizer
├── models/             final_model_v2.pkl (Git LFS)
├── notebooks/
│   ├── architectures/  01–04
│   ├── analysis/       convert_checkpoint.ipynb, generate_training_graphs.ipynb
│   └── training/       02, 02a×2, 03, 04, 05, 05a
└── src/                config, model, preprocess, predict, evaluate, trigger, upload
```

### 2.2 Role and evidence content of each relevant file

| File | Role | Research evidence | Status |
|---|---|---|---|
| `README.md` | Project overview, metrics table, quickstart | Documents baseline & production metrics | Claims partly contradicted (see §16/18) |
| `src/config.py` | Paths, thresholds (`INFERENCE_THRESHOLD=0.5`), API config, `MODEL_VERSION="convlstm-unet-v3"` | Operational constants | [VERIFIED] |
| `src/model.py` | Model class + **undefined** `MODEL_CONFIG`, `ckpt`, `DEVICE`; **no imports** | Not runnable; a fragment | [VERIFIED] |
| `src/preprocess.py` | Operational GEE download → patches → `inference_data.npz` | Re-implements 6-band pipeline; hardcodes `ee.Initialize(project='fyp-flood-model')` | [VERIFIED] |
| `src/predict.py` | Full runnable architecture, checkpoint load, sigmoid+0.5, polygonisation | Execution source of truth for inference | [VERIFIED] |
| `src/evaluate.py` | Pixel metric vs GEE GT; dates hardcoded 2026-09-02→09 | Produced the 2026 metrics in `historical_w23.log` | [VERIFIED] |
| `src/trigger.py` | One-shot change detector (README says "polls") | Operational | [VERIFIED] |
| `src/upload.py` | Batched API ingestion | Operational; 48 h validity, not 7 days | [VERIFIED] |
| `gee/01_gee_full_export.js` | Full 2016–2026 export, 11 bands, label generation | The data-engineering truth | [VERIFIED] |
| `gee/01a_gee_recent_update_export.js` | Incremental 2026 export | Same composite logic | [VERIFIED] |
| `notebooks/training/02_preprocess_v2.ipynb` | Historical sharding, split, normalization | Split + feature order + label rule | [VERIFIED] |
| `notebooks/training/04_train_v2.ipynb` | **Real** V2 training script | Hyperparameters, architecture, checkpointing | [VERIFIED] |
| `notebooks/training/05_test_v2.ipynb` | **Real** 2022 test evaluation | Metric code; no saved outputs | [VERIFIED code, NOT VERIFIED outputs] |
| `notebooks/training/02a_preprocess_test_w23.ipynb` | Builds W19–W22 → W23 test set | Explicit W23 label choice | [VERIFIED] |
| `notebooks/training/02a_preprocess_recent_weeks.ipynb` | Recent 2026 weeks variant | Operational preprocessing variant | [VERIFIED] |
| `notebooks/training/05a_test_w23_recent.ipynb` | W23 inference | Operational W23 run | [VERIFIED] |
| `notebooks/training/03_migrate_to_kaggle_v2.ipynb` | Kaggle shard upload | Engineering | [VERIFIED] |
| `notebooks/architectures/01_standard_2d_unet.ipynb` | Architecture demo | **Synthetic random data** | [VERIFIED synthetic] |
| `notebooks/architectures/02_vanilla_cnn_convlstm.ipynb` | Architecture demo | **Synthetic random data** | [VERIFIED synthetic] |
| `notebooks/architectures/03_resnet18_convlstm_unet.ipynb` | Designated baseline demo | **Synthetic random data**; prose metrics | [VERIFIED synthetic] |
| `notebooks/architectures/04_resnet34_convlstm_unet_production.ipynb` | Designated production demo | **Synthetic random data**; prose metrics | [VERIFIED synthetic] |
| `notebooks/analysis/convert_checkpoint.ipynb` | `best.pt` → `final_model_v2.pkl` | Packaging | [VERIFIED] |
| `notebooks/analysis/generate_training_graphs.ipynb` | Report figures | ROC/PR **fabricated**; other figures reconstructed | ROC/PR [VERIFIED fabricated]; curves [NOT VERIFIED raw log] |
| `models/final_model_v2.pkl` | Shipped weights | best checkpoint (epoch-7 metadata); 30.95M params; LFS | [VERIFIED] |
| `configs/band_stats.json` | Training normalization stats | 6 means/stds | [VERIFIED values, provenance unlogged] |
| `configs/patch_geo_index.json` | 644 patch bounds + CRS | Geo-referencing | [VERIFIED] |
| `docs/reports/historical_w23.log` | 2026 W23 run log | 185 patches + full metrics | [VERIFIED] |
| `docs/reports/ResNet34-Test-Results.jpg` | 2022 test output screenshot | P/R/IoU, 19,964 samples | [VERIFIED as screenshot] |
| `docs/reports/ResNet18-Test-Results.jpg` | 2022 baseline screenshot | P/R/IoU, 19,964 samples | [VERIFIED as screenshot] |
| `docs/reports/Flood_Forecasting_Technical_Report.docx` | Technical report | 30-epoch narrative | 30 epochs [USER-REPORTED]; figures unarchived |
| `docs/LittleLife_ML_End_to_End_Guide.md` | 2,599-line engineering guide | Honest discrepancy table | High-value secondary evidence |
| `docs/reports/ML_PIPELINE_PRESENTATION.md` | Slide-style summary | Repeats benchmark table | [CONFLICTING EVIDENCE] |
| `docs/reports/report_graphs/*.png` + `.zip` | Figures 1–4 | Generated synthetically | [NOT VERIFIED] |

### 2.3 Git state

- `git lfs ls-files` → `models/final_model_v2.pkl` is LFS-tracked. [VERIFIED]
- `kaggle.json` is present in the working directory but **never committed** (`git log --all -- kaggle.json` empty) and is `.gitignore`d. No credential exposure in Git history was found. [VERIFIED]
- No `metrics.json`, `manifest.json`, or `dataset-metadata.json` exists anywhere in the repository. [VERIFIED]
- `data/raw/*.tif`, `data/processed/*.npz`, and `predictions.json` are untracked local artifacts (ignored by Git); the public repository does not contain them. [VERIFIED]

---

## 3. Project Background

- **Domain:** deep learning for remote sensing; spatiotemporal flood-extent forecasting; disaster management.
- **Objective (as implemented):** from four consecutive weekly multi-band composites (T=4), predict a binary flood mask for a future week over Pakistan at 500 m resolution.
- **Region:** Pakistan, using the `USDOS/LSIB_SIMPLE/2017` country polygon simplified at 1,000 m (`gee/01_gee_full_export.js` §2). [VERIFIED]
- **Study products:** Sentinel-1 GRD (VV, VH), CHIRPS daily rainfall, SRTM elevation, SRTM slope, ESA WorldCover v200, JRC Global Surface Water v1.4. [VERIFIED]
- **Training period:** 2016–2021 and 2024–2025; validation 2023; test 2022; 2026 excluded from training and used operationally. [VERIFIED `02_preprocess_v2.ipynb` cell 4]
- **Primary event:** 2022 Pakistan monsoon mega-flood. **Secondary/operational event:** 2026 week 23 (W23), evaluated separately. [VERIFIED]
- **Deliverable target:** IEEE-style manuscript. This dossier supplies the verifiable substrate; it does not write the paper.

---

## 4. Research Problem

**Operational problem.** Pakistan's monsoon floods require early warning at a lead time of roughly one week, at national scale, in a data-scarce and cloud-covered region. Optical satellites fail under monsoon cloud; SAR penetrates cloud but is noisy and has variable revisit; rainfall products are coarse; ground gauges are sparse. A practical system must fuse heterogeneous rasters, respect class imbalance (flood is a small minority class), and produce spatially coherent masks.

**Technical problem.** Predict a binary flood map $\hat{Y}_{t+\Delta}\in\{0,1\}^{128\times128}$ from an input tensor $X\in\mathbb{R}^{4\times6\times128\times128}$, where $\Delta$ is the forecast horizon encoded in the labels.

**Scientific gap targeted by the project.** Application of a deep spatiotemporal encoder–decoder (ResNet + ConvLSTM + U-Net) to *national-scale, multi-year, SAR+rainfall+terrain* flood forecasting in Pakistan, with a temporal (whole-year) holdout and an attempt to address the "whole country turns red" over-prediction failure via loss re-design.

**Important framing caveat.** The architecture is an assembly of established components (ResNet-34, ConvLSTM, U-Net, Dice). It is **not** a novel architecture. The defensible contribution is systems/application/empirical, not architectural invention. [VERIFIED by inspection of components]

---

## 5. Data Acquisition and Sources

All acquisition is implemented in `gee/01_gee_full_export.js` (full history) and `gee/01a_gee_recent_update_export.js` (incremental). The operational Python port is `src/preprocess.py`. [VERIFIED]

### 5.1 Implemented sources (V2)

| Band (index) | Product / GEE asset | Provider | Native resolution | Exported resolution | Units / encoding | Role |
|---|---|---|---|---|---|---|
| VV (0) | `COPERNICUS/S1_GRD`, IW, VV+VH required | ESA / Copernicus | ~10 m | 500 m | dB → $(dB+25)/25$, clamp 0–1 | SAR backscatter (open water dark) |
| VH (1) | same collection | ESA / Copernicus | ~10 m | 500 m | dB → $(dB+30)/25$, clamp 0–1 | Cross-pol; flooded vegetation/rough water |
| Rainfall (2) | `UCSB-CHG/CHIRPS/DAILY` | UCSB-CHG | ~5.5 km | 500 m | weekly sum mm / 200, clamp 0–1 | Precipitation trigger |
| Elevation (3) | `USGS/SRTMGL1_003` | NASA/USGS | 30 m | 500 m | m / 8611, clamp 0–1 | Runoff accumulation |
| Slope (4) | `ee.Terrain.slope(SRTM)` | derived | 30 m | 500 m | degrees / 60, clamp 0–1 | Drainage / label filtering |
| LandCover (5) | `ESA/WorldCover/v200` (`Map`) | ESA | 10 m | 500 m | $(\text{class}-10)/90$, clamp 0–1 | Permeability / surface type |

**Non-input bands stored in each 11-band GeoTIFF**

| Band (index) | Meaning |
|---|---|
| FloodLabel_1w (6) | Future binary flood label (not a model input) |
| QA_SAR (7) | Sentinel-1 availability flag |
| QA_Rain (8) | CHIRPS availability flag |
| QA_Label (9) | Label availability flag |
| QA_InPakistan (10) | Country mask (1 inside, 0 outside) |

**V2 data-source changes versus baseline** (documented, but baseline export absent): SMAP soil moisture **dropped**; GPM IMERG rainfall **replaced by CHIRPS**; bands reduced 7→6; total bands 13→11. [VERIFIED in GEE header comments and `02_preprocess_v2.ipynb` cell 0]

### 5.2 Sentinel-1 processing (verified)

- Filter: `instrumentMode = IW`, both VV and VH present, bounded to export region, filtered to the 7-day window. [VERIFIED]
- Speckle: per-image 3×3 circular `focal_median` on VV and VH. [VERIFIED]
- Temporal composite: `median()` over the week; if collection empty, constant zero and `QA_SAR=0`. [VERIFIED]
- Normalization: VV `(x+25)/25`, VH `(x+30)/25`, clamp [0,1]. [VERIFIED]
- Missing data: `unmask(0)`; later all bands outside Pakistan set to `-9999`. [VERIFIED]

### 5.3 CHIRPS processing (verified)

- Weekly total: `chirps.sum()` over the 7-day window. [VERIFIED]
- Normalization: `total/200`, clamp [0,1]; 200 mm weekly cap. [VERIFIED]
- Missing: zero + `QA_Rain=0`. [VERIFIED]

### 5.4 Static layers (verified)

- Elevation: SRTM / 8611, clamp; unmask 0.
- Slope: `ee.Terrain.slope` / 60, clamp; unmask 0.
- LandCover: WorldCover `Map` minus 10, divided by 90, clamp; unmask 0.
- Permanent water: JRC `occurrence >= 80`.
- Country mask: constant 1 clipped to Pakistan polygon, unmask 0.

### 5.5 Export grid and tiling (verified)

- CRS: `EPSG:4326`; scale **500 m**; `region = pakistanGeom.bounds()`; `maxPixels = 1e13`; COG GeoTIFF. [VERIFIED]
- Time grid: non-overlapping 7-day bins from **1 April to 30 November** each year, 2016–2026; the export loop skips weeks newer than `bufferDays = leadDays + labelWindow + 5 = 19` days. Because the label window itself ends at day 21 after the week start, this 19-day buffer is slightly shorter than the full label horizon — the newest exported weeks can therefore lack a complete label window. [VERIFIED code quirk]
- File naming: `PK_6band_{YYYY}_W{NN}_{YYYY-MM-DD}.tif`. [VERIFIED]
- Patch grid: 128×128 pixels at 500 m ≈ 64 km × 64 km; stride 128 (non-overlapping). [VERIFIED `02_preprocess_v2.ipynb` cell 8]

### 5.6 CRS / grid caveat

All products are resampled by GEE to a single 500 m EPSG:4326 grid before export, so the model *sees* a harmonised grid. The scientific caveat is that 500 m is far coarser than native SAR (10 m) and terrain (30 m); sub-patch flood structure is lost by construction. [VERIFIED by design]

---

## 6. Feature Engineering

### 6.1 Exact feature order

`FEATURE_BANDS = ["VV", "VH", "Rainfall", "Elevation", "Slope", "LandCover"]` — channel order 0–5. [VERIFIED `02_preprocess_v2.ipynb` cell 4, `src/preprocess.py`]

### 6.2 Normalization

Z-score per band using **training-year-only** statistics: $x' = (x-\mu_b)/\sigma_b$. Stored values (`configs/band_stats.json`): [VERIFIED]

| Band | mean $\mu$ | std $\sigma$ |
|---|---|---|
| VV | 0.506040 | 0.248900 |
| VH | 0.408108 | 0.226315 |
| Rainfall | 0.034655 | 0.081355 |
| Elevation | 0.119439 | 0.151428 |
| Slope | 0.083714 | 0.142865 |
| LandCover | 0.438738 | 0.187943 |

**Leakage control:** Pass 1 of `02_preprocess_v2.ipynb` (cell 10) iterates only over files whose year maps to `train`, and only over pixels inside Pakistan with all three QA flags > 0.5 and $\neq -9999$. This is a correct design to prevent test/validation statistics from entering normalization. [VERIFIED]

### 6.3 Border handling

After normalization, pixels outside Pakistan are set to exactly 0.0 (training mean in z-space), not filled with neighbour means. [VERIFIED `02_preprocess_v2.ipynb` cell 14]

### 6.4 A real code-level subtlety

`01_gee_full_export.js` applies `composite.where(countryMask.eq(0), -9999)` **after** appending `QA_InPakistan`, so the mask band itself becomes `-9999` outside the polygon. Consequently `pk_frac = mean()` is strongly negative for any border-touching patch, making the nominal `MIN_PK_COVERAGE = 0.90` filter far stricter than intended. This is consistent with the observed 185 valid 2026 patches versus 644 nominal grid positions. [VERIFIED script; `docs/LittleLife_ML_End_to_End_Guide.md` L37, L625]

### 6.5 Feature-ablation evidence

None. No ablation (drop rainfall, drop terrain, retain SMAP) exists in the repository. [NOT VERIFIED]

---

## 7. Dataset Construction

### 7.1 Weekly files

Each year contributes up to 34 weekly 11-band files (1 Apr–30 Nov). [DERIVED from the export loop: 244 days / 7 ≈ 34 full weeks]

### 7.2 Patching and QA filtering (verified)

For each 128×128 tile position, a patch is kept only if:
1. $ \text{mean}(QA\_InPakistan) \geq 0.90$ (effective behaviour stricter; see §6.4), and
2. for **each** of `QA_SAR`, `QA_Rain`, `QA_Label`, $\text{mean} \geq 0.90$.

[VERIFIED `02_preprocess_v2.ipynb` cell 8]

### 7.3 Temporal sequence formation (verified)

- `TEMPORAL_STEPS = 4`, `SHARD_SIZE = 250`.
- A `deque(maxlen=4)` is appended per week **within a year**; a sample is emitted only when four consecutive week indices are present and the same patch key exists in all four weeks.
- Feature tensor: `(T=4, C=6, H=128, W=128)`, float32.
- Label: `label = window[-1][key]["label"]` — the label stored in the **last** week file (see §8.4 for its timing).
- Shard keys: `features`, `label`, `year`, `week_index`, `row`, `col`.

[VERIFIED `02_preprocess_v2.ipynb` cell 14]

### 7.4 Sample-count evidence

- `patch_geo_index.json` contains **644** patch positions + `crs`. [VERIFIED]
- 2022 test screenshot reports **19,964 samples** and **6,744 patches with flood**. [VERIFIED screenshot]
- **Derivation:** $644 \times 31 = 19{,}964$ exactly. With 34 weekly files/year, 4-step windows yield $34-3=31$ sequences per patch. This tightly corroborates a 644-patch × 31-window test set. [DERIVED]
- Total test pixels: $19{,}964 \times 128^2 = 327{,}090{,}176$. [DERIVED]

**Train/val sample counts are not archived.** [NOT VERIFIED]

### 7.5 Class imbalance

- 2026 evaluation: true flood pixels 147,671 of $185\times128^2 = 3,031,040$ → **4.87%**. [VERIFIED log + DERIVED]
- 2026 GT raster over all Pakistan (`gt_w23.tif`): 526,897 flood pixels of $2{,}982\times3{,}595 = 10{,}720{,}290$ → **4.91%**. [VERIFIED artifact]
- 2022 class ratio is not logged. [NOT VERIFIED]

### 7.6 Spatial autocorrelation caveat

Patches are non-overlapping at stride 128, but GEE focal operations (SAR median, morphological opening) read neighbourhoods, and 4-week windows overlap by 3 weeks between consecutive samples. Samples are therefore **not statistically independent**; effective sample size is much smaller than 19,964. This does not constitute cross-split leakage but does affect confidence intervals. [VERIFIED mechanism]

---

## 8. Label Generation

### 8.1 Exact algorithm (verified)

`getFloodLabel(labelStart, labelEnd)` in `gee/01_gee_full_export.js` §7:

1. **SAR water:** Sentinel-1 GRD IW VV median over the label window; water if $\text{VV} < -16$ dB. If no S1, `sarWater = 0`.
2. **JRC water:** `JRC/GSW1_4/MonthlyHistory` over the window, `water == 2` (monthly water class), reduced with `max()`.
3. **Raw flood:** `sarWater OR jrcWater`.
4. **Permanent-water removal:** `AND NOT (JRC occurrence >= 80)`.
5. **Slope filter:** `AND (slope < 15°)`.
6. **Morphological opening:** `focal_min(radius=1)` then `focal_max(radius=1)` on the binary mask.
7. **QA:** `QA_Label = 1` if S1 or JRC exists in the window.
8. Output: `FloodLabel_1w` as `toByte()`; outside Pakistan forced to 0 in preprocessing.

[VERIFIED `gee/01_gee_full_export.js` L191–233]

### 8.2 What the labels actually are

The labels are **algorithmic satellite-derived flood masks**, not surveyed boundaries and not an official government flood map. They are generated by thresholding the *same Sentinel-1 sensor family* used as a model input, plus JRC monthly water. [VERIFIED]

**Consequence:** they must never be described as "independent ground truth". They are a *reference product* with known false positives (wet sand, radar shadow, smooth bare soil, irrigated fields) and false negatives (vegetation-obscured water, acquisition gaps). Any manuscript must call them "Sentinel-1/JRC-derived reference masks".

### 8.3 Circularity assessment

- **Temporal separation:** input weeks and label weeks do not overlap (label is at least 14 days after the last input week starts). [VERIFIED]
- **Sensor dependence:** same sensor family (S1 VV) and same physics drive both input bands and labels. This is **methodological circularity at the sensor level**, not sample leakage. The model can learn the label-generation threshold rather than hydrology. [VERIFIED by construction]
- **No independent validation:** no surveyed/official flood map is used anywhere. [VERIFIED]

### 8.4 The label-timing trap (critical)

For a file whose week starts at $S_k$:

$$
\text{weekEnd}=S_k+7,\quad \text{labelStart}=\text{weekEnd}+7=S_k+14,\quad \text{labelEnd}=S_k+21
$$

So the label stored in week-$k$'s file covers **week $k{+}2$**, not week $k$ and not week $k{+}1$. For a 4-week window ending at week $k$, the trained target is **week $k{+}2$** — there is a **one-week gap** between the last input week and the forecast week.

This is stated honestly in `docs/LittleLife_ML_End_to_End_Guide.md` §0 (L43–70). [VERIFIED]

**Implication for 2022:** the test shards were built by the same `window[-1]` rule, so the 2022 test is *timing-consistent with training*, though the horizon is "one week after a one-week gap", i.e. target week $k{+}2$.

**Implication for 2026:** see §17 — evaluation is against W23 while the model's trained target for W19–W22 is W24. This is a **one-week misalignment**.

---

## 9. Dataset Splitting

### 9.1 Declared split (verified in code)

| Split | Years | Purpose |
|---|---|---|
| Train | 2016–2021, 2024–2025 | Weight optimization; normalization statistics |
| Validation | 2023 | LR scheduling + best-checkpoint selection |
| Test | 2022 | Blind holdout (mega-flood year) |
| Operational | 2026 (W19–W23) | Separate smoke test; excluded from training |

[VERIFIED `02_preprocess_v2.ipynb` cells 0 and 4; `docs/LittleLife_ML_End_to_End_Guide.md` §2.9]

### 9.2 Independence properties

- **Temporal:** whole-year holdout; no 2022 week is in train or val. [VERIFIED]
- **Spatial:** all splits cover the same 644 spatial patch positions. There is **no geographic holdout**; the 2022 test is spatially co-located with training regions. [VERIFIED]
- **Windows:** sequences are built **within** a year (`by_year` grouping), so no window straddles a year boundary; the 2022 test cannot receive 2021 inputs. [VERIFIED `02_preprocess_v2.ipynb` cell 14]
- **Normalization:** fitted on training years only. [VERIFIED]
- **Augmentation:** none implemented (no flips/rotations/noise). [VERIFIED]
- **Seed:** training sets `torch.manual_seed(42)`? The architecture notebooks do; the real training notebook's seed handling is not clearly logged. [NOT VERIFIED for `04_train_v2`]

### 9.3 Leakage verdict

No direct test→train leakage was found. Two residual risks:

1. **Correlated samples** (overlapping 3-week windows; spatially adjacent patches with focal operations) reduce effective independence. [VERIFIED]
2. **Label/input sensor coupling** is a conceptual circularity, not a split leak (§8.3). [VERIFIED]

The 2022 test is a genuine *temporal* holdout **for the year 2022**, but only if the shipped checkpoint was selected using 2023 validation and not 2022. The checkpoint metadata (`epoch=7`, `best_val_iou=0.7588`) is consistent with validation-based selection; there is no evidence 2022 influenced training. [VERIFIED metadata; selection provenance USER-REPORTED]

---

## 10. Data Leakage Audit

| Potential leak | Finding | Status |
|---|---|---|
| Normalization fitted on all years | **No** — Pass 1 uses train years only | [VERIFIED safe] |
| Test-year statistics in `band_stats.json` | Cannot be re-derived from repo (no stats log), but code path is correct; values plausible | [NOT VERIFIED provenance] |
| Future observations in inputs | Windows are per-year and causal; label is strictly future | [VERIFIED safe] |
| Overlapping patches across splits | Non-overlapping stride 128; same positions across splits (spatial, not temporal leak) | [VERIFIED] |
| Same flood event in train and test | 2022 event is confined to 2022 shards; no 2022 weeks in train | [VERIFIED safe] |
| 2026 data used in training | 2026 excluded (`INCLUDE_YEARS = 2016–2025`) | [VERIFIED] |
| 2026 used for model selection / threshold tuning | No evidence, but also no run log proving otherwise; threshold fixed at 0.5 in `src/config.py` | [NOT VERIFIED] |
| Label derived from same sensor as input | **Yes** — S1 VV both sides | [VERIFIED conceptual circularity] |
| 2026 evaluation target week | **Misaligned by one week** (W24 trained vs W23 evaluated) | [VERIFIED] |
| `metrics.json` reused or cherry-picked | Absent; screenshots only | [NOT VERIFIED] |

**Verdict:** no evidence of train/test contamination, but the label-generation circularity and the 2026 timing misalignment are serious *validity* threats even though they are not classical leakage.

---

## 11. Baseline Model (Architecture 3, ResNet-18)

### 11.1 Designated baseline as described

- ResNet-18 encoder, 7 input bands including SMAP soil moisture.
- Bottleneck ConvLSTM, hidden 128.
- U-Net decoder (out widths 128/64/32/16).
- Loss: `BCEWithLogitsLoss(pos_weight=9.0) + Dice`.
- Batch 8, 10 epochs, Adam, LR 1e-4 (per the architecture demo notebook).

[VERIFIED `notebooks/architectures/03_resnet18_convlstm_unet.ipynb` cells 0, 1, 5, 7, 9]

### 11.2 Critical caveat

The notebook that *defines* the baseline loads **synthetic random data**:

```python
self.features = np.random.randn(num_samples, t, c, h, w)
self.labels = (np.random.rand(num_samples, 1, h, w) > 0.95)
```

[VERIFIED `03_...ipynb` cell 3]

Therefore the notebook's "51.80 / 74.20 / 44.90" prose is **not produced by that notebook**. The numbers instead appear on `docs/reports/ResNet18-Test-Results.jpg` and in the benchmark report. The real baseline training notebook/script is **not in the repository**. [VERIFIED absence]

### 11.3 Baseline metrics (screenshot evidence)

`docs/reports/ResNet18-Test-Results.jpg`:

```
TEST SET RESULTS (19964 samples, year 2022)
Precision:  0.5180 (51.8%)
Recall:     0.7420 (74.2%)
Overall IoU:0.4490 (44.9%)
Patches w/ flood: 6744
Saved to /kaggle/working/test_results/metrics.json
```

[VERIFIED screenshot; the referenced JSON is absent]

---

## 12. Proposed V2 Architecture (Architecture 4, ResNet-34)

### 12.1 Execution truth

The runnable architecture appears in **three** places that are *not identical*:

| Source | Pretrained | Epochs | Notes |
|---|---|---|---|
| `04_train_v2.ipynb` cell 6 (real training) | **ImageNet pretrained** (`ResNet34_Weights.IMAGENET1K_V1`), conv1 re-initialised by channel-mean repeat | 30 (config) / "10" (markdown) | The real training path |
| `src/predict.py` | loads from checkpoint | n/a | Inference path |
| `04_resnet34_...production.ipynb` cell 5 | `weights=None` (from scratch) | 10 | Synthetic demo; **not** the trained model |

[VERIFIED all three]

This discrepancy matters: the shipped model was **fine-tuned from ImageNet weights**, not trained from scratch. Any manuscript must state this.

### 12.2 Topology (verified from checkpoint keys and code)

Input $X$: `(B, T=4, C=6, 128, 128)`.

**Encoder** (applied per timestep):
- stem: Conv 7×7 stride 2 → 64 @ 64×64; BN; ReLU. Checkpoint stem shape `(64, 6, 7, 7)`. [VERIFIED]
- maxpool → 64 @ 32×32
- layer1 → 64 @ 32×32
- layer2 → 128 @ 16×16
- layer3 → 256 @ 8×8
- layer4 → 512 @ 4×4

**Temporal bottleneck:** single-layer ConvLSTM, input 512, hidden 256, kernel 3×3, zero-initialised state, applied to the 4×4 bottleneck sequence. Checkpoint gate-conv shape `(1024, 768, 3, 3)` = $4\times256$ outputs × $(512+256)$ inputs. [VERIFIED]

**Decoder** (skip from the **last** timestep only):
- dec4: upsample 4→8; concat with l3 (256); →256 @ 8×8
- dec3: upsample 8→16; concat with l2 (128); →128 @ 16×16
- dec2: upsample 16→32; concat with l1 (64); →64 @ 32×32
- dec1: upsample 32→64; concat with c1 (64); →32 @ 64×64
- `Upsample` to 128×128; Conv 3×3 32→16; ReLU; Conv 1×1 16→1.
- Output: `(B, 1, 128, 128)` **logits**; sigmoid at inference; threshold 0.5.

[VERIFIED `src/predict.py`, `04_train_v2.ipynb` cell 6]

### 12.3 Parameter count

$30{,}952{,}333$ trainable parameters in the shipped checkpoint. [VERIFIED by summing `model_state_dict`]

The "21.8M" cited in `README`/deck/report is the **ResNet-34 backbone** only (and still an approximation). The full model is ~31M. The baseline's total is not measured in-repo. [CONFLICTING EVIDENCE]

### 12.4 Architectural reading

- Temporal memory is applied **only at the bottleneck** (4×4). Fine spatial detail from the last timestep is passed through skips without temporal fusion. This is a design limitation for phenomena whose spatial extent changes sharply across weeks.
- Only one ConvLSTM layer; no deep temporal stack.
- The decoder is a standard U-Net-style neck; bilinear upsampling (no learned transposed conv).

These are architectural facts, not criticisms invented by the auditor.

---

## 13. Mathematical Formulation

Let $X\in\mathbb{R}^{B\times T\times C\times H\times W}$ with $T=4, C=6, H=W=128$.

**Per-timestep encoding:**
$$
F_t = E_\theta(X_t),\qquad E:\mathbb{R}^{C\times H\times W}\to\mathbb{R}^{512\times4\times4}
$$

**ConvLSTM recurrence** (single layer, hidden $m=256$):
$$
\begin{aligned}
i_t &= \sigma(W_{xi}*F_t + W_{hi}*H_{t-1} + b_i)\\
f_t &= \sigma(W_{xf}*F_t + W_{hf}*H_{t-1} + b_f)\\
o_t &= \sigma(W_{xo}*F_t + W_{ho}*H_{t-1} + b_o)\\
g_t &= \tanh(W_{xg}*F_t + W_{hg}*H_{t-1} + b_g)\\
C_t &= f_t\odot C_{t-1} + i_t\odot g_t,\qquad H_t = o_t\odot\tanh(C_t)
\end{aligned}
$$
with $(H_0,C_0)=0$. The aggregate used downstream is $H_T$ (the final hidden state). [VERIFIED]

**Decoder:** $D_\phi$ fuses $H_T$ with last-timestep skips $\{c_1,l_1,l_2,l_3\}$ by bilinear upsampling + concatenation, producing logits $Z\in\mathbb{R}^{B\times1\times128\times128}$.

**Loss (pure soft Dice):**
$$
p = \sigma(Z),\qquad
\mathcal{L}_{\text{Dice}} = 1-\frac{1}{B}\sum_{b=1}^{B}\frac{2\sum_i p_{b,i}y_{b,i}+\epsilon}{\sum_i p_{b,i}+\sum_i y_{b,i}+\epsilon},\quad \epsilon=10^{-6}
$$
[VERIFIED `04_train_v2.ipynb` cell 8]

**Decision:** $\hat y = \mathbb{1}[\sigma(Z)\ge 0.5]$. [VERIFIED `src/config.py`, `src/predict.py`, `05_test_v2.ipynb` cell 9]

**Evaluation metrics:**
$$
P=\frac{TP}{TP+FP},\quad R=\frac{TP}{TP+FN},\quad F_1=\frac{2PR}{P+R},\quad IoU=\frac{TP}{TP+FP+FN}
$$
accumulated at pixel level across all patches. [VERIFIED `05_test_v2.ipynb` cell 9]

---

## 14. Training Configuration

### 14.1 Real V2 training (`04_train_v2.ipynb`)

| Parameter | Value | Source |
|---|---|---|
| Model | ResNet-34 + ConvLSTM(256) + U-Net | cell 6 |
| Backbone init | **ImageNet pretrained**, conv1 re-init by channel-mean repeat | cell 6 |
| Input | (B, 4, 6, 128, 128) | cell 4/6 |
| Batch size | 16 | cell 1 |
| Epochs | **30 in config; markdown says "10 epochs"** | cell 1 vs cell 0 |
| Optimizer | Adam | cell 12 |
| LR | 1e-4 | cell 1 |
| Scheduler | `ReduceLROnPlateau(mode="max", factor=0.5, patience=2)` on val IoU | cell 12 |
| Loss | Pure soft Dice | cell 8 |
| AMP | `torch.amp.autocast` + `GradScaler` | cell 12 |
| Parallelism | `nn.DataParallel` if ≥2 GPUs | cell 6 |
| Workers | 4 | cell 1 |
| Checkpoint | time-based every 600 s + best-val-IoU | cell 12 |
| Dropout | `Dropout2d(0.25)` in decoder | cell 6 |
| Weight decay | **not set** (Adam defaults) | cell 12 |
| Early stopping | **none** (patience only affects LR) | cell 12 |
| Seed | not set in real training notebook | [NOT VERIFIED] |

### 14.2 Shipped checkpoint (`models/final_model_v2.pkl`) — verified

| Field | Value |
|---|---|
| `epoch` | **7** |
| `best_val_iou` | **0.758819174861908** |
| `model_config` | `{in_channels:6, convlstm_hidden:256, dropout_p:0.25, backbone_name:'resnet34'}` |
| Parameters | **30,952,333** |
| Tensors | 278 |

**Interpretation:** the `epoch = 7` field is the epoch at which **`best.pt` was written** (best validation IoU), not necessarily the last epoch trained. The owner reports a 30-epoch run; this is fully consistent, because `04_train_v2.ipynb` exports `best.pt` to `final_model_v2.pkl`. The 30-epoch loss curve is therefore not rejected on epoch grounds, but no raw per-epoch log is archived, so the curve remains unverified. [VERIFIED metadata; USER-REPORTED total epochs]

### 14.3 Baseline training

The only baseline notebook present is synthetic and specifies batch 8, 10 epochs, Adam 1e-4, BCE(`pos_weight=9`)+Dice, hidden 128, no scheduler/AMP. The **real** baseline training run is not in the repository; the screenshots imply a 2022 test only. [VERIFIED absence]

### 14.4 Hardware / framework

Documented: Kaggle 2× Tesla T4, `DataParallel`, FP16 AMP. [USER-REPORTED docx/guide; not in a run log]
Declared dependencies: `torch>=2.0`, `torchvision>=0.15`, `rasterio>=1.3.8`, `earthengine-api`, `geemap`, `numpy>=1.24`, `scikit-learn>=1.3`, `matplotlib>=3.7`. No lockfile, no exact versions. [VERIFIED requirements]
Training time: not logged. [NOT VERIFIED]

---

## 15. Experimental Setup

### 15.1 Data path

1. GEE export → Google Drive `.tif` (~140–147 MB per 4 weeks at 500 m). [VERIFIED local `data/raw`]
2. Colab preprocessing (CPU) → shards of 250 samples. [VERIFIED notebook]
3. Kaggle dataset migration (`03_migrate_to_kaggle_v2.ipynb`). [VERIFIED]
4. Kaggle training (`04_train_v2.ipynb`) → `best.pt` → `final_model_v2.pkl`. [VERIFIED `convert_checkpoint.ipynb`]
5. Kaggle test (`05_test_v2.ipynb`) → `metrics.json` (absent) + screenshots.
6. Operational (`trigger` → `preprocess` → `predict` → `evaluate`/`upload`). [VERIFIED]

### 15.2 Test-set composition

- 2022 season: 19,964 samples, 6,744 flood-containing patches. [VERIFIED screenshot]
- 2026 W23: 185 patches. [VERIFIED `historical_w23.log`, `inference_data.npz`]

### 15.3 Note on 2026 "unseen" status

2026 is outside `INCLUDE_YEARS = 2016–2025`, so it was unseen during training. [VERIFIED] However, it was **not** an independent *scientific* test because (a) it was run through the same GEE label generator, (b) the evaluation week is misaligned (§17), and (c) there is no record that the checkpoint or threshold was frozen before seeing 2026 results. Treat it as an **operational smoke test**.

---

## 16. 2022 Evaluation Results

### 16.1 Production (Architecture 4)

From `docs/reports/ResNet34-Test-Results.jpg`: [VERIFIED screenshot]

| Metric | Value |
|---|---|
| Samples | 19,964 (year 2022) |
| Precision | **0.6736 (67.4%)** |
| Recall | **0.8406 (84.1%)** |
| Overall IoU | **0.6384 (63.8%)** |
| Patches with flood | 6,744 |
| F1 (derived) | $2PR/(P+R)=0.7479$ (**74.79%**) [DERIVED] |
| Accuracy | Not printed [NOT VERIFIED] |

`metrics.json` is named by the screenshot but **does not exist** in the repository. [VERIFIED absence]

### 16.2 Baseline (Architecture 3)

From `docs/reports/ResNet18-Test-Results.jpg`: [VERIFIED screenshot]

| Metric | Value |
|---|---|
| Samples | 19,964 (year 2022) |
| Precision | 0.5180 (51.8%) |
| Recall | 0.7420 (74.2%) |
| Overall IoU | 0.4490 (44.9%) |
| Patches with flood | 6,744 |
| F1 (derived) | $0.6101$ (61.01%) [DERIVED] |

### 16.3 Consolidated 2022 table

| Model | Precision | Recall | F1 | IoU | Samples |
|---|---|---|---|---|---|
| ResNet-18 baseline | 51.80% | 74.20% | 61.01% | 44.90% | 19,964 |
| ResNet-34 V2 | 67.36% | 84.06% | 74.79% | 63.84% | 19,964 |
| **Delta (pp)** | **+15.56** | **+9.86** | **+13.78** | **+18.94** | — |

**Note:** the `+9.45` recall delta in the report is computed against 83.65, not the screenshot's 84.06. Using the screenshot, the delta is +9.86 pp. [CONFLICTING EVIDENCE]

### 16.4 Metric interpretation

- **Pixel-level**, accumulated over all patches. [VERIFIED]
- No patch-level or event-level metrics are archived. [NOT VERIFIED]
- Accuracy is not reported for 2022. For the 2026 run accuracy is 96.36%, but an all-dry predictor scores ~95.13%, so accuracy is not evidence of skill. [DERIVED]

---

## 17. 2026 Unseen-Data Evaluation

### 17.1 Authentic log (authoritative)

`docs/reports/historical_w23.log`, produced by `src/evaluate.py`: [VERIFIED]

| Metric | Value |
|---|---|
| Patches | 185 |
| Total true flood pixels | 147,671 |
| Total predicted flood pixels | 209,583 |
| Precision | **0.5894 (58.94%)** |
| Recall | **0.8365 (83.65%)** |
| Dice/F1 | **0.6916 (69.16%)** |
| IoU | **0.5285 (52.85%)** |
| Accuracy | **0.9636 (96.36%)** |

Derived confusion counts ($185\times128^2=3,031,040$ total pixels): [DERIVED]

| TP | FP | FN | TN |
|---|---|---|---|
| ≈123,527 | ≈86,056 | ≈24,144 | ≈2,797,313 |

### 17.2 Artifact corroboration

- `data/processed/inference_data.npz`: 185 sequences, `(4,6,128,128)`, with `bboxes` and keys. [VERIFIED]
- `data/processed/predictions_masks.npz`: 185 masks, **209,583** positive pixels — exactly the log's predicted-flood count. [VERIFIED]
- `data/processed/predictions.json`: 112,169 polygons, consistent with the log's "112169 flood polygons". [VERIFIED]
- `data/processed/gt_w23.tif`: 2,982×3,595 raster, 526,897 flood pixels (4.91%) over Pakistan. [VERIFIED]

### 17.3 The timing misalignment (critical)

- Operational preprocessing (`src/preprocess.py`) for trigger date $T$ uses weeks $T-28,T-21,T-14,T-7$. [VERIFIED]
- For the log's trigger $T$ = 2026-09-02, the last input week starts 2026-08-26; its stored label covers **2026-09-09 → 2026-09-16 (W24)**. [VERIFIED by GEE formula]
- `src/evaluate.py` hardcodes `GT_START=2026-09-02, GT_END=2026-09-09` (**W23**). [VERIFIED]
- `02a_preprocess_test_w23.ipynb` openly states it reads the label from **W21** to score **W23** for inputs W19–W22. [VERIFIED cell 0 and cell 5]

**Therefore the 2026 metrics compare model outputs for target W24 (by training semantics) against W23 labels.** This is a one-week mismatch that invalidates the 2026 result as a clean generalization measure. It is an *operational smoke test with a known timing caveat*, exactly as the End-to-End guide states (L70, L1594). [VERIFIED]

### 17.4 Independent recomputation attempt

An attempt to recompute 2026 metrics from `predictions_masks.npz` and `gt_w23.tif` without `rasterio` (blocked by a DLL policy) used inferred grid bounds from `patch_geo_index.json` and nearest-neighbour sampling. It produced P≈0.381, R≈0.534, IoU≈0.286 — **markedly different** from the log. Because the exact geotransform/reprojection could not be executed, this is **not** presented as evidence against the log; it demonstrates that the result is **highly sensitive to exact georeferencing** and that independent reproduction requires `rasterio`/GDAL. [NOT VERIFIED / reproducibility caveat]

### 17.5 What can and cannot be claimed about 2026

- Can claim: the model produced 209,583 flood pixels over 185 patches on the 2026-09-02 inputs; the operational evaluator reported R 83.65%, P 58.94%, IoU 52.85%. [VERIFIED]
- Cannot claim: "83.7% recall on unseen 2026 data generalizes the 2022 result." The evaluation week is misaligned, the labels are algorithm-generated from the same sensor, and 2026 was not a pre-registered frozen test. [VERIFIED reasons]

---

## 18. Baseline Comparison

### 18.1 README versus evidence

`README.md` L12–21 states:

| Metric | Baseline (README) | Production (README) |
|---|---|---|
| Recall | 76.12% | 83.65% |
| Precision | 61.20% | 67.36% |
| IoU | 52.80% | 63.84% |

**Every baseline value conflicts with the baseline screenshot** (74.20 / 51.80 / 44.90) and with the benchmark report/deck (74.20 / 51.80 / 44.90). No source contains the README baseline values (76.12/61.20/52.80) or a verified ROC-AUC. [CONFLICTING EVIDENCE; baseline row NOT VERIFIED]

**Production recall 83.65% belongs to the 2026 log, not 2022.** The 2022 screenshot says 84.06%. The README's derived F1 74.62% equals the harmonic mean of 2022 precision 67.36% and **2026** recall 83.65%: [DERIVED]

$$
F_1=\frac{2(0.6736)(0.8365)}{0.6736+0.8365}=0.7463
$$

Using the true 2022 pair (0.6736, 0.8406) gives 0.7479. This is forensic proof that the "2022" table mixes two evaluations. [CONFLICTING EVIDENCE]

### 18.2 Are the two experiments comparable?

No. The baseline and V2 differ in **at least seven** dimensions: [VERIFIED]

| Factor | Baseline | V2 |
|---|---|---|
| Encoder | ResNet-18 | ResNet-34 |
| ConvLSTM hidden | 128 | 256 |
| Decoder widths | 128/64/32/16 | 256/128/64/32 |
| Loss | BCE(pos_weight=9) + Dice | Pure Dice |
| Input bands | 7 (incl. SMAP) | 6 (no SMAP) |
| Rainfall | GPM IMERG (~10 km) | CHIRPS (~5.5 km) |
| Boundary threshold | 0.50 | 0.90 |
| Data export | earlier 13-band pipeline (absent) | current 11-band pipeline |
| Pretrained? | not documented | ImageNet pretrained (real run) |
| Epochs | not documented (demo: 10) | 30 config / 7 checkpoint |

Therefore **no causal claim** such as "ResNet-34 + pure Dice improved precision by 15.56 pp" is supported. The observed delta is a bundle effect (possibly dominated by the SMAP removal / label/patch changes), and even the epoch budgets may differ.

### 18.3 What the comparison *can* say

It can say: "On a common 19,964-sample 2022 test set, the reported V2 configuration achieved higher P/R/IoU than the reported baseline configuration." It cannot attribute the gain to any single component. [VERIFIED bounded claim]

---

## 19. Ablation Study Analysis

### 19.1 Existing ablations

**None.** No controlled feature, loss, encoder, or decoder ablation exists in the repository. [NOT VERIFIED]

### 19.2 Why the current evidence is insufficient

Because the baseline and V2 change ≥7 factors simultaneously, the experiment is a **bundle comparison**, not an ablation. A reviewer will reject "architecture caused the gain" outright.

### 19.3 Minimum credible experiment matrix

[PROPOSED EXPERIMENT] All on the **same data version, same 2022 test set, same epoch budget, same seed set**:

| ID | Encoder | Temporal | Decoder | Bands | Loss | Purpose |
|---|---|---|---|---|---|---|
| E0 | ResNet-18 | ConvLSTM-128 | U-Net | 7 (SMAP) | BCE9+Dice | Reproduce baseline |
| E1 | ResNet-18 | ConvLSTM-128 | U-Net | 6 (CHIRPS) | BCE9+Dice | Data effect |
| E2 | ResNet-18 | ConvLSTM-128 | U-Net | 6 | Dice | Loss effect |
| E3 | ResNet-34 | ConvLSTM-256 | U-Net | 6 | Dice | Encoder+width effect |
| E4 | ResNet-34 | none | U-Net | 6 | Dice | Temporal effect |
| E5 | ResNet-34 | ConvLSTM-256 | U-Net | 5 (no rainfall) | Dice | Rainfall effect |
| E6 | ResNet-34 | ConvLSTM-256 | U-Net | 4 (no terrain) | Dice | Terrain effect |
| E7 | ResNet-34 | ConvLSTM-256 | U-Net | 7 (SMAP re-added) | Dice | SMAP effect |

Run each with **≥3 seeds** and report mean ± SD. Archive `metrics.json` for every run. This is the minimum for a credible causal narrative.

---

## 20. Existing Literature and References

### 20.1 Methodological references (metadata verified via Crossref)

| # | Reference | Venue / year | DOI | Relevance |
|---|---|---|---|---|
| 1 | Hochreiter, S., Schmidhuber, J. "Long Short-Term Memory." | Neural Computation 9(8):1735–1780, 1997 | 10.1162/neco.1997.9.8.1735 | LSTM foundation for ConvLSTM |
| 2 | Shi, X., Chen, Z., Wang, H., et al. "Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting." | NeurIPS 28, 2015 (arXiv:1506.04214) | — (conference, no DOI) | Direct basis for ConvLSTM bottleneck |
| 3 | Ronneberger, O., Fischer, P., Brox, T. "U-Net: Convolutional Networks for Biomedical Image Segmentation." | MICCAI 2015, LNCS 9351:234–241 | 10.1007/978-3-319-24574-4_28 | Decoder/skip-connection design |
| 4 | He, K., Zhang, X., Ren, S., Sun, J. "Deep Residual Learning for Image Recognition." | CVPR 2016 | 10.1109/CVPR.2016.90 | ResNet-18/34 encoder |
| 5 | Kratzert, F., Klotz, D., Brenner, C., et al. "Rainfall–runoff modelling using Long Short-Term Memory (LSTM) networks." | HESS 22:6005–6022, 2018 | 10.5194/hess-22-6005-2018 | LSTM for hydrology; motivation for temporal memory |

### 20.2 Data-product references (metadata verified via Crossref)

| # | Reference | Venue / year | DOI | Relevance |
|---|---|---|---|---|
| 6 | Funk, C., Peterson, P., Landsfeld, M., et al. "The climate hazards infrared precipitation with stations—a new environmental record for monitoring extremes." | Scientific Data 2:150066, 2015 | 10.1038/sdata.2015.66 | CHIRPS |
| 7 | Pekel, J.-F., Cottam, A., Gorelick, N., Belward, A. "High-resolution mapping of global surface water and its long-term changes." | Nature 540:418–422, 2016 | 10.1038/nature20584 | JRC water occurrence / monthly history |
| 8 | Farr, T. G., Rosen, P. A., Caro, E., et al. "The Shuttle Radar Topography Mission." | Reviews of Geophysics 45:RG2004, 2007 | 10.1029/2005RG000183 | SRTM elevation/slope |
| 9 | Gorelick, N., Hancher, M., Dixon, M., et al. "Google Earth Engine: Planetary-scale geospatial analysis for everyone." | Remote Sensing of Environment 202:18–27, 2017 | 10.1016/j.rse.2017.06.031 | GEE platform |
| 10 | Entekhabi, D., Njoku, E. G., O'Neill, P. E., et al. "The Soil Moisture Active Passive (SMAP) Mission." | Proceedings of the IEEE 98(5):704–716, 2010 | 10.1109/JPROC.2010.2043918 | Baseline-only soil moisture |
| 11 | Tellman, B., Sullivan, J. A., Kuhn, C., et al. "Satellite imaging reveals increased proportion of population exposed to floods." | Nature 596:80–86, 2021 | 10.1038/s41586-021-03695-w | Global flood observation context |
| 12 | Nearing, G., Cohen, D., Dube, V., et al. "Global prediction of extreme floods in ungauged watersheds." | Nature 627:559–563, 2024 | 10.1038/s41586-024-07145-1 | AI flood forecasting state of the art |

### 20.3 Dataset records (not peer-reviewed articles)

| # | Dataset | Record | Note |
|---|---|---|---|
| 13 | ESA WorldCover v200 | Zanaga, D., et al. (2022), Zenodo | DOI commonly cited as `10.5281/zenodo.7254221`; **verify** before typesetting |
| 14 | Sentinel-1 GRD | ESA Copernicus; GEE asset `COPERNICUS/S1_GRD` | Cite product + GEE |
| 15 | JRC Global Surface Water v1.4 | EC JRC; GEE asset `JRC/GSW1_4/*` | Cite product |

> **Integrity note.** The above items were checked against Crossref where a DOI exists. DOIs for datasets 13–15 and the NeurIPS paper should be re-verified against the publisher before submission. No reference was invented. No Pakistan-specific study is cited because none could be verified from repository material.

### 20.4 Required literature-review search topics

The manuscript must position itself against:

1. Sentinel-1 SAR flood mapping and thresholding (VV/VH, incidence-angle effects, speckle).
2. Deep-learning flood segmentation (U-Net variants, attention, transformers).
3. ConvLSTM and spatiotemporal hydrological forecasting.
4. Flood extent forecasting (lead time, event-level vs pixel-level evaluation).
5. Multi-source remote-sensing fusion (SAR + precipitation + DEM + land cover).
6. Temporal/geographic generalization and distribution shift in flood models.
7. Flood forecasting in data-scarce / South Asian monsoon regions.
8. Pakistan 2010 / 2022 flood studies and national flood-management context.
9. Label noise and "reference mask" evaluation in remote sensing.
10. Loss functions for extreme class imbalance (Dice, Tversky, focal, combo losses).

---

## 21. Research Gap

**A. Actual research problem.** National-scale, weekly-lead flood-extent forecasting for Pakistan using heterogeneous satellite products, with a temporal holdout and a practical emphasis on avoiding map-wide over-prediction.

**B. Limitations of existing approaches (supportable).**
- Optical flood mapping fails under monsoon cloud; SAR is the practical alternative but noisy.
- Coarse soil-moisture/rainfall products inject blocky artefacts at 500 m.
- Class imbalance causes either all-dry or all-flood collapse depending on loss weighting.
- Many studies evaluate on random splits, overstating generalization.

**C. Potential gap.** A documented, end-to-end, **temporally held-out** SAR+CHIRPS+terrain spatiotemporal model for Pakistan, with an explicit analysis of the over-prediction failure mode and a reproducible GEE→tensor pipeline. This is a legitimate *applied* gap.

**D–G. Contributions (bounded).**
- **Application:** national-scale Pakistan flood forecasting at 500 m with a 2022 holdout.
- **Engineering/dataset:** a reproducible GEE export + QA/patching/sharding pipeline; 644-position patch index; 4-week tensor construction; normalization leakage control.
- **Methodological:** a pure-Dice reformulation to counter BCE+Dice double-correction; a quantified 2022 baseline-vs-V2 comparison on an identical 19,964-sample test set.
- **Practical:** an operational trigger→preprocess→predict→API pipeline.

**Not a contribution:** the ResNet-34, ConvLSTM, U-Net, or Dice loss inventions.

### 21.1 Three-level claim ladder

**Strongly supported (can be written now, with caveats):**
1. The pipeline ingests 6 bands and builds 4-week tensors at 500 m with documented QA filtering. [VERIFIED]
2. Normalization statistics are computed from training years only. [VERIFIED]
3. On 19,964 2022 test samples, the reported V2 configuration achieved P 67.36%, R 84.06%, IoU 63.84%; the reported baseline achieved P 51.80%, R 74.20%, IoU 44.90%. [VERIFIED screenshots]
4. The shipped V2 checkpoint has 30.95M parameters; the file is the best-validation checkpoint (epoch-7 metadata, val IoU 0.7588) from a 30-epoch run [USER-REPORTED total epochs]. [VERIFIED metadata]
5. Labels are algorithmically derived from S1 VV and JRC monthly water, with permanent-water and slope filtering. [VERIFIED]

**Needs additional experiments:**
1. That ResNet-34, SMAP removal, CHIRPS, or pure Dice *each* caused the gain. [PROPOSED EXPERIMENT §19]
2. That the model generalizes to 2026. [PROPOSED EXPERIMENT: aligned week + frozen threshold + independent labels]
3. That performance is stable across seeds / events. [PROPOSED EXPERIMENT]
4. That the label masks are accurate. [PROPOSED EXPERIMENT: comparison to official/surveyed maps]

**Must not be claimed:**
1. "Novel architecture."
2. "Independent ground truth."
3. "83.65% recall on the 2022 flood" (2022 is 84.06%; 83.65% is the misaligned 2026 run).
4. "ROC-AUC / PR-AUC" (fabricated, excluded).
5. "21.8M parameters" for the full model.
6. "State-of-the-art" or "verified generalization to 2026".

---

## 22. Research Contributions (re-stated for the paper)

| Contribution type | Concrete deliverable | Evidence status |
|---|---|---|
| Dataset/pipeline | GEE 11-band weekly composites → 128² patches → 4-week tensors; 644 patch index; train-only normalization | [VERIFIED code] |
| Empirical | 2022 holdout comparison on 19,964 samples | [VERIFIED screenshot; metrics.json missing] |
| Methodological | Pure-Dice vs BCE+Dice double-correction analysis | [VERIFIED code; causal effect NOT VERIFIED] |
| Operational | Trigger→preprocess→predict→API, 185-patch 2026 run | [VERIFIED] |
| Scientific | None yet beyond application/engineering | [NOT VERIFIED] |

---

## 23. Figures and Tables Inventory

### 23.1 Available visual material

| # | Asset | What it shows | Real experimental output? | Publication readiness |
|---|---|---|---|---|
| F1 | `docs/reports/report_graphs/fig1_training_validation_loss.png` | 30-epoch loss curve | **Reconstruction from arrays, not a raw log** | Replace with archived log |
| F2 | `fig2_metric_progression.png` | P/R/IoU over 30 epochs | **Reconstruction** | Replace with archived log |
| F3 | `fig3_confusion_matrix.png` | Normalized confusion matrix | **Hard-coded 2×2** | Recompute from predictions |
| F4 | `fig4_roc_pr_curves.png` | ROC/PR curves (AUCs fabricated) | **Fabricated (parametric)** | **Exclude from paper** |
| F5 | `docs/reports/ResNet34-Test-Results.jpg` | 2022 test screenshot | **Yes (terminal output)** | Crop/annotate; better to regenerate metrics.json |
| F6 | `docs/reports/ResNet18-Test-Results.jpg` | Baseline screenshot | **Yes** | Same |
| F7 | `docs/reports/GEE Screenshots/*.png` | VV, VH, rainfall, DEM, slope, land cover, ROI, GT | Illustrative GEE layers | Usable as qualitative data figures |
| F8 | `docs/diagrams/*.mmd` | Pipeline/architecture diagrams | Design | Redraw in vector format |
| F9 | `docs/reports/historical_w23.log` | 2026 run log | **Yes (text log)** | Convert to table |

**Key finding.** `notebooks/analysis/generate_training_graphs.ipynb` cell 2 reconstructs 30-epoch arrays, cell 9 hard-codes a 2×2 confusion matrix, and cell 11 *generates* parametric ROC/PR curves. The ROC/PR figure (F4) is fabricated and **must be excluded**. The loss/metric/confusion figures may reproduce real values supplied by the owner, but because no raw log is archived they are unverified reconstructions and should be replaced by logged data before publication.

### 23.2 Figures the paper needs (and does not yet have)

[PROPOSED EXPERIMENT / PROPOSED FIGURES]
1. Study-area map with 644 patch grid and 2022 flood extent.
2. Data-acquisition and preprocessing flowchart (can adapt existing Mermaid).
3. Verified model architecture diagram with exact tensor shapes.
4. Real training/validation curves from a saved log.
5. Confusion matrix recomputed from archived predictions (ROC/PR excluded as fabricated).
6. Qualitative 2022 prediction vs reference panels (true positive / false positive / false negative).
7. 2026 aligned-week prediction panels with the timing caveat annotated.
8. Per-patch IoU distribution and calibration/reliability plot.

### 23.3 Recommended tables

1. Data sources and native/exported resolution (from §5).
2. Feature normalization statistics (from §6.2).
3. Split and sample counts (from §9/§7.4).
4. Hyperparameters, baseline vs V2 (from §14).
5. 2022 results with F1 and counts (from §16).
6. 2026 operational results with timing caveat (from §17).
7. Ablation matrix (from §19).

---

## 24. Limitations

### 24.1 Observed (evidence-backed)

1. **Coarse 500 m grid** loses sub-patch flood structure versus 10 m SAR. [VERIFIED design]
2. **Algorithmic labels from the same sensor** as inputs → circularity and threshold mimicry. [VERIFIED]
3. **Class imbalance** ~4.9% flood; accuracy misleading. [VERIFIED/DERIVED]
4. **Unbalanced errors**: 2026 precision 58.94% means ~41% false alarms; recall 83.65% leaves ~16% misses. [VERIFIED]
5. **2026 timing misalignment** by one week. [VERIFIED]
6. **Shipped checkpoint is a best-validation checkpoint (epoch-7 metadata)**; the 30-epoch run is user-reported and no raw per-epoch log is archived. [VERIFIED metadata; USER-REPORTED]
7. **No saved metrics/manifest** for 2022; no saved training logs. [VERIFIED]
8. **Some report figures are hand-reconstructed; the ROC/PR figure is fabricated** and excluded. [VERIFIED fabrication for ROC/PR]
9. **No independent geographic holdout**; test is spatially co-located with training. [VERIFIED]
10. **No seed variance / confidence intervals**. [VERIFIED absence]
11. **Baseline data export absent**, so baseline is not reproducible from the repo. [VERIFIED]
12. **Operational 48 h validity** in `upload.py` vs a nominal 7-day model horizon. [VERIFIED config]
13. **Polygonisation bug**: `rasterio.features.shapes` is called on the float probability map, producing 112,169 fragments; all polygons in a patch share one mean confidence. [VERIFIED guide L40–41, code]
14. **Stale raw cache bug**: `preprocess.py` reuses `week_0.tif…week_3.tif` if present. [VERIFIED guide L38]
15. **`src/model.py` is not runnable** (undefined names, no imports). [VERIFIED]

### 24.2 Potential (not directly observed)

- Incidence-angle and terrain-shadow effects on S1 VV thresholds.
- CHIRPS underestimation over complex terrain.
- Wet-sand/irrigated-field false positives.
- River-discharge and reservoir-operation effects absent from inputs.
- Label lag: JRC monthly product updates may not align to the 7-day window.
- Distribution shift across years (2022 extreme vs 2026).
- Uncertainty is not calibrated (single threshold, no probability calibration).

---

## 25. Reproducibility

### 25.1 What is reproducible

| Component | Reproducible? | Notes |
|---|---|---|
| GEE export | Yes, with a GEE account and project | `ee.Initialize(project='fyp-flood-model')` is hardcoded; change it |
| Preprocessing | Yes, given the raw weekly `.tif` files | Colab paths hardcoded to Google Drive |
| Model definition | Yes | `src/predict.py`, `04_train_v2.ipynb` cell 6 |
| Inference on 2026 | Yes | `data/raw` week files + `inference_data.npz` present locally |
| 2022 test | **No** | test shards and `metrics.json` absent |
| Training | **No** | train/val shards absent |
| Figures | **No** (synthetic) | regenerate |
| Environment | Partial | unpinned requirements; no lockfile |

### 25.2 Missing components required for reproduction

- Historical weekly GeoTIFFs (2016–2025) — not in repo (hundreds of files, ~140 MB/4 weeks). [VERIFIED absent]
- `train/`, `val/`, `test/` shards (250 samples each). [VERIFIED absent]
- `metrics.json`, `manifest.json`, `predictions/*.npz`, PNGs for 2022. [VERIFIED absent]
- Real training logs / checkpoint history. [VERIFIED absent]
- Exact package versions, CUDA/cuDNN, random seeds. [VERIFIED absent]
- Kaggle dataset slugs are referenced (`flood-final-v2-*`) but not public-verified here. [NOT VERIFIED]
- GEE credentials and project. [NOT VERIFIED]

### 25.3 Commands (from repo)

```bash
pip install -r requirements.txt
python src/trigger.py            # one-shot change detection
python src/preprocess.py 2026-09-02
python src/predict.py
python src/evaluate.py
python src/upload.py
```

Note: `evaluate.py` is hardcoded to 2026-09-02→09; edit dates for another event. [VERIFIED]

### 25.4 Seed / hardware

Kaggle 2× T4 claimed; seeds not set in real training; hardware requirements: ~16 GB VRAM per GPU for batch 16 with AMP (documented, not measured). [USER-REPORTED]

---

## 26. Publication-Readiness Audit

### 26.1 Reviewer-style assessment

**Strengths.** Clear applied problem; complete engineering pipeline; honest internal discrepancy log; a real temporal holdout; a plausible, well-motivated loss change; sizeable 2022 test set (19,964 samples).

**Major weaknesses (must fix):**
1. No archived 2022 metrics/probabilities; only screenshots.
2. Synthetic architecture notebooks and hand-reconstructed/fabricated figures presented alongside real results — an integrity risk (ROC/PR must be removed).
3. README/benchmark metrics conflate 2022 and 2026 evaluations.
4. Baseline vs V2 is a ≥7-factor bundle, not a controlled comparison.
5. 2026 evaluation is one week misaligned and not a frozen independent test.
6. Labels are algorithm-generated from the same sensor as inputs; no independent validation.
7. Shipped checkpoint is the best-validation checkpoint (epoch-7 metadata); the 30-epoch run is user-reported and not log-archived.
8. No seed variance, no confidence intervals, no calibration.
9. No geographic holdout; spatial co-location of all splits.
10. Reproducibility blocked by absent data, logs, and version pinning.

**Minor weaknesses:** parameter-count inconsistency (30.95M vs 21.8M); "polls" vs one-shot trigger; 48 h upload validity vs 7-day claim; polygonisation fragmentation; stale raw cache; non-runnable `model.py`.

### 26.2 Publication-readiness score (reasoned, not arbitrary)

| Criterion | Weight | Score /10 | Reasoning |
|---|---|---|---|
| Research significance | 10% | 6 | Real disaster-management relevance |
| Technical contribution | 15% | 3 | Established components, no ablation |
| Methodological clarity | 10% | 7 | Code and guide are clear |
| Dataset quality | 15% | 5 | Good design, but algorithmic labels, 500 m |
| Experimental validity | 20% | 3 | Real 2022 P/R/IoU results exist, but only as screenshots; 2026 misaligned; ROC/PR fabricated |
| Baseline fairness | 10% | 2 | Bundle comparison, baseline data absent |
| Statistical reliability | 10% | 2 | Single run, no seeds/CIs |
| Reproducibility | 5% | 3 | Code yes, data/logs no |
| Novelty | 5% | 2 | Application of established methods |
| **Weighted total** | 100% | **≈3.8 / 10** | Major revision before submission |

**Verdict:** Not submittable in its current state to a peer-reviewed remote-sensing/AI venue. With the §19 experiments, archived metrics, aligned 2026 evaluation, independent validation, and rewritten claims, it could become a credible **applied remote-sensing / geoinformatics** paper or a strong undergraduate/FYP track paper. Do not target a top-tier venue on current evidence.

### 26.3 Suitable venues/categories

- Remote sensing (applied flood mapping)
- Geoscience / environmental informatics
- AI for social good / disaster response
- Hydrology & flood forecasting (applied)
- Undergraduate/FYP research tracks (most realistic near-term)

No acceptance is guaranteed.

---

## 27. Recommended Research Paper Title

Primary recommendation:

> **"A Reproducible Sentinel-1 and CHIRPS Spatiotemporal Deep-Learning Pipeline for National-Scale Flood Extent Forecasting in Pakistan: A 2022 Holdout Study"**

Alternatives:

- "ResNet-34–ConvLSTM–U-Net Flood Extent Forecasting for Pakistan: Pipeline, 2022 Holdout Evaluation, and the Limits of Satellite-Derived Labels"
- "From Google Earth Engine to Flood Masks: An End-to-End Spatiotemporal Forecasting System for Pakistan's Monsoon Floods"

Avoid titles claiming "novel architecture" or "state-of-the-art".

---

## 28. Recommended Abstract Outline

1. **Context (2 sentences):** Pakistan's 2022 monsoon flood; need for ~1-week-lead, cloud-independent flood extent forecasts.
2. **Gap (1–2 sentences):** few national-scale, temporally held-out, reproducible SAR+rainfall+terrain pipelines; existing studies often use random splits and coarse soil moisture.
3. **Data (2–3 sentences):** GEE; Sentinel-1 VV/VH, CHIRPS, SRTM elevation/slope, ESA WorldCover, JRC water; 500 m, weekly, Apr–Nov 2016–2025; 128² patches; 4-week tensors; six channels.
4. **Method (2–3 sentences):** ResNet-34 encoder, ConvLSTM bottleneck, U-Net decoder; pure Dice; 2022 holdout; baseline ResNet-18 with 7 bands and BCE+Dice.
5. **Results (2–3 sentences, exact):** 19,964 test samples; V2 P 67.36%, R 84.06%, IoU 63.84%; baseline P 51.80%, R 74.20%, IoU 44.90%; separately, a 185-patch 2026 operational run at P 58.94%, R 83.65%, IoU 52.85%, with an explicit timing caveat.
6. **Limitations (1–2 sentences):** labels are Sentinel-1/JRC-derived reference masks, not independent ground truth; 2026 is an operational smoke test; gains are not yet causally attributed.
7. **Contribution (1 sentence):** a reproducible end-to-end pipeline and a documented 2022 benchmark, with open identification of failure modes and a controlled-ablation agenda.

Do **not** report ROC-AUC or PR-AUC; those curves are fabricated.

---

## 29. Missing Information and Questions

### 29.1 Missing artifacts

1. `metrics.json` and `manifest.json` for the 2022 test (referenced by screenshots; absent).
2. 2022 test shards and predictions/probability arrays.
3. Train/val shard counts, flood pixel totals, and class ratios.
4. Real training logs (per-epoch loss/IoU/LR) for any run.
5. The **real baseline** training script/data (SMAP/GPM 13-band export).
6. Exact environment lockfile and seeds.
7. Kaggle dataset public URLs / access proof.
8. The model checkpoint used for the 2022 screenshot (current `final_model_v2.pkl` may or may not be the same).

### 29.2 Questions for the project owner

1. Was the 2022 result produced with the **same** `final_model_v2.pkl` (best checkpoint, epoch-7 metadata) now in the repo?
2. Why does README report baseline 76.12/61.20/52.80 (and a ROC-AUC) when the baseline screenshot says 74.20/51.80/44.90?
3. Why is the "2022" recall 83.65% when the 2022 screenshot says 84.06% and 83.65% is the 2026 log value?
4. Was any 2022 or 2026 result used to choose the checkpoint, threshold, or hyperparameters?
5. Which baseline export (13-band) produced the ResNet-18 test result, and where is that code/data?
6. Did training run the full 30 epochs, and is the shipped file the `best.pt` selected at epoch 7 by validation IoU?
7. Are the 2022 and 2026 labels generated with the same script version?
8. Can the Kaggle notebooks `2026-data-testing`, `floodforecasting-resnet18-15aug`, `aug-training-resnet18`, `05-test-v2`, `04-train-v2` be provided as exports with outputs?

---

## 30. Complete Evidence and Source Map

### 30.1 Source → claim index

| Claim | Source (file · cell/section) | Status |
|---|---|---|
| 6 input bands, order | `gee/01_gee_full_export.js` L14–19; `02_preprocess_v2.ipynb` cell 4; `src/preprocess.py` L89 | [VERIFIED] |
| 11-band file layout | `gee/01_gee_full_export.js` L17–19, L373–389 | [VERIFIED] |
| 500 m, EPSG:4326, Apr–Nov, 7-day bins | `gee/01_gee_full_export.js` CONFIG §1, §10 | [VERIFIED] |
| Pakistan polygon | `gee/01_gee_full_export.js` §2 | [VERIFIED] |
| SAR speckle median 3×3, weekly median | `gee/01_gee_full_export.js` §5 | [VERIFIED] |
| VV/VH normalization | `gee/01_gee_full_export.js` L149–150 | [VERIFIED] |
| CHIRPS weekly sum /200 | `gee/01_gee_full_export.js` §6 | [VERIFIED] |
| Elevation /8611, slope /60, landcover /90 | `gee/01_gee_full_export.js` §4 | [VERIFIED] |
| Label: VV<−16 OR JRC==2; perm water ≥80%; slope<15; opening | `gee/01_gee_full_export.js` §7 | [VERIFIED] |
| Label lead 7 + window 7 ⇒ target week k+2 | `gee/01_gee_full_export.js` L244–247; guide §0 | [VERIFIED] |
| Border −9999 applied after mask band | `gee/01_gee_full_export.js` L263; guide L37/L625 | [VERIFIED] |
| 128² patches, stride 128, QA≥0.90, PK≥0.90 | `02_preprocess_v2.ipynb` cell 8 | [VERIFIED] |
| T=4 consecutive weeks, same patch in all | `02_preprocess_v2.ipynb` cell 14 | [VERIFIED] |
| Label = window[-1] label | `02_preprocess_v2.ipynb` cell 14 L463 | [VERIFIED] |
| Shard size 250 | `02_preprocess_v2.ipynb` cell 4 L48 | [VERIFIED] |
| Split 2016–21/24–25, val 2023, test 2022 | `02_preprocess_v2.ipynb` cells 0,4 | [VERIFIED] |
| Train-only normalization | `02_preprocess_v2.ipynb` cell 10 | [VERIFIED] |
| Band stats values | `configs/band_stats.json` | [VERIFIED] |
| 644 patch positions | `configs/patch_geo_index.json` | [VERIFIED] |
| 19,964 samples = 644×31 | screenshot + geometry derivation | [DERIVED] |
| V2 architecture / 30.95M params | `models/final_model_v2.pkl`, `src/predict.py` | [VERIFIED] |
| Checkpoint epoch 7 (best.pt selection), val IoU 0.7588 | checkpoint metadata | [VERIFIED] |
| ImageNet pretrained encoder | `04_train_v2.ipynb` cell 6 L198–216 | [VERIFIED] |
| 30 epochs config / "10 epochs" markdown | `04_train_v2.ipynb` cell 1 vs cell 0 | [CONFLICTING EVIDENCE] |
| Adam, 1e-4, ReduceLROnPlateau patience 2 | `04_train_v2.ipynb` cell 12 | [VERIFIED] |
| Pure Dice formula | `04_train_v2.ipynb` cell 8 | [VERIFIED] |
| AMP + DataParallel | `04_train_v2.ipynb` cells 6,12 | [VERIFIED] |
| Baseline 7 bands, hidden 128, BCE9+Dice | `03_...ipynb` cells 1,3,7 | [VERIFIED code] |
| Baseline/arch notebooks use random data | `03_...ipynb` cell 3; `04_...ipynb` cell 3 | [VERIFIED synthetic] |
| 2022 V2 metrics 67.36/84.06/63.84 | `ResNet34-Test-Results.jpg` | [VERIFIED screenshot] |
| 2022 baseline 51.80/74.20/44.90 | `ResNet18-Test-Results.jpg` | [VERIFIED screenshot] |
| README baseline 76.12/61.20/52.80 (+ unverified ROC-AUC) | `README.md` L12–21 | [CONFLICTING EVIDENCE] |
| README production recall 83.65% "2022" | `README.md` L18 | [CONFLICTING EVIDENCE] |
| F1 74.62 = P67.36 & R83.65 combination | derivation | [DERIVED] |
| 2026 metrics 58.94/83.65/69.16/52.85/96.36 | `docs/reports/historical_w23.log` | [VERIFIED] |
| 2026 185 patches / 209,583 pred pixels | log; `predictions_masks.npz` | [VERIFIED] |
| 2026 GT 526,897 px / 4.91% | `data/processed/gt_w23.tif` | [VERIFIED] |
| 2026 GT window 2026-09-02→09 | `src/evaluate.py` constants | [VERIFIED] |
| W23 label read from W21 | `02a_preprocess_test_w23.ipynb` cell 0/5 | [VERIFIED] |
| 2026 target W24 vs GT W23 | derivation from GEE formula + evaluate.py | [VERIFIED/CONFLICTING] |
| ROC/PR figure fabricated (excluded); loss/metric figures reconstructed | `generate_training_graphs.ipynb` cells 2, 9, 11 | ROC/PR [VERIFIED fabricated]; curves [NOT VERIFIED raw log] |
| No notebook outputs | programmatic parse of all `.ipynb` | [VERIFIED] |
| No metrics.json anywhere | recursive file scan | [VERIFIED] |
| `src/model.py` non-runnable fragment | `src/model.py`; guide L39 | [VERIFIED] |
| 48 h upload validity | `src/config.py` L60; `src/upload.py` | [VERIFIED] |
| Polygon fragmentation 112,169 | log; guide L41 | [VERIFIED] |
| Hardcoded GEE project | `src/preprocess.py` L55 | [VERIFIED] |
| kaggle.json untracked/uncommitted | git history scan | [VERIFIED] |

### 30.2 Notebook cell map (for citation)

| Notebook | Meaningful cells |
|---|---|
| `02_preprocess_v2.ipynb` | [4] config; [6] discover; [8] patch/QA; [10] stats; [14] sequences/shards; [16] sanity |
| `04_train_v2.ipynb` | [0] markdown "10 epochs"; [1] CONFIG 30 epochs; [4] dataset; [6] architecture; [8] Dice; [10] checkpoint; [12] loop/scheduler; [14] export |
| `05_test_v2.ipynb` | [5] load model; [7] eval loop; [9] metrics; [11] manifest |
| `02a_preprocess_test_w23.ipynb` | [0] timing note; [3] config; [4] load W19–22; [5] W21 label → W23 |
| `05a_test_w23_recent.ipynb` | [4] model; [5] architecture; [7] inference/manifest |
| `03_resnet18...ipynb` | [1] config; [3] synthetic dataset; [5] model; [7] loss; [9] loop; [10] prose metrics |
| `04_resnet34...production.ipynb` | [1] config; [3] synthetic dataset; [5] model; [7] Dice; [9] loop; [10] prose metrics |
| `generate_training_graphs.ipynb` | [2] synthetic arrays; [5][7] curves; [9] hard-coded confusion matrix; [11] parametric ROC/PR |

### 30.3 Hard numbers quick-reference

| Quantity | Value | Status |
|---|---|---|
| Input tensor | (B,4,6,128,128) | VERIFIED |
| Output | (B,1,128,128) logits | VERIFIED |
| Full model params | 30,952,333 | VERIFIED |
| Checkpoint epoch | 7 | VERIFIED |
| Best val IoU | 0.758819174861908 | VERIFIED |
| 2022 test samples | 19,964 | VERIFIED (screenshot) |
| 2022 flood patches | 6,744 | VERIFIED (screenshot) |
| 2022 V2 P/R/IoU | 67.36 / 84.06 / 63.84 % | VERIFIED (screenshot) |
| 2022 baseline P/R/IoU | 51.80 / 74.20 / 44.90 % | VERIFIED (screenshot) |
| 2026 patches | 185 | VERIFIED |
| 2026 P/R/F1/IoU/Acc | 58.94 / 83.65 / 69.16 / 52.85 / 96.36 % | VERIFIED (log) |
| 2026 true flood px | 147,671 | VERIFIED |
| 2026 pred flood px | 209,583 | VERIFIED |
| GT raster flood fraction | 4.91% | VERIFIED |
| Patch positions | 644 | VERIFIED |
| Shard size | 250 | VERIFIED |
| Threshold | 0.5 | VERIFIED |

---

## Appendix A — Audit Method and Integrity Statement

- The repository was traversed recursively; every `.py`, `.js`, `.ipynb`, `.md`, `.json`, `.toml`, `.txt`, log, docx, pptx, and image was inspected or parsed.
- All notebooks were parsed as JSON: **0 saved outputs** were found.
- The checkpoint was loaded read-only; parameter count, config, epoch, and val IoU were read.
- `inference_data.npz`, `predictions_masks.npz`, `predictions.json`, `gt_w23.tif`, and `patch_geo_index.json` were inspected numerically (shape, dtype, counts).
- `historical_w23.log` and both result screenshots were read directly.
- No model was trained, no architecture was changed, no dataset was regenerated. The only file written by this audit is this dossier.
- References were checked against Crossref where a DOI exists; no citation was fabricated.
- Where code and documentation disagree, code was treated as the source of truth and the disagreement is recorded.

## Appendix B — Contradiction Register (for the writer)

| Topic | Source A | Source B | Resolution |
|---|---|---|---|
| Epochs | `04_train_v2` config = 30; owner reports 30 total | markdown = "10"; checkpoint metadata = 7 | `epoch=7` is the best.pt selection epoch, not total epochs; report 30 total [USER-REPORTED], 7 best. Do not claim "convergence" without a log |
| Baseline P/R/IoU | README 61.20/76.12/52.80 | screenshot 51.80/74.20/44.90 | Use screenshot; README baseline unsupported |
| 2022 recall | README 83.65 | screenshot 84.06 | Use 84.06 for 2022; 83.65 is 2026 |
| 2022 F1 | docs 74.62 | derived from 2022 pair = 74.79 | Use 74.79 (or don't report F1) |
| 2026 role | README implies 2022 blind | log = 2026 W23, misaligned to W24 | Call it a 2026 operational smoke test |
| Params | docs 21.8M | checkpoint 30.95M | 21.8M = backbone only; full = 30.95M |
| Figure provenance | report presents as measured | generator reconstructs arrays; ROC/PR generated parametrically | ROC/PR fabricated → exclude; other figures replace with raw logs |
| 2026 GT week | model target W24 | evaluate.py GT W23 | Fix evaluation before publishing |

---

*End of dossier.*
