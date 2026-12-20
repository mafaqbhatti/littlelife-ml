# LittleLife ML — Spatiotemporal Flood Extent Forecasting for Pakistan

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet34%20%2B%20ConvLSTM%20%2B%20U--Net-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Google Earth Engine](https://img.shields.io/badge/Google%20Earth%20Engine-Headless%20Tiled%20Ingest-4285F4?logo=googleearth&logoColor=white)](https://earthengine.google.com/)
[![Spatial Resolution](https://img.shields.io/badge/Coverage-Whole%20Pakistan%20%40%20500m-0F766E)](#multi-source-geospatial-inputs)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25273396.svg)](https://zenodo.org/records/25273396)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B.svg)](pyproject.toml)

**End-to-end satellite-to-API flood forecasting service** powering the **LittleLife Disaster Response Platform**. Built to operate through dense monsoon cloud cover, LittleLife fuses all-weather Sentinel-1 radar, CHIRPS precipitation, SRTM topography, and ESA land cover into weekly `500 m` spatiotemporal tensors, forecasts upcoming inundation extents with a **ResNet-34 + ConvLSTM + U-Net** network, and streams validated GeoJSON hazard zones into the LittleLife Go backend and Agentic Orchestrator.

<p align="center">
  <img src="docs/littlelife-ml-demo.gif" alt="LittleLife ML — End-to-End Spatiotemporal Flood Forecasting Demo" width="100%" />
</p>

> **Headline Impact (Held-Out 2022 Record Pakistan Floods — 19,964 Test Samples):**
> **84.06% Recall** · **70.13% Dice/F1** · **60.16% Precision** · **54.00% Overall IoU** (**+10.11 pp IoU** and **+9.86 pp Recall** over the ResNet-18 baseline configuration)

---

## System Architecture

![LittleLife End-to-End Pipeline Architecture](pipeline_architecture.png)

```text
Google Earth Engine (Sentinel-1 SAR · CHIRPS · SRTM · ESA WorldCover · JRC Water)
        │  Headless tiled computePixels() -> 4 consecutive weekly composites (500 m, EPSG:4326)
        ▼
Preprocessing (src/preprocess.py)     -> QA-filtered 128x128 patches (~64x64 km), train-only z-score
        │  Input Tensor: (B, T=4 weeks, C=6 channels, 128, 128)
        ▼
Inference (src/predict.py)            -> ResNet-34 Encoder -> ConvLSTM (256 ch) -> U-Net Decoder
        │  0.5 threshold -> contiguous binary polygonization + per-polygon mean confidence
        ▼
Ingestion (src/upload.py)             -> Shapely validation -> 500-tile / 5 MB batches -> LittleLife Go API
```

---

## Verified Evaluation Results

### Primary Benchmark — Held-Out 2022 Pakistan Mega-Floods
Evaluated on the unseen **2022 flood year** across **80 shards (`19,964` test samples; `6,744` flood-positive patches)** using a year-based split (**Train:** `2016–2021, 2024–2025` · **Val:** `2023` · **Test:** `2022`), trained on **2 × NVIDIA T4 GPUs (Kaggle)** with Mixed Precision (AMP), `DataParallel`, Adam (`lr=1e-4`), `ReduceLROnPlateau`, and pure Dice loss (`final_model_v2.pkl`).

| Metric | ResNet-18 Baseline (V1) | **ResNet-34 + ConvLSTM + U-Net (V2)** | Absolute Gain |
| :--- | :---: | :---: | :---: |
| **Recall** *(flood pixels caught)* | 74.20% | **84.06%** | **+9.86 pp** |
| **Precision** *(warning exactness)* | 51.80% | **60.16%** | **+8.36 pp** |
| **Dice / F1 Score** | 61.01% | **70.13%** | **+9.12 pp** |
| **Overall IoU (Jaccard)** | 43.89% | **54.00%** | **+10.11 pp** |
| **Mean Patch IoU** | 25.39% | **31.57%** | **+6.18 pp** |
| **Evaluated Samples / Flood Patches** | 19,964 / 6,744 | **19,964 / 6,744** | — |

<details>
<summary><strong>Key V1 → V2 Configuration Changes & Scientific Scope Note</strong></summary>

- **Data & Features:** Replaced coarse GPM IMERG (`~10 km`) with **CHIRPS (`~5.5 km`)**, removed blocky SMAP soil moisture (`7 → 6` channels), and tightened Pakistan country-coverage QA filtering (`0.50 → 0.90`).
- **Architecture & Objective:** Upgraded to an **ImageNet-pretrained ResNet-34** encoder, doubled ConvLSTM hidden capacity (`128 → 256`), widened U-Net decoder channels (`256/128/64/32`) with `Dropout2d(0.25)`, and switched from weighted BCE+Dice to **Pure Dice Loss** to curb extreme class-imbalance over-prediction.
- **Methodological Transparency:** Because V1 and V2 differ across inputs, capacity, loss, and preprocessing, the table compares two complete configurations rather than an isolated encoder ablation. Reference flood masks are algorithmically derived from Sentinel-1 VV (`< -16 dB`) + JRC Monthly History (excluding permanent water `>= 80%` and slopes `>= 15°`), not independently surveyed field maps.

</details>

### Operational Smoke Test — Out-of-Training 2026 Season (W19–W22 → W23)
Exercised end-to-end on unseen **2026 monsoon weeks** (April-1 season numbering: `W19–W22`, Aug 5 – Sep 2, 2026) as a separate operational verification (kept distinct from the 2022 benchmark due to a documented 1-week target-alignment caveat):
- **Logged Operational Run (`185` patches):** Precision `58.94%` · Recall `83.65%` · Dice/F1 `69.16%` · IoU `52.85%` · Accuracy `96.36%`.

---

## Engineering Highlights (Beyond the Notebook)

- **Headless Cloud-Native GEE Ingestion:** Downloads 11-band countrywide GeoTIFFs directly via `ee.data.computePixels()` + `rasterio` tiling (`src/gee_auth.py`) with atomic writes and exponential backoff—eliminating fragile `geemap`/`geedim`/Jupyter dependencies in production containers.
- **Zero-Prompt Cloud Auth:** Supports `GEE_SERVICE_ACCOUNT_JSON` (raw or base64), `GEE_SERVICE_ACCOUNT_KEY_FILE`, and `GEE_CREDENTIALS_JSON` out of the box for AWS EC2, Docker, and GitHub Actions.
- **Leakage-Free Geospatial Normalization:** Computes per-band z-score statistics strictly on training years (`configs/band_stats.json`) and neutralizes outside-Pakistan pixels to `0.0` post-normalization so border artifacts cannot trigger false floods.
- **Compact Vector Output for Live Maps:** Traces contiguous binary flood extents (`4-connectivity`) with true **per-polygon mean probability**, reducing raw map payloads from `112,169` pixel fragments to `~741` validated GeoJSON polygons (`2` HTTP batches).
- **Fail-Safe Backend Ingestion:** Enforces `shapely` `make_valid`/`force_2d`/WGS84 bounds checks, `0.01` confidence floor, `500`-tile / `5 MB` batching, response-count invariants (`len(ingested) + skipped == sent`), and no blind retries to prevent duplicate hazard zones.

---

## Multi-Source Geospatial Inputs

| Channel | Source | Native Res. | Role in Flood Forecasting |
| :--- | :--- | :---: | :--- |
| `VV` | Sentinel-1 GRD (IW, `3×3` focal median) | ~10 m | Cloud-penetrating radar backscatter sensitive to open water |
| `VH` | Sentinel-1 GRD (IW, `3×3` focal median) | ~10 m | Cross-polarized backscatter capturing flooded vegetation & surface roughness |
| `Rainfall` | UCSB-CHG CHIRPS Daily (weekly sum) | ~5.5 km | Primary hydrological trigger (`200 mm` normalized weekly cap) |
| `Elevation` | USGS SRTM DEM (`8,611 m` norm) | ~30 m | Basin topography where floodwater accumulates |
| `Slope` | SRTM Terrain Slope (`60°` norm) | ~30 m | Separates flat floodplains from fast-draining mountain terrain |
| `LandCover` | ESA WorldCover v200 | ~10 m | Surface infiltration, urban impermeability, and cropland context |

<p align="center">
  <img src="study_area_map.png" alt="Pakistan Study Area and 128x128 Patch Grid" width="680" />
</p>

---

## Quick Start

### 1. Clone (with Git LFS for Model Weights) & Install
```bash
git clone https://github.com/mafaqbhatti/littlelife-ml.git
cd littlelife-ml
git lfs install && git lfs pull   # Fetches models/final_model_v2.pkl (~124 MB)

python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\Activate.ps1

# Lean CPU install for cloud/server inference
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements.txt
```

### 2. Configure Credentials & Environment
```bash
export GEE_PROJECT="fyp-flood-model"
# Cloud auth: set GEE_SERVICE_ACCOUNT_KEY_FILE, GEE_SERVICE_ACCOUNT_JSON, or GEE_CREDENTIALS_JSON
# Local dev:  run `earthengine authenticate` once

export LITTLELIFE_API_BASE="https://your-littlelife-go-api"
export LITTLELIFE_INGEST_KEY="your-ml-service-api-key"
```

### 3. Run the Automated Pipeline
Week numbering starts **April 1 (`W01`)** matching the GEE export scripts (`gee/01_gee_full_export.js`).

```bash
# Dry-run end-to-end (downloads 2026 W19–W22 live from GEE -> Preprocess -> Predict -> Validate Upload)
python src/trigger.py --dry-run

# Full production upload (W19–W22 live test mode by default)
python src/trigger.py

# Switch to live Sentinel-1 polling mode
LITTLELIFE_PIPELINE_MODE=live python src/trigger.py

# Evaluate predicted binary masks against W23 ground truth
python src/evaluate.py
```

---

## Repository Structure

```text
littlelife-ml/
├── src/
│   ├── config.py          # Dynamic paths, April-1 week calendar, env configuration
│   ├── gee_auth.py        # Headless cloud GEE auth & tiled computePixels downloader
│   ├── model.py           # ResNet-34 + ConvLSTM + U-Net PyTorch architecture
│   ├── preprocess.py      # 4-week GEE composite download, QA filtering & z-score tensor builder
│   ├── predict.py         # Batch inference, thresholding & contiguous GeoJSON polygonizer
│   ├── upload.py          # Validated, batched ingestion client for LittleLife Go API
│   ├── trigger.py         # End-to-end pipeline orchestrator (fixed_weeks & live S1 modes)
│   └── evaluate.py        # Patch-level Precision / Recall / Dice / IoU validator
├── configs/               # Train-only band_stats.json, patch_geo_index.json, watermark
├── gee/                   # Google Earth Engine dataset export scripts (2016–2026)
├── models/                # Trained checkpoint final_model_v2.pkl (Git LFS)
├── notebooks/             # Architecture ablations, Kaggle training & evaluation notebooks
└── docs/                  # Engineering guides, architecture diagrams & technical reports
```

---

## Publication

- **[Spatiotemporal Deep Learning for Weekly Flood Extent Forecasting in Pakistan: Evaluation on the Record 2022 Floods](https://zenodo.org/records/25273396)**  
  M. A. Bhatti, Q. Malik, U. Nauman, A. Tanveer, A. M. Usman. *Zenodo*, 2026. DOI: [`10.5281/zenodo.25273396`](https://doi.org/10.5281/zenodo.25273396)

Developed at the **Department of Computer Science, COMSATS University Islamabad** as part of the **LittleLife** disaster-response platform. For full platform integration (ML → Go Core → PostGIS → Agentic Orchestrator), see [docs/Autonomous_Pipeline_with_Agentic.md](docs/Autonomous_Pipeline_with_Agentic.md) and [docs/LittleLife_ML_End_to_End_Guide.md](docs/LittleLife_ML_End_to_End_Guide.md).
