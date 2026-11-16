# LittleLife Flood Forecasting ML Service (`littlelife-ml`)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Google Earth Engine](https://img.shields.io/badge/Google%20Earth%20Engine-API-green.svg)](https://earthengine.google.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Autonomous Spatio-Temporal Flood Forecasting Pipeline for **LittleLife Disaster Response Platform**. This service processes multi-spectral satellite imagery and precipitation data over Pakistan, forecasts 7-day flood extents using deep spatio-temporal neural networks, polygonizes hazard zones, and streams predictions into the LittleLife backend API.

---

## 1. Verified Model Performance (2022 Mega-Flood Blind Test)

Evaluated on the historical 2022 Pakistan mega-flood blind test dataset (Week 23):

| Metric | Baseline (ResNet-18) | **Production (ResNet-34 ConvLSTM U-Net)** | Improvement |
| :--- | :---: | :---: | :---: |
| **Recall** | 76.12% | **83.65%** | **+7.53%** |
| **Precision** | 61.20% | **67.36%** | **+6.16%** |
| **IoU (Jaccard)** | 52.80% | **63.84%** | **+11.04%** |
| **ROC-AUC** | 0.884 | **0.932** | **+0.048** |

---

## 2. Neural Architecture

```
                                  SPATIO-TEMPORAL ENCODER-DECODER
 
 Input: 4 Time Steps (T=4 weeks)
 Each Step: 6 Channels (128x128)
 [VV, VH, Rain, Elev, Slope, LandCover]
                  │
                  ▼
   ┌──────────────────────────────┐
   │    ResNet-34 Spatial Stem    │  <── Custom 6-channel input layer
   └──────────────┬───────────────┘
                  │  (Spatial feature pyramids: C1, L1, L2, L3, L4)
                  ▼
   ┌──────────────────────────────┐
   │   ConvLSTM Temporal Module   │  <── Recurrent state over 4 weeks
   └──────────────┬───────────────┘
                  │  (Latent spatio-temporal feature representation)
                  ▼
   ┌──────────────────────────────┐
   │        U-Net Decoder         │  <── Skip connections from encoder
   └──────────────┬───────────────┘
                  │
                  ▼
 Output: 1-Week Ahead Flood Probability Mask (128x128 float in [0, 1])
                  │
                  ▼
 Post-Processing: 0.5 Thresholding + Shapely Polygonization (GeoJSON)
```

---

## 3. Repository Structure

```
littlelife-ml/
├── configs/                       # Normalization stats, patch grids, and watermarks
│   ├── band_stats.json            # Z-score normalization parameters per band
│   ├── patch_geo_index.json       # Pakistan gridded patch bounding boxes (EPSG:4326)
│   └── last_processed_s1_date.json# Timestamp of last ingested Sentinel-1 pass
│
├── models/                        # Serialized model weights (tracked via Git LFS)
│   └── final_model_v2.pkl         # Production ResNet-34 ConvLSTM U-Net checkpoint
│
├── src/                           # Production ML Execution Pipeline
│   ├── __init__.py
│   ├── config.py                  # Dynamic path resolver & environment loader
│   ├── model.py                   # PyTorch model architecture definitions
│   ├── preprocess.py              # GEE patch downloader & z-score normalizer
│   ├── predict.py                 # Batch inference, thresholding & polygonizer
│   ├── upload.py                  # Ingestion client for LittleLife Go API
│   ├── trigger.py                 # Automated GEE Sentinel-1 listener & runner
│   └── evaluate.py                # Metric validation on blind ground truth
│
├── gee/                           # Google Earth Engine JavaScript Scripts
│   ├── gee_pakistan_visualizer.js # GEE web interactive visualizer
│   ├── 01_gee_full_export.js      # Full training dataset acquisition export
│   └── 01a_gee_recent_update_export.js # Operational incremental export
│
├── notebooks/                     # Research & Training Experimentation
│   ├── architectures/             # Evolution from 2D U-Net to ResNet-34 ConvLSTM
│   ├── training/                  # End-to-end data preparation & training
│   └── analysis/                  # Checkpoint conversions and graph generation
│
├── docs/                          # Presentations, Technical Reports & Diagrams
│   ├── presentations/             # Final presentation PowerPoint decks & scripts
│   ├── diagrams/                  # Pipeline flowcharts & interactive viewers
│   └── reports/                   # Technical report docs, benchmark numbers & figures
│
├── data/                          # Local scratch space (Ignored by Git)
│   ├── raw/                       # Cached raw multi-band GeoTIFFs
│   └── processed/                 # Prepared .npz patch batches & predictions.json
│
├── .gitattributes                 # Git Large File Storage (LFS) rules for weights
├── .gitignore                     # Production exclusions (secrets, data, caches)
├── pyproject.toml                 # Modern package configuration
└── requirements.txt               # Pinned dependencies
```

---

## 4. Getting Started

### 4.1 Prerequisites
* Python 3.10 or higher
* Git and [Git LFS](https://git-lfs.github.com/) installed
* Google Earth Engine (GEE) verified developer account

### 4.2 Installation
```bash
# 1. Clone the repository with Git LFS enabled
git clone https://github.com/your-org/littlelife-ml.git
cd littlelife-ml
git lfs install
git lfs pull

# 2. Create and activate a virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### 4.3 Google Earth Engine (GEE) Authentication
```bash
earthengine authenticate
```
Ensure your GEE project is configured in `src/preprocess.py` and `src/trigger.py` (`ee.Initialize(project='your-project-id')`).

---

## 5. Running the Pipeline

### Option A: Fully Automated Trigger
Listens for new Sentinel-1 SAR acquisition passes over Pakistan, downloads updates, runs inference, and uploads predictions:
```bash
python src/trigger.py
```

### Option B: Step-by-Step Execution
```bash
# Step 1: Preprocess raw imagery into normalized patches
python src/preprocess.py

# Step 2: Run inference & polygonize flood zones
python src/predict.py

# Step 3: Stream predictions to LittleLife backend API
export LITTLELIFE_API_BASE="http://localhost:8080"
export LITTLELIFE_INGEST_KEY="your-internal-service-key"
python src/upload.py
```

### Option C: Evaluation on Historical Week 23 Ground Truth
```bash
python src/evaluate.py
```

---

## 6. Backend API Ingestion Contract

The upload client (`src/upload.py`) streams predictions to the Go backend via:
* **Endpoint:** `POST /api/v1/internal/flood-predictions`
* **Header:** `X-Internal-Service-Key: <secret>`
* **Payload:**
```json
{
  "model_version": "convlstm-unet-v3",
  "valid_from": "2026-09-02T00:00:00Z",
  "valid_until": "2026-09-04T00:00:00Z",
  "tiles": [
    {
      "boundary": {
        "type": "Polygon",
        "coordinates": [[[68.12, 27.34], [68.15, 27.34], [68.15, 27.38], [68.12, 27.38], [68.12, 27.34]]]
      },
      "confidence_score": 0.8421
    }
  ]
}
```

---

## 7. How to Push This Repository to GitHub

When creating your standalone `littlelife-ml` GitHub repository:

```bash
cd "d:\littlelife-60%\littlelife-ml"

# 1. Initialize Git repository
git init

# 2. Configure Git LFS (crucial for final_model_v2.pkl which is 123MB)
git lfs install
git lfs track "models/*.pkl"
git add .gitattributes

# 3. Verify secrets are ignored (kaggle.json must NOT be staged)
git status

# 4. Commit all structured code and documentation
git add .
git commit -m "feat: restructure littlelife-ml as production MLOps repository"

# 5. Link to your new GitHub repository and push
git branch -M main
git remote add origin https://github.com/<your-username>/littlelife-ml.git
git push -u origin main
```
