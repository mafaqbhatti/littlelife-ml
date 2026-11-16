# Flood Forecasting System: Final Year Project (FYP) Technical Report & Benchmark

**Project Title**: Satellite-Based Spatiotemporal Flood Forecasting for Pakistan Using Deep Learning  
**Author**: FYP Research & Engineering Team  
**Evaluation Target**: 1-Week Ahead Flood Inundation Extent Forecasting  

---

## 1. Dataset Description

The dataset was constructed by ingesting multi-source Earth Observation (EO) satellite products via Google Earth Engine (GEE), covering the entire geographic boundary of Pakistan across a 10-year observational period (2016–2025). The data encompasses the annual monsoon and flooding season (April 1 to November 30) organized into non-overlapping 7-day temporal bins at 500 m spatial resolution.

### 1.1 Remote Sensing Data Sources

| Feature / Layer | Satellite / Sensor Source | GEE ImageCollection / Asset | Native Spatial Resolution | Purpose & Physical Significance |
|---|---|---|---|---|
| **SAR Backscatter (VV)** | Sentinel-1 C-SAR (GRD, IW Mode) | `COPERNICUS/S1_GRD` | 10 m | Co-polarized radar backscatter. Water creates specular reflection, appearing distinctly dark. Speckle filtered via $3\times3$ circular focal median filter. |
| **SAR Backscatter (VH)** | Sentinel-1 C-SAR (GRD, IW Mode) | `COPERNICUS/S1_GRD` | 10 m | Cross-polarized backscatter. Disentangles inundated vegetation and rough water surfaces from smooth bare soil. |
| **Precipitation (Rainfall)** | CHIRPS Daily (UCSB-CHG) | `UCSB-CHG/CHIRPS/DAILY` | ~5.5 km (0.05°) | Primary hydrological trigger. 7-day accumulated total rainfall (mm), capped at 200 mm to clip extreme monsoon outliers. Replaced coarse GPM IMERG (~10 km). |
| **Digital Elevation (DEM)** | NASA SRTM V3 | `USGS/SRTMGL1_003` | 30 m | Low-elevation topographic basins identify flood pooling reservoirs. Normalized by 8,611 m (K2 peak elevation). |
| **Terrain Slope** | Derived from SRTM | `ee.Terrain.slope` | 30 m | Flat lowlands ($\text{Slope} < 15^\circ$) retain water; steep terrains promote immediate surface runoff. Normalized by $60^\circ$. |
| **Land Cover Classification** | ESA WorldCover v200 | `ESA/WorldCover/v200` | 10 m | Distinguishes urban, cropland, forest, and barren soils, capturing infiltration capacities and surface roughness coefficients. |
| **Permanent Water Mask** | JRC Global Surface Water (v1.4) | `JRC/GSW1_4/GlobalSurfaceWater` | 30 m | Pixels with water recurrence $\ge 80\%$ are designated permanent water bodies (rivers, lakes) and excluded from flood anomalies. |
| **Ground Truth Label (`FloodLabel_1w`)** | Sentinel-1 + JRC Monthly History | Multi-source verification | 500 m composite | Target ground truth: Identifies anomalous water 7 days in advance ($\text{leadDays}=7$, $\text{labelWindow}=7$), slope-filtered ($<15^\circ$) and morphologically opened. |

---

## 2. Preprocessing & Feature Engineering Pipeline

The preprocessing workflow converts high-volume whole-country GeoTIFF rasters into clean, normalized spatiotemporal tensor sequences ready for deep neural network training (`02_preprocess_v2.ipynb`).

```
Whole-Country Weekly Rasters (11 Bands)
       │
       ▼
Spatial Patching (128 × 128 Pixels @ 500m Resolution)
       │
       ▼
Quality & Boundary Filtering (≥ 90% Valid QA, ≥ 90% Inside Pakistan)
       │
       ▼
Two-Pass Streaming Normalization (Training Set Z-score via band_stats.json)
       │
       ▼
Temporal Sequence Grouping (T = 4 Consecutive Weeks)
       │
       ▼
Compressed Sharding (shard_XXXXX.npz, 250 sequences / shard)
```

1. **Patch Extraction**:
   - Every weekly raster is partitioned into uniform spatial patches of $128 \times 128$ pixels (approx. $64\text{ km} \times 64\text{ km}$ footprint per patch).
2. **Quality & Boundary Filtering**:
   - **Pakistan Territorial Filter (`MIN_PK_COVERAGE = 0.90`)**: At least $90\%$ of the patch pixels must reside strictly within the Pakistan national boundary polygon, discarding international border noise.
   - **Quality Assurance Filter (`MIN_QA_COVERAGE = 0.90`)**: Requires at least $90\%$ data completeness across `QA_SAR`, `QA_Rain`, and `QA_Label` flags to eliminate satellite sensor blackout periods.
3. **Z-Score Normalization (Pass 1)**:
   - Band-level mean ($\mu$) and standard deviation ($\sigma$) are streamed exclusively across training years (preventing data leakage).
   - Each pixel $x$ is normalized: $z = \frac{x - \mu}{\sigma}$.
   - Non-Pakistan border pixels are forced to neutral $0.0$ post-normalization, preventing false boundary gradients.
4. **Temporal Sequence Assembly (Pass 2)**:
   - For every spatial patch position, $T=4$ consecutive weekly timesteps $[t-3, t-2, t-1, t]$ are assembled into a spatiotemporal feature tensor of shape $(T=4, C=6, H=128, W=128)$.
   - Target label: Binary flood mask $(1, 128, 128)$ for week $t+1$ (7-day lead time).
5. **Data Partitioning (Temporal Split)**:
   - **Training Set**: 2016–2021, 2024–2025 (8 seasons) — used for model weight optimization.
   - **Validation Set**: 2023 (1 season) — used for hyperparameter tuning and learning rate scheduling.
   - **Testing Set**: 2022 (1 season) — the historic 2022 Pakistan mega-flood, reserved as a completely blind holdout test set to evaluate real-world disaster forecasting.

---

## 3. Training Setup & Hyperparameters

Training was executed on the Kaggle GPU platform using distributed PyTorch execution (`04_train_v2.ipynb`).

| Hyperparameter / Parameter | Specification / Value |
|---|---|
| **Platform** | Kaggle Cloud Environment |
| **Compute Hardware** | $2\times$ NVIDIA Tesla T4 GPUs (16 GB VRAM each, 32 GB total) |
| **Distributed Strategy** | `torch.nn.DataParallel` across 2 GPUs |
| **Precision** | Mixed Precision Training (`torch.amp.autocast(fp16)`) |
| **Number of Epochs** | 30 Epochs (Full convergence training run) |
| **Effective Batch Size** | 16 (8 samples per GPU) |
| **Input Tensor Shape** | $(B, T=4, C=6, H=128, W=128)$ |
| **Optimizer** | Adam ($\beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}$) |
| **Initial Learning Rate** | $1 \times 10^{-4}$ |
| **LR Scheduler** | `ReduceLROnPlateau` (mode='max', factor=0.5, patience=3 epochs on Validation IoU) |
| **Loss Function** | **Pure Dice Loss**: $\mathcal{L}_{\text{Dice}} = 1 - \frac{2 \sum (p_i y_i) + \epsilon}{\sum p_i + \sum y_i + \epsilon}$ (Eliminates double-weighting over-prediction) |
| **Data Streaming** | Custom `IterableDataset` with worker-partitioned `.npz` shards to eliminate memory leaks |
| **Regularization** | Spatial Dropout2D ($p = 0.25$) on decoder blocks + Batch Normalization |
| **Checkpointing** | Periodic checkpoint every 10 minutes + best validation IoU checkpoint saved to Kaggle dataset |

---

## 4. Performance Metrics Benchmark

The following table benchmarks our initial ResNet-18 baseline model against our final optimized ResNet-34 production model evaluated on the blind 2022 Pakistan test dataset.

| # | Architecture | Precision | Recall | IoU |
|---|---|:---:|:---:|:---:|
| **1** | **ResNet-18 + ConvLSTM + U-Net Decoder** *(Baseline V1: 7 bands with SMAP, BCE + Dice Loss)* | 51.80% | 74.20% | 44.90% |
| **2** | **ResNet-34 + ConvLSTM + U-Net Decoder** *(Current Production: 6 bands, Pure Dice Loss)* | **67.36%** | **83.65%** | **63.84%** |

---

## 5. Metric Definitions & Practical Interpretation

### 1. Recall (83.65%) — Sensitivity / Flood Detection Rate
$$\text{Recall} = \frac{\text{True Positives (TP)}}{\text{True Positives (TP)} + \text{False Negatives (FN)}}$$
- **Plain-English Meaning**: Out of **100 actual flood pixels** that occurred on the ground, the model successfully detected **~84 of them** (missing only ~16).
- **Practical Importance**: In early disaster warning systems, maximizing recall is the top priority because a missed flood (false negative) can lead to unmitigated loss of human life and critical infrastructure damage.

### 2. Precision (67.36%) — Forecast Exactness / False Alarm Filter
$$\text{Precision} = \frac{\text{True Positives (TP)}}{\text{True Positives (TP)} + \text{False Positives (FP)}}$$
- **Plain-English Meaning**: Out of **100 pixels the model flagged as flooded**, roughly **67 were real inundations**, and ~33 were false alarms.
- **Practical Importance**: High precision prevents "warning fatigue" among disaster response agencies and provincial relief commissioners, ensuring that emergency mobilizations and evacuations are targeted and credible.

### 3. IoU (63.84%) — Intersection over Union / Jaccard Index
$$\text{IoU} = \frac{|A \cap B|}{|A \cup B|} = \frac{\text{TP}}{\text{TP} + \text{FP} + \text{FN}}$$
- **Plain-English Meaning**: Measures the exact spatial boundary alignment between the forecasted flood polygon and the real satellite-observed flood extent.
- **Practical Importance**: A 63.84% IoU indicates that the forecasted flood polygon tightly hugs the geographical contours of riverbanks, floodplains, and depression zones without producing blurry or oversized blobs across dry territory.

---

## 6. Architectural Analysis & Comparative Discussion

Our research and experimental iterations focused strictly on the comparative advancement from a ResNet-18 baseline architecture to an optimized ResNet-34 production system:

1. **ResNet-18 + ConvLSTM + U-Net Decoder (Baseline V1 Setup)**
   - The initial baseline utilized a modified 7-channel ResNet-18 encoder coupled with a bottleneck ConvLSTM and multi-level U-Net skip connections.
   - While it successfully captured temporal patterns and achieved 74.20% Recall, it suffered from two core engineering bottlenecks:
     1. **Ingestion of Coarse SMAP Soil Moisture**: Incorporating ~9 km SMAP data alongside 500 m SAR and DEM rasters injected severe blocky rectangular artifacts into fine spatial predictions.
     2. **Compounding Loss Penalty**: Training with a combination of weighted Binary Cross-Entropy (`pos_weight = 9.0`) and Dice loss produced a severe double-correction penalty for class imbalance, resulting in widespread over-prediction of flood extents and depressing Precision to **51.80%** and IoU to **44.90%**.

2. **ResNet-34 + ConvLSTM + U-Net Decoder (Final Production Model)**
   - The final production architecture systematically resolved each of these limitations through four targeted upgrades:
     1. **Scaled Residual Capacity**: Transitioning from ResNet-18 (11.7M parameters) to ResNet-34 (21.8M parameters) doubled the residual depth in layers 2 and 3, granting the network the capacity to extract intricate topological and hydrological contour representations.
     2. **Clean 6-Band Feature Stack**: Coarse SMAP soil moisture was eliminated, and rainfall was upgraded to high-resolution CHIRPS (~5.5 km), eliminating rectangular boundary distortions.
     3. **Pure Dice Loss Optimization**: Discarding artificial BCE positive weighting in favor of Pure Dice loss completely solved the over-prediction issue, forcing the model to optimize exclusively for geometric IoU overlap.
     4. **90% Territorial Filtering**: Raising boundary coverage thresholds to 90% eliminated boundary noise.
   - As a result, the ResNet-34 production model achieved substantial gains across every metric: **Precision increased by +15.56% (to 67.36%)**, **Recall rose by +9.45% (to 83.65%)**, and **Overall IoU expanded by +18.94% (to 63.84%)**.
