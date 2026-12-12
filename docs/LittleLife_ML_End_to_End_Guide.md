# LittleLife ML — Complete End-to-End Engineering Guide

**Project:** Satellite-based, 1-week-ahead flood inundation forecasting for Pakistan
**Repository:** `littlelife-ml`
**Audience:** FYP presentation, viva defence, and engineering handover
**Author role:** Senior AI / GIS engineer

This guide explains what the project actually does, in the order the data moves:

```
GEE data acquisition
    -> preprocessing into 4-week tensors
    -> Kaggle dataset migration
    -> model training
    -> testing / metrics
    -> autonomous production pipeline (trigger -> preprocess -> predict -> upload)
```

It is based on the repository files, not on assumptions. Where the documentation and the code disagree, both are shown and the code is treated as the source of truth.

---

## 0. Source of truth and important discrepancies

Before presenting any number, know which file produced it.

| Topic | What the code actually says | What some docs say | What to say in the presentation |
|---|---|---|---|
| Training epochs | `04_train_v2.ipynb`: `num_epochs = 10` | `docs/reports/benchmark.md`: 30 epochs | Say **10 epochs in the actual v2 training notebook**. Mention 30 only if referring to an earlier/longer run not present in this repo. |
| LR scheduler patience | `04_train_v2.ipynb`: `patience = 2` | benchmark.md: `patience = 3` | Say **patience 2** for the code in this repo. |
| Main blind test year | `05_test_v2.ipynb`: 2022 | same | Use **2022 mega-flood blind holdout** as the main research benchmark. |
| Documented benchmark | 2022 holdout: **Precision 67.36%, Recall 83.65%, IoU 63.84%** | same in README and presentation doc | These are the numbers to quote for the research benchmark, with the caveat that no `metrics.json` is stored in this repo to re-derive them. |
| Logged end-to-end run | `historical_w23.log`: 185 patches, **Precision 58.94%, Recall 83.65%, F1 69.16%, IoU 52.85%, Accuracy 96.36%** | docs do not contain this exact table | Call this the **2026 W23 operational smoke-test run**, not the 2022 blind benchmark. |
| Production evaluation dates | `evaluate.py`: `GT_START='2026-09-02'`, `GT_END='2026-09-09'` | README describes historical W23 | The script is hardcoded to 2026 W23. Edit the dates to evaluate another event. |
| Forecast horizon | Model: 4 input weeks -> next-week flood label. `upload.py`: validity window is **48 hours** | README/presentation talk about 7-day lead | Be precise: the model forecasts a **weekly** flood map; the API currently publishes a **48-hour** validity window. |
| Triger behaviour | `trigger.py` runs **once** and exits | README says it "polls" | It is a one-shot poll. Use Windows Task Scheduler / cron / a container scheduler to run it periodically. |
| QA_InPakistan outside Pakistan | `01_gee_full_export.js` applies `composite.where(countryMask.eq(0), -9999)` **after** adding the mask band, so the mask band itself can become `-9999` outside Pakistan | Comments say `QA_InPakistan = 0` outside | The exported raster is authoritative. Read the script literally: the nominal 90% boundary filter can behave much stricter because `mean()` sees `-9999` on border pixels. |
| Raw week cache | `preprocess.py` writes fixed names `week_0.tif` ... `week_3.tif` and skips download if the file exists | Comments imply fresh weeks | For a new run, **clear `data/raw`** or the pipeline can reuse stale weeks from a previous run. This is a real operational bug risk. |
| `model.py` | It is a fragment: model classes plus `model = FloodForecastModel(...)` with undefined `MODEL_CONFIG`, `ckpt`, `DEVICE`, and no imports | README presents it as the model definition | `src/predict.py` contains the complete, runnable architecture. Use that as the execution truth. |
| Polygon confidence | `predict.py` computes one mean probability over **all predicted pixels in a patch**, then assigns that same value to every polygon from that patch | Comments imply per-polygon confidence | As implemented, all polygons from the same 128x128 patch share one confidence score. |
| Polygonization | `predict.py` calls `rasterio.features.shapes(prob_map, mask=pred_mask, ...)` on the **float probability map** | Comments imply binary flood extents | `shapes()` groups equal source values, so each distinct probability can become a separate polygon. This is why the logged run produced **112,169 polygons from 185 patches**. Pass the binary mask as the source if you want compact regions. |

### The one-week label-timing trap

This is the most important subtlety in the whole project.

In GEE, for a file whose week starts at `W`:

```
week_end   = W + 7 days
labelStart = week_end + leadDays(7) = W + 14 days
labelEnd   = labelStart + labelWindow(7) = W + 21 days
```

So the `FloodLabel_1w` stored inside a week's file is **not** the label of that same week. It is the label of the week **two weeks later**.

Example:

| File week | Dates | Label stored inside that file |
|---|---|---|
| W21 | Aug 19 - Aug 26, 2026 | Sep 2 - Sep 9, 2026 = **W23** |
| W22 | Aug 26 - Sep 2, 2026 | Sep 9 - Sep 16, 2026 = **W24** |

Now compare the three places labels are used:

1. **Standard training (`02_preprocess_v2.ipynb`)**: for a 4-week window, it takes `window[-1]`'s label. Inputs W19-W22 therefore train against W22's label = **W24**.
2. **Production preprocessing (`src/preprocess.py`)**: `latest_date` is called the start of the trigger week. Inputs are `T-28 ... T-7`. The last input file is `T-7`, whose label starts at `(T-7)+14 = T+7`. So the operational model forecasts the week starting **T+7**, with a one-week gap after the observation window ends. This is consistent with training.
3. **Special W23 notebook (`02a_preprocess_test_w23.ipynb`)**: inputs W19-W22, but it deliberately reads the label from **W21** to score **W23**. That is the immediately following week, with no one-week gap, and it does **not** match the standard training target.

The logged 2026 W23 run is therefore best described as an **operational smoke test with a known timing caveat**, not as a perfectly aligned blind test. The timing-consistent research benchmark is the 2022 notebook, where the test shards were built with the same `window[-1]` label rule as training.

---

## 1. System at a glance

```mermaid
flowchart TD
    A["Google Earth Engine<br/>Sentinel-1 + CHIRPS + SRTM + WorldCover + JRC"] --> B["Weekly 11-band GeoTIFF<br/>500 m, EPSG:4326"]
    B --> C["Preprocessing<br/>128x128 patches, QA filters, z-score, T=4"]
    C --> D["Compressed shards<br/>shard_XXXXX.npz, 250 samples each"]
    D --> E["Kaggle datasets<br/>train / val / test batches"]
    E --> F["Training<br/>ResNet-34 + ConvLSTM + U-Net decoder"]
    F --> G["final_model_v2.pkl"]
    G --> H["Production inference<br/>sigmoid + 0.5 threshold + polygonization"]
    H --> I["LittleLife API<br/>POST /api/v1/internal/flood-predictions"]
```

Two layers exist in this repository:

1. **Research/training layer** — notebooks in `notebooks/` and GEE JavaScript in `gee/`.
2. **Operational layer** — Python scripts in `src/` that re-implement the same logic for live runs.

The core model is:

```
Input:  (batch, T=4 weeks, C=6 bands, 128, 128)
Output: (batch, 1, 128, 128) logits -> sigmoid -> flood probability
```

The six input bands are:

```
0 VV        Sentinel-1 vertical-vertical radar backscatter
1 VH        Sentinel-1 vertical-horizontal radar backscatter
2 Rainfall  CHIRPS weekly accumulated rainfall
3 Elevation SRTM elevation, normalized
4 Slope     SRTM-derived slope, normalized
5 LandCover ESA WorldCover, normalized
```

The full 11-band GeoTIFF also contains:

```
6  FloodLabel_1w   future flood label, not a model input
7  QA_SAR          Sentinel-1 availability flag
8  QA_Rain         CHIRPS availability flag
9  QA_Label        label availability flag
10 QA_InPakistan   country mask
```

---

# PART 1 — Data gathering from Google Earth Engine

Files:

- `gee/01_gee_full_export.js` — full historical dataset, 2016-2026.
- `gee/01a_gee_recent_update_export.js` — recent update after 2026 W21.
- `src/preprocess.py` — Python port used operationally.

## 1.1 Why Google Earth Engine

Pakistan-wide weekly composites require massive satellite archives. Instead of downloading raw Sentinel-1 scenes, CHIRPS daily grids, SRTM tiles, and WorldCover tiles to a local disk, GEE performs the filtering, compositing, resampling, clipping, and export in Google's cloud.

The local machine only downloads the finished weekly GeoTIFF. This is the main reason the project is feasible on a student/Colab/Kaggle budget.

## 1.2 Region of interest: real polygon, not a bounding box

The region is:

```javascript
var pakistanGeom = ee.FeatureCollection('USDOS/LSIB_SIMPLE/2017')
  .filter(ee.Filter.eq('country_na', 'Pakistan'))
  .geometry()
  .simplify({maxError: 1000});

var exportRegion = pakistanGeom.bounds();
```

Key points:

- The analysis mask is the **actual Pakistan polygon**, simplified to 1 km tolerance.
- The export rectangle is the polygon's bounding box, but every pixel outside the polygon is flagged and set to nodata.
- A plain bounding box would include parts of India, Afghanistan, Iran, and the Arabian Sea, which would corrupt statistics and create fake border floods.

## 1.3 Time grid

```javascript
startYear: 2016
endYear:   2026
season:    April 1 -> November 30
week:      non-overlapping 7-day bins
scale:     500 m
crs:       EPSG:4326
leadDays:  7
labelWindow: 7
```

Why April to November:

- Captures pre-monsoon snowmelt, the July-September monsoon peak, and post-monsoon drainage.
- Excludes winter weeks where flooding is rare and class imbalance becomes even more extreme.

Why 500 m:

- A balance between whole-country coverage, file size, and enough spatial detail to resolve river basins and floodplains.
- 128 x 128 pixels at 500 m = approximately **64 km x 64 km** per patch.

## 1.4 Data sources and physical meaning

| Band | Source in GEE | Native resolution | Why it is used |
|---|---|---|---|
| VV | `COPERNICUS/S1_GRD` | 10 m | Radar backscatter. Open water acts like a mirror and appears very dark. Works through clouds and rain. |
| VH | `COPERNICUS/S1_GRD` | 10 m | Cross-polarized radar. Helps detect flooded vegetation and distinguishes rough water/vegetation from smooth bare soil. |
| Rainfall | `UCSB-CHG/CHIRPS/DAILY` | ~5.5 km | Primary hydrological trigger. Weekly rainfall accumulation. Replaced coarser GPM IMERG (~10 km). |
| Elevation | `USGS/SRTMGL1_003` | 30 m | Low-elevation basins are where water pools. Normalized by 8,611 m (K2 peak). |
| Slope | derived from SRTM via `ee.Terrain.slope` | 30 m | Flat terrain retains water; steep terrain drains quickly. Normalized by 60 degrees. |
| LandCover | `ESA/WorldCover/v200` | 10 m | Urban, cropland, forest, bare soil, water, wetland. Controls infiltration and surface roughness. |
| Permanent water | `JRC/GSW1_4/GlobalSurfaceWater` occurrence | 30 m | Pixels with water occurrence >= 80% are treated as permanent rivers/lakes and removed from flood anomalies. |
| Flood label | Sentinel-1 + JRC Monthly History | 500 m composite | Binary future flood target, built with a 7-day lead and 7-day label window. |

## 1.5 Static layers and exact normalization

These are computed once per script run and reused for every week.

### Elevation

```javascript
elevNorm = srtm.divide(8611).clamp(0, 1)
```

Formula:

```
Elevation_norm = clamp(elevation_m / 8611, 0, 1)
```

### Slope

```javascript
slopeRaw  = ee.Terrain.slope(srtm)
slopeNorm = slopeRaw.divide(60).clamp(0, 1)
```

Formula:

```
Slope_norm = clamp(slope_degrees / 60, 0, 1)
```

### Land cover

```javascript
landCoverNorm = landCoverRaw.subtract(10).divide(90).clamp(0, 1)
```

Formula:

```
LandCover_norm = clamp((WorldCover_class - 10) / 90, 0, 1)
```

### Permanent water mask

```javascript
jrcOccurrence = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence')
permWaterMask = jrcOccurrence.gte(80).unmask(0)
```

A pixel that was water in at least 80% of the JRC observation history is considered permanent water: a river, lake, reservoir, or canal. It is excluded from the flood label, otherwise the Indus River and Lake Manchar would always count as "flooded".

### Country mask

```javascript
countryMask = ee.Image.constant(1)
  .clip(pakistanGeom)
  .unmask(0)
  .rename('QA_InPakistan')
```

Inside Pakistan the value is 1. Outside it is 0 before the final nodata operation.

## 1.6 Sentinel-1 SAR processing

### Collection filtering

```javascript
var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(exportRegion)
  .filterDate(startDate, endDate)
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
  .select(['VV', 'VH']);
```

This keeps only:

- Sentinel-1 Ground Range Detected scenes,
- Interferometric Wide swath mode,
- scenes that contain both VV and VH,
- inside the Pakistan bounding region,
- inside the requested 7-day window.

### Speckle filtering

SAR images have salt-and-pepper "speckle" noise. Each individual image is filtered before compositing:

```javascript
var vv = image.select('VV')
  .focal_median({radius: 3, kernelType: 'circle', units: 'pixels'});
var vh = image.select('VH')
  .focal_median({radius: 3, kernelType: 'circle', units: 'pixels'});
```

This is a 3x3 circular median filter. Median is used instead of mean because it removes isolated bright/dark pixels without smearing edges.

### Temporal compositing

After per-image speckle filtering, all scenes in the week are combined with a median:

```javascript
var median = speckleFiltered.median();
```

Why median:

- One week may contain several Sentinel-1 passes.
- Median is robust to a single bad scene or a single heavy-rain dark patch.
- It reduces residual speckle.

### Normalization

```javascript
vvNorm = median.select('VV').add(25).divide(25).clamp(0, 1)
vhNorm = median.select('VH').add(30).divide(25).clamp(0, 1)
```

Formulas:

```
VV_norm = clamp((VV_dB + 25) / 25, 0, 1)
VH_norm = clamp((VH_dB + 30) / 25, 0, 1)
```

These shift the typical dB range into [0, 1]. Open water at roughly -20 to -16 dB maps near the low end; rough land and vegetation map higher.

If no Sentinel-1 data exists for a week:

```javascript
median = constant 0
QA_SAR = 0
```

## 1.7 CHIRPS rainfall

```javascript
var chirps = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
  .filterBounds(exportRegion)
  .filterDate(startDate, endDate)
  .select('precipitation');

var totalRainMm = chirps.sum();
var rainNorm = totalRainMm.divide(200).clamp(0, 1);
```

Formula:

```
Rainfall_norm = clamp(weekly_total_mm / 200, 0, 1)
```

Why 200 mm:

- It is a weekly cap.
- Extreme monsoon weeks can exceed 200 mm.
- Capping clips the tail of the distribution so one cloudburst does not dominate training gradients.
- The cap is a deliberate engineering choice, not a physical maximum.

If CHIRPS is missing:

```javascript
rainNorm = 0
QA_Rain = 0
```

## 1.8 Building the future flood label (`FloodLabel_1w`)

This is the most important target-engineering step.

For a file whose week starts at `W`:

```javascript
weekEnd   = W + 7 days
labelStart = weekEnd + 7 days = W + 14 days
labelEnd   = labelStart + 7 days = W + 21 days
```

Then:

### Step 1: SAR water

```javascript
s1Col   = Sentinel-1 VV in [labelStart, labelEnd]
s1Img   = median(s1Col)
sarWater = s1Img < -16 dB
```

Water is detected as very low VV backscatter.

### Step 2: JRC monthly water

```javascript
jrcCol   = JRC/GSW1_4/MonthlyHistory in [labelStart, labelEnd]
jrcWater = max(water == 2)
```

`water == 2` means "water detected" in the JRC monthly history.

### Step 3: Combine

```javascript
rawFlood = sarWater OR jrcWater
```

### Step 4: Remove permanent water

```javascript
anomalous = rawFlood AND NOT permWaterMask
```

This removes the Indus River, lakes, reservoirs, and other permanent water bodies. Only **new/anomalous** water counts as flood.

### Step 5: Remove steep terrain

```javascript
filtered = anomalous AND (slopeRaw < 15 degrees)
```

Steep mountain slopes can produce radar shadows that look like water. They also drain too quickly to be floodplains in this context.

### Step 6: Morphological opening

```javascript
eroded  = filtered.focal_min(radius=1, circle)
cleaned = eroded.focal_max(radius=1, circle)
```

This is a morphological opening: erode then dilate. It removes isolated single-pixel noise and small speckle blobs while preserving larger flood bodies.

### Step 7: QA and byte conversion

```javascript
FloodLabel_1w = cleaned.toByte().unmask(0)
QA_Label = 1 if (Sentinel-1 exists OR JRC exists) else 0
```

The label is binary: 0 = dry/non-flood, 1 = flood anomaly.

## 1.9 Weekly composite assembly and export

The 11 bands are stacked in this exact order:

```javascript
composite = sar.image        // VV, VH
  .addBands(rain.image)      // Rainfall
  .addBands(elevNorm)        // Elevation
  .addBands(slopeNorm)       // Slope
  .addBands(landCoverNorm)   // LandCover
  .addBands(label.image)     // FloodLabel_1w
  .addBands(sar.qa)          // QA_SAR
  .addBands(rain.qa)         // QA_Rain
  .addBands(label.qa)        // QA_Label
  .addBands(countryMask)     // QA_InPakistan
  .toFloat();

composite = composite.where(countryMask.eq(0), -9999);
```

Important: band order must match the preprocessing code exactly. A single band-order mistake silently trains the model on the wrong physics.

Export parameters:

```javascript
Export.image.toDrive({
  image: composite,
  region: exportRegion,
  scale: 500,
  crs: 'EPSG:4326',
  maxPixels: 1e13,
  fileFormat: 'GeoTIFF',
  formatOptions: { cloudOptimized: true }
});
```

File naming:

```
PK_6band_{year}_W{weekIndex}_{YYYY-MM-DD}.tif
PK_6band_2016_W01_2016-04-01.tif
```

Drive structure:

```
pak_flood_final_data/
  pak_flood_final_2016/
  pak_flood_final_2017/
  ...
  pak_flood_final_2026/
```

## 1.10 Full export versus recent-update export

### Full export: `01_gee_full_export.js`

- Years 2016-2026.
- Every week from April 1 to November 30.
- Buffer of `leadDays + labelWindow + 5 = 19 days`; weeks too recent to have a complete future label are skipped.
- Queues one Drive export task per week.

### Recent update: `01a_gee_recent_update_export.js`

- Only 2026.
- Skips weeks up to and including W21 (start 2026-08-19).
- Exports later 2026 weeks, subject to the same 19-day label cutoff.
- Used to extend the dataset for operational monitoring.

## 1.11 Dataset scale

At 500 m over Pakistan, a weekly country raster is large. In the actual local run, each raw week file is about **140-147 MB** for 4 weeks, and the production run extracted **185 valid 128x128 patches** per week. The full historical dataset is many such weekly files across years.

## 1.12 Expected presentation questions — GEE

**Q1. Why use Google Earth Engine instead of downloading Sentinel-1 and CHIRPS directly?**
A: GEE colocates the analysis with the planetary archives. It handles filtering, compositing, resampling, clipping, and export in the cloud, so we download only a finished weekly composite instead of terabytes of raw scenes. It also gives reproducible access to the exact collection IDs.

**Q2. Why Sentinel-1 SAR instead of optical imagery?**
A: Pakistan's monsoon season is cloudy. Optical sensors cannot see the ground through clouds. Sentinel-1 C-band radar penetrates clouds and rain, and open water has a distinctive low backscatter signature.

**Q3. Why both VV and VH?**
A: VV is best for open water because smooth water reflects radar away. VH is sensitive to volume scattering from vegetation and rough surfaces, so it helps detect flooded crops, flooded villages, and distinguishes water from smooth bare soil.

**Q4. Why 500 m resolution when Sentinel-1 is 10 m?**
A: Whole-country, multi-year, multi-week processing at 10 m would be enormous. 500 m is a deliberate trade-off: it preserves river basins and floodplain structure while keeping storage and training tractable. It is also comparable to the effective resolution of the rainfall and label products.

**Q5. Why use a polygon rather than a bounding box?**
A: A bounding box around Pakistan includes India, Afghanistan, Iran, and the Arabian Sea. Those pixels would contaminate normalization statistics and create fake border floods. The real polygon plus `QA_InPakistan` lets us mask them out.

**Q6. Why weekly bins and not daily data?**
A: Flooding is a multi-week accumulation process. Weekly bins match the forecast horizon, reduce noise, and keep the dataset manageable. Four consecutive weekly bins give the model temporal memory.

**Q7. Why April to November?**
A: This covers the monsoon and post-monsoon flood season. Winter weeks are mostly dry, would worsen class imbalance, and are not the operational target.

**Q8. How exactly is the flood label created?**
A: In a future 7-day window starting 7 days after the input week ends, we detect water from Sentinel-1 VV < -16 dB or JRC monthly water. We remove permanent water (JRC occurrence >= 80%), remove slopes >= 15 degrees, then apply a morphological opening to remove isolated noise. The result is `FloodLabel_1w`.

**Q9. Why remove permanent water?**
A: Otherwise the Indus River, lakes, and reservoirs would always be labelled as flood. The model must learn anomalous floodwater, not permanent hydrology.

**Q10. Why remove slopes above 15 degrees?**
A: Radar shadow on steep terrain can mimic low backscatter, and steep terrain drains quickly. Floodplains in this problem are low-slope. This filter reduces label noise.

**Q11. Why morphological opening?**
A: It removes isolated single-pixel detections caused by speckle or registration noise while preserving connected flood bodies.

**Q12. Why is the label stored two weeks ahead inside each file?**
A: Because `labelStart = weekEnd + 7 days`, so for a week starting at W the label window is W+14 to W+21 days. That is why W21's file contains W23's label. This is also the source of the one-week alignment caveat explained in Section 0.

**Q13. What happens when Sentinel-1 or CHIRPS is missing?**
A: The corresponding QA band is set to 0 and the feature is filled with 0 before normalization. During preprocessing, any patch whose QA coverage is below 90% is dropped. This prevents the model from learning from sensor blackout weeks.

**Q14. Why is `-9999` used outside Pakistan?**
A: It is an explicit nodata sentinel. Preprocessing replaces it with 0 before normalization and then forces outside-Pakistan pixels to exactly 0 after normalization, so the model sees a neutral background, not a fabricated flood-like value.

**Q15. Where could this GEE design fail?**
A: Dense vegetation can hide water from C-band SAR; dry sand and radar shadow can look dark; the JRC monthly product is coarse in time; and the 500 m resampling smooths small channels. These are label-noise sources worth acknowledging in the viva.

---

# PART 2 — Preprocessing

Files:

- `notebooks/training/02_preprocess_v2.ipynb` — full historical preprocessing.
- `notebooks/training/02a_preprocess_recent_weeks.ipynb` — recent 2026 weeks.
- `notebooks/training/02a_preprocess_test_w23.ipynb` — special W23 test sequence.
- `src/preprocess.py` — operational version.

## 2.1 Goal

Convert huge whole-country weekly GeoTIFFs into small, normalized, temporally stacked tensors that a GPU can train on.

Input per week:

```
11-band GeoTIFF, whole Pakistan, 500 m
```

Output per sample:

```
features: (T=4, C=6, H=128, W=128) float32
label:    (H=128, W=128) uint8 binary
```

## 2.2 Patch extraction

The raster is sliced on a fixed grid:

```python
for y0 in range(0, h - 128 + 1, 128):
    for x0 in range(0, w - 128 + 1, 128):
        y1, x1 = y0 + 128, x0 + 128
```

Each patch is 128 x 128 pixels = about 64 km x 64 km at 500 m.

Why fixed non-overlapping patches:

- Simple and reproducible.
- No random cropping means the same geography is compared across weeks.
- 128 x 128 is large enough for a river reach and small enough for GPU memory.

## 2.3 Quality and boundary filters

For every patch:

### Pakistan coverage

```python
pk_frac = country_mask[y0:y1, x0:x1].mean()
if pk_frac < 0.90:
    continue
```

At least 90% of the patch must be inside Pakistan. This removes international border patches that would inject foreign terrain.

### QA coverage

```python
qa_ok = all(
    bands[qb][y0:y1, x0:x1].mean() >= 0.90
    for qb in ["QA_SAR", "QA_Rain", "QA_Label"]
)
if not qa_ok:
    continue
```

Every dynamic band must have at least 90% valid data. This drops weeks with sensor blackout or missing rainfall/label information.

### Important code-level nuance

The GEE script applies `where(countryMask.eq(0), -9999)` after adding `QA_InPakistan` to the stack. Read literally, that can set the mask band itself to `-9999` outside Pakistan. Then `pk_frac = mean()` becomes strongly negative for any patch touching the border, so the effective filter is much stricter than 90%; only nearly fully-inside patches survive. The comments say the outside value is 0, so this is a discrepancy to know about. The 185 valid patches in the actual run are consistent with this strict behaviour.

## 2.4 Nodata handling inside a patch

For each feature band:

```python
for c in range(feature_stack.shape[0]):
    feature_stack[c][feature_stack[c] == -9999] = 0.0
```

The old bug was filling nodata with the mean of nearby pixels. That created fake smooth values at borders and caused false floods. The current code sets nodata to 0 first, then later zeroes outside-Pakistan pixels after normalization.

The label is forced to 0 outside Pakistan:

```python
label_patch[pk_mask == 0] = 0
```

## 2.5 Pass 1 — computing normalization statistics

The code streams training-year files one at a time, never loading the whole dataset into RAM.

It accumulates:

```python
total_sum[c]   += vals.sum()
total_sumsq[c] += (vals ** 2).sum()
total_count[c] += vals.size
```

Then computes:

```
mean = sum / count
variance = (sum_of_squares / count) - mean^2
std = sqrt(variance)
```

Formulas:

```
mu_c = (1/N_c) * sum_i x_{c,i}
sigma_c = sqrt( (1/N_c) * sum_i x_{c,i}^2 - mu_c^2 )
z_{c,i} = (x_{c,i} - mu_c) / sigma_c
```

Only pixels that satisfy all of the following are counted:

- inside Pakistan (`QA_InPakistan > 0.5`),
- all QA bands > 0.5,
- not `-9999`.

### Why this prevents data leakage

Only training years are included:

```
Train: 2016-2021 and 2024-2025
Val:   2023
Test:  2022
```

The validation and test years never contribute to the mean or standard deviation. This is critical: if you normalized using all years, the test set's statistics would leak into training.

### The saved statistics

`configs/band_stats.json` contains:

```json
{
  "VV":        { "mean": 0.506040, "std": 0.248900 },
  "VH":        { "mean": 0.408108, "std": 0.226315 },
  "Rainfall":  { "mean": 0.034655, "std": 0.081355 },
  "Elevation": { "mean": 0.119439, "std": 0.151428 },
  "Slope":     { "mean": 0.083714, "std": 0.142865 },
  "LandCover": { "mean": 0.438738, "std": 0.187943 }
}
```

These exact values are reused for validation, test, recent data, and production. That is essential for consistency.

## 2.6 Pass 2 — building 4-week sequences

The code uses a sliding window of four consecutive weeks:

```python
window = deque(maxlen=4)
```

For each new week:

1. Extract patches.
2. Append to the window.
3. When the window has four consecutive weeks, build samples.

It only keeps patch positions that exist in **all four weeks**:

```python
shared_keys = set(window[0].keys())
for _, patches in list(window)[1:]:
    shared_keys &= set(patches.keys())
```

Why:

- The model needs the same geographical patch at all four timesteps.
- If a patch was dropped in one week because of QA failure, the sequence would be incomplete.

Then it stacks:

```python
feature_seq = np.stack(
    [window[t][key]["features"] for t in range(4)],
    axis=0
)
```

Shape:

```
(4, 6, 128, 128)
```

The label is taken from the last week in the window:

```python
label = window[-1][key]["label"]
```

This is the label-timing rule explained in Section 0. For inputs W19-W22, the label comes from W22's file and represents W24.

## 2.7 Normalization and border neutralization

Each band is z-scored using the training statistics:

```python
feature_seq[:, c, :, :] = (feature_seq[:, c, :, :] - means[c]) / stds[c]
```

Then outside-Pakistan pixels are forced to exactly 0:

```python
outside_pk = (pk_mask == 0)
feature_seq[t, c][outside_pk] = 0.0
```

Why 0 after z-score:

- In z-score space, 0 is the training mean, i.e. neutral.
- If border pixels were left as normalized `-9999`, they would be extreme outliers.
- If they were left as raw 0 before normalization, they would become a large negative value after z-score.
- Setting them to 0 after normalization gives the model a clean neutral background.

## 2.8 Sharding

Samples are written to compressed `.npz` shards:

```
shard_00000.npz
shard_00001.npz
...
```

Each shard contains:

| Key | Shape | Meaning |
|---|---|---|
| `features` | `(N, 4, 6, 128, 128)` | model input |
| `label` | `(N, 128, 128)` | binary flood target |
| `year` | `(N,)` | source year |
| `week_index` | `(N,)` | source week |
| `row` | `(N,)` | patch row on the raster grid |
| `col` | `(N,)` | patch column on the raster grid |

Shard size is 250 samples.

Why shards:

- The full dataset does not fit in RAM.
- PyTorch can stream shard files from disk.
- Compressed `.npz` reduces storage.
- The `row` and `col` fields allow reconstruction of geographic coordinates through `patch_geo_index.json`.

## 2.9 Train / validation / test split

| Split | Years | Purpose |
|---|---|---|
| Train | 2016-2021, 2024-2025 | Weight optimization |
| Validation | 2023 | LR scheduling and model selection |
| Test | 2022 | Blind holdout, historic mega-flood |

This is a **temporal split**, not a random spatial split.

Why temporal:

- A random split would put adjacent weeks from the same year in train and test, leaking weather and spatial context.
- A whole unseen year is a much stronger test of generalization.
- 2022 is the most severe flood year, so it is the hardest and most meaningful holdout.

## 2.10 Output files

Historical preprocessing writes:

```
pak_flood_preprocessed_final/
  train/shard_XXXXX.npz
  val/shard_XXXXX.npz
  test/shard_XXXXX.npz
  band_stats.json
  patch_geo_index.json
```

Operational preprocessing writes:

```
data/processed/inference_data.npz
  keys:     (N,) strings "row_col"
  bboxes:   (N, 4) [min_lon, min_lat, max_lon, max_lat]
  features: (N, 4, 6, 128, 128)
```

`patch_geo_index.json` maps every patch position such as `"0_0"` to its bounding box in EPSG:4326. In this repo it contains 644 patch positions plus the CRS entry.

## 2.11 Expected presentation questions — preprocessing

**Q1. Why 128 x 128 patches?**
A: At 500 m, that is about 64 km x 64 km, large enough to contain a river reach and surrounding floodplain, but small enough to fit many samples in GPU memory. It is also divisible by the ResNet downsampling factor, so the U-Net decoder can reconstruct it cleanly.

**Q2. Why require 90% Pakistan coverage?**
A: To remove border patches. Earlier versions allowed 50% and filled borders with neighbouring means, which caused fake floods along Afghanistan and India. The current rule is much stricter.

**Q3. Why require 90% QA coverage?**
A: If Sentinel-1 or CHIRPS is missing for a large part of a patch, the input is incomplete and the label may be unreliable. Dropping such patches prevents the model from learning from sensor blackouts.

**Q4. Why z-score normalization?**
A: The six bands have very different ranges: radar dB-transformed values, rainfall in millimetres, elevation in metres, slope in degrees, and land-cover classes. Z-scoring puts them on a comparable scale so gradients are stable.

**Q5. Why compute statistics only on training years?**
A: To prevent data leakage. If the test year contributed to the mean and standard deviation, the model would indirectly see test-set information.

**Q6. Why set outside-Pakistan pixels to 0 after normalization?**
A: Zero is the training mean in z-score space, so it is neutral. It prevents the model from treating border nodata as an extreme flood signal.

**Q7. Why only keep patches present in all four weeks?**
A: A temporal sample needs the same location at T-3, T-2, T-1, and T. If one week is missing for that location, the sequence is incomplete.

**Q8. Why 250 samples per shard?**
A: It is a practical memory/storage unit. Each shard is large enough to amortize file overhead but small enough to stream and shuffle without loading everything.

**Q9. Why not random split?**
A: Random splitting leaks near-duplicate weather and spatial context across train and test. A whole-year temporal holdout is a much better estimate of operational performance.

**Q10. Why is 2022 the test year?**
A: It is the historic Pakistan mega-flood and is completely unseen during training. It is the strongest real-world stress test available in the dataset.

**Q11. What was the biggest preprocessing bug you fixed?**
A: Filling `-9999` border pixels with nearby means. That fabricated smooth values and caused false floods at borders. The fix was to set nodata to 0, z-score, then force outside-Pakistan pixels to exact 0.

**Q12. What does `patch_geo_index.json` do?**
A: It converts patch row/column indices back to geographic bounding boxes in EPSG:4326. This is how inference polygons get real longitude/latitude.

---

# PART 3 — Pushing the data to Kaggle

File: `notebooks/training/03_migrate_to_kaggle_v2.ipynb`

## 3.1 Why migrate

Preprocessing runs on Colab CPU because it is I/O and NumPy work. Training needs GPUs. Kaggle provides 2x Tesla T4 GPUs, but the preprocessed shards live in Google Drive.

The migration notebook moves:

```
Google Drive: /content/drive/MyDrive/pak_flood_preprocessed_final
    -> local Colab staging
    -> Kaggle datasets
```

## 3.2 Credentials

The notebook:

1. Mounts Google Drive.
2. Uploads `kaggle.json`.
3. Copies it to `/root/.kaggle/kaggle.json`.
4. Sets permissions to `0600`.
5. Installs the Kaggle CLI.

Security note: `kaggle.json` must never be committed. It is already in `.gitignore` in a correct setup.

## 3.3 Dataset organisation

Configuration:

```python
KAGGLE_USERNAME = "mafaqbhatti"
DATA_SLUG_BASE  = "flood-final-v2"
METADATA_SLUG   = "flood-final-v2-metadata"
BATCH_SIZE_SHARDS = 60
```

Uploaded datasets become:

```
{username}/flood-final-v2-train-b000
{username}/flood-final-v2-train-b001
...
{username}/flood-final-v2-val-b000
...
{username}/flood-final-v2-test-b000
...
{username}/flood-final-v2-metadata
```

Why multiple datasets:

- Kaggle datasets have practical size limits.
- A single giant upload is fragile.
- Splitting by split and batch makes resumption and attachment easier.

## 3.4 Metadata dataset

The metadata dataset contains only:

```
band_stats.json
patch_geo_index.json
```

These are small but essential. Training needs `band_stats.json` only if you want to audit normalization; testing needs `patch_geo_index.json` to convert patch rows/columns to latitude/longitude.

## 3.5 Batched shard upload

For each split:

1. Sort all `shard_*.npz`.
2. Split into groups of 60.
3. Copy 60 shards from Drive to local `/content/kaggle_batch_staging`.
4. Write `dataset-metadata.json` for that batch.
5. Run `kaggle datasets create -p <dir> --dir-mode skip`.
6. Delete the local staging folder.
7. Write a `.done_{split}_b{batch}` marker.

Why 60:

- Keeps local Colab disk usage bounded.
- Large enough to avoid too many API calls.
- Small enough to survive a disconnect.

## 3.6 Resilience

`robust_copy` retries up to 6 times with increasing delay and force-remounts Google Drive. This handles the common Colab failure mode where the Drive mount silently disconnects during a large copy.

Idempotent resume:

- If a `.done` marker exists, that batch is skipped.
- Re-running the notebook after a crash does not re-upload completed batches.
- No duplicate datasets are created for completed batches.

Disk check:

```python
shutil.disk_usage("/content")
```

It prints free space before each batch. If disk is low, the batch staging is deleted after upload.

## 3.7 Attaching to training

In the Kaggle training notebook, attach:

- all `flood-final-v2-train-b*` datasets,
- all `flood-final-v2-val-b*` datasets,
- all `flood-final-v2-test-b*` datasets,
- `flood-final-v2-metadata`.

The training notebook discovers shards by searching `/kaggle/input` for directory names containing:

```
"flood-final-v2" and "-train-" / "-val-" / "-test-"
```

## 3.8 Expected presentation questions — Kaggle

**Q1. Why not train on Colab?**
A: Colab sessions are time-limited and GPU availability is unreliable. Kaggle provides a stable 2x T4 environment with a 12-hour session and persistent dataset storage.

**Q2. Why not upload one huge dataset?**
A: Kaggle has practical dataset size limits, and a single multi-gigabyte upload is fragile. Batching makes the migration resumable.

**Q3. What happens if the Colab runtime disconnects during upload?**
A: Completed batches have `.done` markers. Re-running the notebook skips them and continues from the interrupted batch. `robust_copy` also retries Drive copies and remounts Drive.

**Q4. Why 60 shards per batch?**
A: It keeps local disk usage bounded while limiting the number of upload calls. It is a balance between reliability and efficiency.

**Q5. Why a separate metadata dataset?**
A: `band_stats.json` and `patch_geo_index.json` are tiny but needed by testing and audits. Keeping them separate avoids re-uploading them with every data batch.

**Q6. How do you know the upload was complete?**
A: The notebook prints a JSON summary of all uploaded dataset IDs and writes `.done` markers. In training, it asserts that at least one train and one val shard directory exist before starting.

---

# PART 4 — Training in detail

File: `notebooks/training/04_train_v2.ipynb`

## 4.1 Input and output shapes

```python
features: (B, T=4, C=6, H=128, W=128)
labels:   (B, 1, 128, 128)
logits:   (B, 1, 128, 128)
```

The model outputs raw logits. `sigmoid(logits)` gives flood probability per pixel.

## 4.2 Dataset streaming

`ShardedFloodDataset` is an `IterableDataset`.

It does four important things:

### Worker partitioning

With `num_workers=4`, a naive implementation can load the same shards in all four workers, producing 4x duplicate data. The code partitions shard paths:

```python
worker_info = torch.utils.data.get_worker_info()
per_worker = len(self.shard_paths) // worker_info.num_workers
remainder  = len(self.shard_paths) % worker_info.num_workers
start = worker_info.id * per_worker + min(worker_info.id, remainder)
end   = start + per_worker + (1 if worker_info.id < remainder else 0)
```

Each shard is processed exactly once per epoch.

### Context-managed `np.load`

```python
with np.load(shard_path) as data:
    ...
```

This closes the `NpzFile` handle. Without it, file handles leak and RAM grows until the kernel crashes.

### Real tensor copy

```python
feat = torch.tensor(features[i], dtype=torch.float32)
lbl  = torch.tensor(labels[i], dtype=torch.float32).unsqueeze(0)
```

`torch.tensor()` forces a copy. If you use `torch.from_numpy()`, the tensor can keep the entire shard memory alive, causing a RAM blow-up.

### Shuffling

- Training: shuffle shard order and sample order.
- Validation: no shuffle.

## 4.3 Model architecture

The production model has three parts:

```
ResNet-34 spatial encoder
    -> ConvLSTM temporal bottleneck
    -> U-Net-style decoder with skip connections
```

### Part A: ResNet-34 encoder

The standard ResNet-34 first convolution expects 3 RGB channels. The code replaces it with a 6-channel convolution:

```python
new_conv = nn.Conv2d(
    in_channels=6,
    out_channels=64,
    kernel_size=7,
    stride=2,
    padding=3,
    bias=False
)
```

During training, the new 6-channel kernel is initialized from the pretrained ImageNet RGB kernel by averaging the 3 RGB filters and repeating them across 6 channels. The rest of the ResNet-34 layers keep their pretrained weights. During inference, only the architecture is needed; the trained state dict is loaded.

Exact tensor shapes for a 128x128 input:

| Stage | Operation | Output shape |
|---|---|---|
| Input | patch | 6 x 128 x 128 |
| Stem (`c1`) | 7x7 conv stride 2 + BN + ReLU | 64 x 64 x 64 |
| MaxPool | 3x3 stride 2 | 64 x 32 x 32 |
| Layer 1 (`l1`) | 3 residual blocks | 64 x 32 x 32 |
| Layer 2 (`l2`) | 4 residual blocks | 128 x 16 x 16 |
| Layer 3 (`l3`) | 6 residual blocks | 256 x 8 x 8 |
| Layer 4 (`l4`) | 3 residual blocks | 512 x 4 x 4 |

Some presentation diagrams show Layer 4 as 8x8. For a 128x128 input, the code produces **4x4**. The exact code is authoritative.

### Part B: ConvLSTM bottleneck

The encoder is run independently on each of the four weeks. The four Layer-4 feature maps are stacked:

```
(B, T=4, 512, 4, 4)
```

and fed into a ConvLSTM with hidden size 256.

Inside a ConvLSTM cell:

```python
gates = conv(cat([x_t, h_prev], dim=1))
i, f, o, g = chunk(gates, 4)
i, f, o = sigmoid(i), sigmoid(f), sigmoid(o)
c_t = f * c_prev + i * tanh(g)
h_t = o * tanh(c_t)
```

Meaning:

- **Input gate `i`**: how much new observation to write into memory.
- **Forget gate `f`**: how much old memory to keep or discard.
- **Output gate `o`**: how much memory to expose to the decoder.
- **Cell candidate `g`**: the new candidate memory.
- **Cell state `c`**: the accumulated hydrological memory.
- **Hidden state `h`**: the spatiotemporal representation passed forward.

Why convolution instead of matrix multiplication:

- The state is a spatial map, not a vector.
- Convolution preserves local spatial structure.
- The same cell weights are reused at every timestep.

The final hidden state after week 4 is a `(B, 256, 4, 4)` summary of the four-week sequence.

### Part C: U-Net decoder

The decoder upsamples the `4x4` bottleneck back to `128x128` in four stages.

| Decoder block | Input | Skip from encoder | Output |
|---|---|---|---|
| `dec4` | 256 x 4 x 4 | `l3` 256 x 8 x 8 | 256 x 8 x 8 |
| `dec3` | 256 x 8 x 8 | `l2` 128 x 16 x 16 | 128 x 16 x 16 |
| `dec2` | 128 x 16 x 16 | `l1` 64 x 32 x 32 | 64 x 32 x 32 |
| `dec1` | 64 x 32 x 32 | `c1` 64 x 64 x 64 | 32 x 64 x 64 |
| Final upsample | 32 x 64 x 64 | none | 32 x 128 x 128 |
| `final_conv` | 32 x 128 x 128 | none | 16 x 128 x 128 |
| `out_conv` | 16 x 128 x 128 | none | 1 x 128 x 128 |

Each decoder block:

1. Bilinearly upsamples the current feature map to the skip connection's size.
2. Concatenates with the skip.
3. Applies 3x3 conv + BatchNorm + ReLU.
4. Applies another 3x3 conv + BatchNorm + ReLU.
5. Applies spatial dropout (`Dropout2d`, p=0.25) during training.

Why skip connections:

- The bottleneck is only `4x4`; fine spatial detail would be lost.
- Skip connections copy high-resolution encoder features directly to the decoder.
- This preserves riverbanks, field boundaries, roads, and narrow channels.

Why `Dropout2d`:

- It drops entire feature channels, not individual pixels.
- This prevents the model from over-relying on one band or one spatial cue.
- It is a regularizer against overfitting.

## 4.4 Loss function

The production v2 notebook uses **Dice loss only**:

```python
def dice_loss(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    probs_flat = probs.view(probs.size(0), -1)
    targets_flat = targets.view(targets.size(0), -1)
    intersection = (probs_flat * targets_flat).sum(dim=1)
    union = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()
```

Formula:

```
Dice = (2 * sum(p_i * y_i) + eps) / (sum(p_i) + sum(y_i) + eps)
Dice loss = 1 - mean(Dice over batch)
```

Where:

- `p_i = sigmoid(logit_i)` is the predicted probability.
- `y_i` is the binary ground truth.
- `eps = 1e-6` prevents division by zero.

The training Dice is **soft**: it uses probabilities, not thresholded 0/1 masks.

## 4.5 Why Dice only (and why the old BCE combination failed)

Flood pixels are rare. In the logged run, only about 4.87% of evaluated pixels were true flood pixels. A model that predicts all-dry would already achieve about 95.1% pixel accuracy.

### BCEWithLogitsLoss

Binary cross-entropy:

```
BCE = -mean( y * log(sigmoid(z)) + (1-y) * log(1 - sigmoid(z)) )
```

With `pos_weight`, the positive term is multiplied:

```
BCE_pos_weighted = -mean( w_pos * y * log(p) + (1-y) * log(1-p) )
```

Why it struggles alone:

- The vast majority of pixels are negative.
- The loss is dominated by easy dry pixels.
- An all-dry prediction can still have low average BCE.

### Dice loss

Dice directly measures overlap:

- If the prediction is empty and the label has flood, intersection is 0 and Dice is 0.
- If the prediction floods everything, the denominator grows and Dice drops.
- It is naturally less sensitive to the huge number of true negatives.

### The baseline mistake

The ResNet-18 baseline used:

```
BCE(pos_weight=9.0) + Dice
```

Both terms push the model toward predicting more positives. The positive weight 9 already compensates for imbalance, and Dice compensates again. The result was the "whole country turns red" over-prediction, low precision, and low IoU.

The v2 production model removed BCE entirely and used pure Dice. This forced compact, overlapping flood shapes.

## 4.6 Training loop, step by step

For each batch:

1. Move features and labels to GPU.
2. Forward pass under mixed precision:
   ```python
   with torch.amp.autocast("cuda"):
       logits = model(features)
       loss = dice_loss(logits, labels)
   ```
3. Zero gradients:
   ```python
   optimizer.zero_grad()
   ```
4. Scale loss and backpropagate:
   ```python
   scaler.scale(loss).backward()
   ```
5. Step optimizer through the scaler:
   ```python
   scaler.step(optimizer)
   scaler.update()
   ```
6. Track loss and IoU.

Optimizer:

```python
Adam(lr=1e-4, betas=(0.9, 0.999), eps=1e-8)
```

Scheduler:

```python
ReduceLROnPlateau(mode="max", factor=0.5, patience=2)
```

It monitors validation IoU. If IoU does not improve for 2 epochs, the learning rate is halved.

Mixed precision:

- Forward pass uses fp16 where safe.
- GradScaler keeps gradients stable in fp32.
- This reduces VRAM and speeds up training on T4 GPUs.

Multi-GPU:

```python
model = nn.DataParallel(model)
```

The batch size is 16, split across 2 T4 GPUs (8 per GPU).

## 4.7 Validation

At the end of each epoch:

- `model.eval()`
- `torch.no_grad()`
- Iterate the validation loader.
- Compute Dice loss and thresholded IoU.
- Step the scheduler on validation IoU.
- Save `latest.pt`.
- If validation IoU improves, save `best.pt`.

Checkpoint contents:

```python
{
    "model": state_dict,
    "optimizer": optimizer.state_dict(),
    "scaler": scaler.state_dict(),
    "scheduler": scheduler.state_dict(),
    "epoch": epoch,
    "global_step": step,
    "best_val_iou": best_iou,
    "model_config": {
        "in_channels": 6,
        "convlstm_hidden": 256,
        "dropout_p": 0.25,
        "backbone_name": "resnet34"
    }
}
```

Checkpoints are saved every 600 seconds and at the end of each epoch. The best validation checkpoint is also pushed to a Kaggle dataset.

## 4.8 Export to production

The final export strips training state and keeps only what inference needs:

```python
export = {
    "model_state_dict": ckpt["model"],
    "model_config": ckpt["model_config"],
    "epoch": ckpt["epoch"],
    "best_val_iou": ckpt["best_val_iou"],
}
torch.save(export, "/kaggle/working/final_model_v2.pkl")
```

`predict.py` loads exactly this format.

## 4.9 Actual v2 hyperparameters

| Parameter | Value in code |
|---|---|
| Epochs | 10 |
| Batch size | 16 |
| GPUs | 2x T4 via DataParallel |
| Optimizer | Adam |
| Initial LR | 1e-4 |
| Scheduler | ReduceLROnPlateau, mode max, factor 0.5, patience 2 |
| Loss | Pure Dice |
| Precision | AMP fp16 + GradScaler |
| Input | 4 x 6 x 128 x 128 |
| ConvLSTM hidden | 256 |
| Dropout | 0.25 |
| Backbone | ResNet-34 |
| Checkpoint interval | 600 s |
| Workers | 4 |

If the presentation asks "how many epochs", answer **10 for the v2 notebook in this repo**. The 30-epoch figure in `benchmark.md` does not match the code.

## 4.10 Expected presentation questions — training

**Q1. Why ResNet-34 instead of a plain CNN?**
A: A plain shallow CNN cannot extract multi-scale hydrological context. ResNet's residual blocks allow a deep network to train without vanishing gradients. ResNet-34 doubles the residual depth compared with ResNet-18 and gives about 21.8M parameters, enough to learn river basins, slopes, and land-cover interactions.

**Q2. What does the ResNet encoder actually learn?**
A: Early layers learn edges, texture, and radar contrast. Deeper layers learn larger structures: river channels, floodplain shape, urban/rural patterns, and terrain context.

**Q3. Why add ConvLSTM?**
A: Flooding is a temporal accumulation process. Two identical current images can have different flood risk depending on whether the previous weeks were dry or saturated. ConvLSTM carries a spatial memory across the four weeks.

**Q4. Why four weeks?**
A: It captures the antecedent moisture and rainfall accumulation leading into the forecast week. It is long enough for hydrological memory but short enough to keep the sequence manageable.

**Q5. What is the difference between CNN and ConvLSTM here?**
A: A CNN processes each week independently and has no memory. ConvLSTM processes the sequence and updates a hidden state at every week, so week 4's representation depends on weeks 1-3.

**Q6. Why a U-Net decoder instead of a simple upsampling layer?**
A: The bottleneck is only 4x4. Simple upsampling would produce blurry, low-detail masks. U-Net skip connections bring high-resolution encoder features back into the decoder, preserving sharp flood boundaries.

**Q7. Why Dice loss?**
A: Flood pixels are a small minority. BCE is dominated by easy dry pixels. Dice directly optimizes the overlap between predicted and true flood regions, which is exactly the quantity we care about.

**Q8. Why not BCE + Dice like the baseline?**
A: The baseline used `pos_weight=9` in BCE plus Dice. Both compensate for class imbalance, so the model was double-penalized for missing positives and over-predicted floods. Pure Dice removed that double correction.

**Q9. Why is BCE still worth explaining if you do not use it?**
A: It is the standard segmentation loss and the baseline's loss. You need to explain why you rejected it: class imbalance and double correction with Dice.

**Q10. Why mixed precision?**
A: fp16 forward/backward reduces VRAM and increases T4 throughput. GradScaler keeps the small gradients numerically stable.

**Q11. Why DataParallel?**
A: Kaggle provides 2x T4. DataParallel splits each batch across both GPUs, effectively giving 16 batch size and faster epochs. It is simple, though `DistributedDataParallel` would scale better.

**Q12. Why `ReduceLROnPlateau` on validation IoU?**
A: IoU is the metric we care about. If validation IoU stops improving, halving the learning rate lets the model refine instead of overshooting.

**Q13. What is the class imbalance ratio?**
A: In the logged evaluation, true flood pixels were about 4.87% of all evaluated pixels. That is roughly a 19.5:1 dry-to-flood ratio. This is why accuracy is misleading and Dice/IoU are used.

**Q14. How do you avoid overfitting?**
A: Temporal holdout, Dropout2d in the decoder, BatchNorm, data augmentation via varied years and seasons, and best-checkpoint selection on validation IoU. The 2022 test year is completely unseen.

**Q15. Why not use a transformer?**
A: A transformer is a valid alternative, but ConvLSTM is a strong inductive bias for spatial-temporal raster sequences, is lighter on memory for 128x128 maps, and was the architecture actually trained and benchmarked here.

**Q16. What is the weakness of Dice loss?**
A: It can be unstable early in training when predictions are near-empty, and it does not directly optimize pixel-wise calibration. The `eps` term helps, and validation IoU plus thresholded evaluation give a stable picture.

---

# PART 5 — Testing and evaluation

Files:

- `notebooks/training/05_test_v2.ipynb` — 2022 blind test.
- `notebooks/training/05a_test_w23_recent.ipynb` — special W23 inference.
- `src/evaluate.py` — operational pixel-level evaluation against GEE ground truth.

## 5.1 Two different tests

### Test A: 2022 blind holdout

This is the research benchmark.

- Test shards are the 2022 season.
- The model never saw 2022 during training.
- Predictions are thresholded at 0.5.
- Pixel-level TP/FP/FN/TN are accumulated across all patches.
- Metrics: precision, recall, Dice/F1, overall IoU, mean patch IoU.
- Outputs: `metrics.json`, `manifest.json`, probability `.npz`, and PNG visualisations.

### Test B: Operational W23 evaluation

This is the production smoke test.

`src/evaluate.py`:

1. Downloads a GEE ground-truth raster for a hardcoded date window.
2. Loads `predictions_masks.npz` and `inference_data.npz`.
3. For each patch bbox, reprojects the GT raster into a 128x128 patch with nearest-neighbour resampling.
4. Accumulates TP/FP/FN/TN.
5. Prints precision, recall, F1, IoU, accuracy.

The current hardcoded window:

```python
GT_START = "2026-09-02"
GT_END   = "2026-09-09"
```

To evaluate any other event, these dates must be edited.

## 5.2 The confusion matrix

For every pixel:

| | Predicted flood | Predicted dry |
|---|---|---|
| **Actual flood** | True Positive (TP) | False Negative (FN) |
| **Actual dry** | False Positive (FP) | True Negative (TN) |

- **TP**: correctly forecast flooded.
- **FP**: false alarm; predicted flood where it stayed dry.
- **FN**: missed flood; predicted dry where it flooded.
- **TN**: correctly predicted dry.

## 5.3 Metric formulas

### Precision

```
Precision = TP / (TP + FP)
```

Question answered: **When the model says "flood", how often is it right?**

High precision means few false alarms. Low precision causes warning fatigue and wasted evacuations.

### Recall / Sensitivity

```
Recall = TP / (TP + FN)
```

Question answered: **Of all real flood pixels, how many did the model catch?**

High recall means few missed floods. In life-safety systems, recall is usually the top priority because a false negative can be fatal.

### F1 / Dice score at threshold

```
F1 = 2 * Precision * Recall / (Precision + Recall)
```

This is the harmonic mean of precision and recall. For binary masks, the thresholded Dice coefficient is numerically the same as F1:

```
Dice = 2TP / (2TP + FP + FN)
```

Do not confuse this **evaluation Dice/F1** with the **soft Dice loss** used in training. The loss uses probabilities; the evaluation uses thresholded 0/1 masks.

### IoU / Jaccard

```
IoU = TP / (TP + FP + FN)
```

Question answered: **How well does the predicted flood shape overlap the true flood shape?**

IoU is stricter than Dice. For the same prediction, IoU is always lower than Dice. A 50% IoU is already a substantial overlap; it is not "half correct" in the intuitive sense.

### Accuracy

```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

Accuracy is included but should not be the headline metric. Because dry pixels dominate, an all-dry model can score very high accuracy while missing every flood.

## 5.4 The actual logged 2026 W23 run

From `docs/reports/historical_w23.log`:

```
Total Patches Evaluated  : 185
Total True Flood Pixels  : 147,671
Total Pred Flood Pixels  : 209,583

Precision : 0.5894  (58.9%)
Recall    : 0.8365  (83.7%)
Dice/F1   : 0.6916  (69.2%)
IoU       : 0.5285  (52.9%)
Accuracy  : 0.9636  (96.4%)
```

Derived confusion counts (approximately, from the printed ratios):

```
Total pixels = 185 * 128 * 128 = 3,031,040
TP ≈ 123,527
FP ≈  86,056
FN ≈  24,144
TN ≈ 2,797,313
```

Interpretation:

- Of 100 real flood pixels, the model caught about **84** and missed about **16**.
- Of 100 pixels it flagged as flood, about **59** were real and about **41** were false alarms.
- The intersection-over-union was about **53%**.
- Accuracy was **96.4%**, but an all-dry prediction would already score about **95.1%** because only 4.87% of pixels were flood. Accuracy is therefore not evidence of skill here.

Important caveat: this run's ground truth is W23, while the standard training target for inputs W19-W22 is W24 (see Section 0). Treat these numbers as an operational smoke test with a timing caveat, not as the clean 2022 benchmark.

## 5.5 The documented 2022 blind benchmark

From the project documentation:

```
Precision : 67.36%
Recall    : 83.65%
Dice/F1   : 74.62%
IoU       : 63.84%
Accuracy  : 96.36%
```

Interpretation:

- About 84 of every 100 real flood pixels were detected.
- About 67 of every 100 flood alerts were real.
- The predicted flood shape overlapped the true shape with 63.84% IoU.

Caveat: the repository does not contain a raw `metrics.json` for the 2022 run, so these numbers should be presented as the documented benchmark. If asked for proof, point to the evaluation notebooks, the report graphs, and the benchmark report. Do not mix them with the 2026 W23 log numbers.

## 5.6 Why recall is high but precision is lower

This is expected in an imbalanced flood segmentation problem:

- The model is optimized with Dice, which rewards catching the flood region.
- Missing a flood (FN) is heavily penalized because it reduces intersection.
- False alarms (FP) increase the denominator but are less catastrophic for Dice than a complete miss.
- Radar noise, wet sand, shadows, and residual speckle can look like water, so some false positives are physically ambiguous.

For a disaster-response product, this trade-off is usually acceptable: it is better to over-warn a dry village than to miss a flooded one. But precision still matters for credibility, which is why the project moved from weighted BCE + Dice to pure Dice.

## 5.7 Threshold choice

Both testing and production use:

```python
probability >= 0.5  -> flood
```

Why 0.5:

- It is the natural decision boundary for a sigmoid output.
- It gives a balanced precision/recall trade-off.
- Lowering it increases recall but also false alarms.
- Raising it increases precision but misses more floods.

If the operational priority changes, the threshold can be tuned on validation data. The current code uses 0.5 consistently.

## 5.8 Expected presentation questions — testing

**Q1. What is the difference between precision and recall in your problem?**
A: Precision is the fraction of predicted flood pixels that are actually flooded. Recall is the fraction of real flood pixels that the model caught. In a flood warning system, recall is the life-safety metric; precision is the credibility metric.

**Q2. Why is your recall higher than precision?**
A: Because Dice optimization and the severe class imbalance favour catching flood area. False positives are more tolerated than missed floods, but we still report precision to show the false-alarm cost.

**Q3. Why is accuracy 96% but IoU only 53%?**
A: About 95% of pixels are dry, so a trivial all-dry model already gets about 95% accuracy. Accuracy is dominated by true negatives. IoU only looks at the flood class and its union, so it exposes the real segmentation skill.

**Q4. What is a good IoU for flood segmentation?**
A: There is no universal threshold, but 50-65% is a strong result for a 7-day-ahead, 500 m, noisy SAR problem. The documented 2022 result is 63.84%, which is well above the baseline's 44.90%.

**Q5. Why use 0.5 threshold?**
A: It is the standard sigmoid decision boundary and gives a balanced precision/recall operating point. It can be tuned if the operational priority shifts toward recall or precision.

**Q6. Why not report only accuracy?**
A: Because it is misleading under class imbalance. An all-dry model scores about 95% accuracy but catches zero floods. Precision, recall, F1, and IoU are the meaningful metrics.

**Q7. How do you evaluate on a whole country?**
A: The country raster is split into 128x128 patches. Predictions and ground truth are compared pixel by pixel inside each patch, then TP/FP/FN/TN are summed across all patches. This gives a global pixel-level metric.

**Q8. What is the difference between overall IoU and mean patch IoU?**
A: Overall IoU pools all pixels across all patches, so large flood patches dominate. Mean patch IoU averages per-patch IoU, giving small patches equal weight. The test notebook reports both.

**Q9. What happens if a patch has no flood and no prediction?**
A: The test notebook excludes it from mean patch IoU because `TP + FP + FN = 0`. The training IoU function, however, can count an empty patch as IoU 1 because of the epsilon, which can inflate validation IoU. This is a known nuance.

**Q10. Why evaluate 2022 separately from 2026 W23?**
A: 2022 is a clean, unseen historical holdout used for the research benchmark. 2026 W23 is an operational smoke test of the live pipeline, with a known one-week label-timing caveat.

**Q11. How do you get ground truth for 2026?**
A: `evaluate.py` downloads the same GEE flood-label raster for the hardcoded W23 window (2026-09-02 to 2026-09-09). It uses the same SAR/JRC/permanent-water/slope/morphology logic as the training label.

**Q12. What are the main sources of error?**
A: SAR speckle and shadow, wet sand that looks dark, permanent water misclassification, 500 m mixed pixels, label noise from JRC/Sentinel-1 disagreement, and the one-week label alignment issue. These are the honest failure modes.

---

# PART 6 — Precision, Recall, and IoU explained for this exact problem

This section is written so you can explain it to a non-ML evaluator.

## 6.1 The setting

The model produces a 128x128 map of flood probabilities. At threshold 0.5, every pixel becomes:

```
1 = model thinks this pixel will be flooded
0 = model thinks this pixel will stay dry
```

The ground truth is a binary flood mask from satellite evidence.

There are only four possible outcomes per pixel:

```
                 reality: flood        reality: dry
pred: flood      TP (correct alarm)     FP (false alarm)
pred: dry        FN (missed flood)      TN (correct quiet)
```

## 6.2 Precision

```
Precision = TP / (TP + FP)
```

In this project:

- "Of all areas we warned will flood, how many actually flooded?"
- 58.94% in the logged W23 run means: for every 100 pixels flagged as flood, about 59 were real and 41 were false alarms.
- 67.36% in the documented 2022 run means: about 67 real for every 100 alerts.

Why it matters: precision protects credibility. If relief agencies receive too many false alarms, they may ignore the next warning.

## 6.3 Recall

```
Recall = TP / (TP + FN)
```

In this project:

- "Of all areas that actually flooded, how many did we warn about?"
- 83.65% means: for every 100 real flood pixels, about 84 were caught and 16 were missed.

Why it matters: recall protects lives. A missed flood is a false negative, and in disaster response that is the most dangerous error.

## 6.4 F1 / Dice

```
F1 = 2 * Precision * Recall / (Precision + Recall)
```

It is the harmonic mean. It is high only when both precision and recall are reasonably high. A model that catches everything but floods the whole country has high recall but low precision; F1 punishes that.

For binary masks, F1 equals the Dice coefficient at the same threshold:

```
Dice = 2TP / (2TP + FP + FN)
```

## 6.5 IoU

```
IoU = TP / (TP + FP + FN)
```

Think of two shapes:

- A = predicted flood area.
- B = actual flood area.

```
IoU = area(A ∩ B) / area(A ∪ B)
```

It answers: "How tightly does the predicted flood polygon hug the real flood polygon?"

Why IoU is stricter than Dice:

```
Dice = 2 * |A ∩ B| / (|A| + |B|)
IoU  = |A ∩ B| / |A ∪ B|
```

For the same overlap, IoU is always lower. Example: if the prediction is exactly half the true area and fully inside it, then intersection = 0.5, union = 1, IoU = 0.5, Dice = 2*0.5/(0.5+1) = 0.667.

## 6.6 Worked example from the logged run

Given:

```
Total pixels      = 3,031,040
True flood pixels = 147,671
Pred flood pixels = 209,583
Precision         = 0.5894
Recall            = 0.8365
```

Derive:

```
TP ≈ Recall * TrueFlood ≈ 0.8365 * 147,671 ≈ 123,527
FP ≈ PredFlood - TP ≈ 209,583 - 123,527 ≈ 86,056
FN ≈ TrueFlood - TP ≈ 147,671 - 123,527 ≈ 24,144
TN ≈ Total - TP - FP - FN ≈ 2,797,313
```

Check:

```
Precision = 123,527 / (123,527 + 86,056) ≈ 0.5894  ✓
Recall    = 123,527 / (123,527 + 24,144) ≈ 0.8365  ✓
IoU       = 123,527 / (123,527 + 86,056 + 24,144) ≈ 0.5285  ✓
Accuracy  = (123,527 + 2,797,313) / 3,031,040 ≈ 0.9636  ✓
```

## 6.7 The sentence to say in the viva

> "We evaluate pixel-level flood segmentation on a heavily imbalanced map. Recall tells us what fraction of the real flood we caught, precision tells us what fraction of our warnings were real, and IoU tells us how closely the predicted flood shape matches the observed shape. Accuracy is reported but not emphasized, because roughly 95% of pixels are dry, so an all-dry prediction would already look 95% accurate while missing every flood."

---

# PART 7 — Loss functions and architecture components in plain words

## 7.1 BCEWithLogitsLoss

**What it is:** Binary cross-entropy applied directly to raw logits.

**Formula:**

```
BCE = -mean( y * log(sigmoid(z)) + (1 - y) * log(1 - sigmoid(z)) )
```

**What it does:** For every pixel, it rewards the model for putting high probability on flood pixels and low probability on dry pixels. It is the standard binary classification loss.

**Problem here:** Flood pixels are rare. The loss is dominated by the huge number of easy dry pixels. The model can get a low average BCE by predicting mostly dry.

**`pos_weight`:** Multiplies the positive term. `pos_weight=9` tells the model "a missed flood costs 9 times more than a false alarm." This helps recall but can cause over-prediction if combined with Dice.

## 7.2 Dice loss

**What it is:** A soft overlap loss.

**Formula:**

```
Dice loss = 1 - (2 * sum(p * y) + eps) / (sum(p) + sum(y) + eps)
```

**What it does:** It measures how much the predicted probability mass overlaps the true flood mask. If the prediction is empty where there is flood, the numerator is 0 and the loss is 1. If the prediction matches the mask, the loss is near 0.

**Why it is used here:** It directly optimizes overlap and is much less dominated by true negatives than BCE. It produced compact flood shapes and fixed the "whole country turns red" failure.

**Weakness:** Early in training, when predictions are near zero, Dice gradients can be unstable. The `eps` term and a reasonable learning rate help.

## 7.3 Combined BCE + Dice

**Formula:**

```
Loss = BCE(pos_weight=9) + Dice
```

**Why the baseline used it:** To combine pixel-wise classification with shape overlap.

**Why it failed here:** Both terms compensate for class imbalance. `pos_weight=9` pushes toward more positives; Dice also pushes toward covering the flood. The combined effect double-corrected and caused massive over-prediction. The production model uses Dice only.

## 7.4 ResNet (Residual Network)

**What it is:** A deep convolutional network built from residual blocks.

**Residual block:**

```
output = ReLU( F(x) + x )
```

The input `x` is added to the transformed output `F(x)` through a shortcut. This lets gradients flow directly through the network.

**Why it matters:** Very deep plain CNNs suffer from vanishing gradients and degradation. Residual connections made 34, 50, 101+ layer networks trainable.

**ResNet-18 vs ResNet-34:**

- ResNet-18: 8 residual blocks, about 11.7M parameters.
- ResNet-34: 16 residual blocks, about 21.8M parameters.
- ResNet-34 has more capacity to learn complex terrain and hydrological context.

**In this project:** The ResNet-34 is the spatial encoder. It is run once per week. Its deepest feature map (`512 x 4 x 4`) goes into the ConvLSTM.

## 7.5 ConvLSTM

**What it is:** An LSTM where the matrix multiplications are replaced by convolutions.

**Why:** The hidden state is a spatial map, not a vector. Convolution preserves local spatial structure while adding temporal memory.

**Gates:**

```
i = sigmoid(conv([x_t, h_prev]))   input gate
f = sigmoid(conv([x_t, h_prev]))   forget gate
o = sigmoid(conv([x_t, h_prev]))   output gate
g = tanh(conv([x_t, h_prev]))      candidate memory
c_t = f * c_prev + i * g           new cell state
h_t = o * tanh(c_t)                new hidden state
```

**Intuition:** The cell state `c` is the model's hydrological memory. The forget gate decides how much past water/rain memory to keep. The input gate decides how much new weekly evidence to write. The output gate decides what part of the memory to expose to the decoder.

**In this project:** Four weekly bottleneck maps are fed sequentially. The final hidden state summarizes the four-week evolution.

## 7.6 Encoder-decoder

**Encoder:** Compresses the input into a small, high-level representation.

**Decoder:** Expands that representation back to the original resolution.

**Why:** The encoder learns "what is here and what happened over time"; the decoder turns that into a pixel-level flood map.

## 7.7 U-Net decoder and skip connections

**What it is:** An encoder-decoder with direct links from encoder stages to matching decoder stages.

**Why:** The bottleneck is tiny (`4x4`), so fine spatial detail is lost. Skip connections copy high-resolution features (`c1`, `l1`, `l2`, `l3`) into the decoder.

**In this project:** The skip connections preserve riverbanks, narrow channels, field boundaries, and road networks that would otherwise be blurred by downsampling.

## 7.8 BatchNorm, ReLU, Dropout2d, upsampling, 1x1 conv, sigmoid

| Component | Plain-English job |
|---|---|
| BatchNorm | Normalizes feature activations per batch, stabilizes and speeds up training. |
| ReLU | Keeps positive activations, zeroes negatives; adds non-linearity. |
| Dropout2d | Randomly drops entire feature channels during training to prevent over-reliance and overfitting. |
| Bilinear upsample | Smoothly enlarges a feature map, e.g. 4x4 -> 8x8 -> 16x16 -> 32x32 -> 64x64 -> 128x128. |
| 3x3 convolution | Learns local spatial patterns; padding preserves size. |
| 1x1 convolution | Mixes channels without changing spatial size; used for the final 16 -> 1 logit map. |
| Sigmoid | Converts a logit into a 0-1 flood probability. |
| Logit | The raw model output before sigmoid. |

## 7.9 The architecture in one paragraph

> "A ResNet-34 encoder looks at each of the four weekly satellite patches and extracts spatial features. The four deepest feature maps are passed through a ConvLSTM, which learns how rainfall and water accumulated over the four weeks. A U-Net decoder then upsamples that temporal summary back to 128x128, using skip connections from the encoder to keep sharp boundaries. The output is one flood-probability map for the forecast week."

---

# PART 8 — The autonomous production pipeline in `src/`

Files:

```
src/__init__.py
src/config.py       path resolution and environment configuration
src/trigger.py      one-shot Sentinel-1 monitor and orchestrator
src/preprocess.py   downloads 4 weeks from GEE, extracts patches, writes inference_data.npz
src/predict.py      loads model, runs inference, saves masks and polygons
src/evaluate.py     downloads GT and computes precision/recall/IoU
src/upload.py       sends polygons to the LittleLife backend
src/model.py        architecture definitions (incomplete standalone fragment)
```

## 8.1 End-to-end flow

```mermaid
flowchart TD
    T["trigger.py<br/>query latest Sentinel-1 date"] --> C{"new date > last processed?"}
    C -->|no| STOP["exit: no new data"]
    C -->|yes| P["preprocess.py<br/>download W-3..W, extract patches"]
    P --> I["predict.py<br/>model inference + 0.5 threshold"]
    I --> M["predictions_masks.npz<br/>for evaluation"]
    I --> J["predictions.json<br/>GeoJSON polygons"]
    J --> U["upload.py<br/>clean, batch, POST to API"]
    U --> S["save last_processed_s1_date.json"]
```

## 8.2 `config.py`

It resolves paths relative to the repository, so scripts work whether launched from the repo root or from `src/`.

Defaults:

```
MODEL_PATH        models/final_model_v2.pkl
STATS_PATH        configs/band_stats.json
PATCH_INDEX_PATH  configs/patch_geo_index.json
TRACKING_FILE     configs/last_processed_s1_date.json
DATA_RAW_DIR      data/raw
DATA_PROCESSED_DIR data/processed
```

Environment overrides:

```
LITTLELIFE_MODEL_PATH
LITTLELIFE_STATS_PATH
LITTLELIFE_PATCH_INDEX
LITTLELIFE_TRACKING_FILE
LITTLELIFE_DATA_RAW
LITTLELIFE_DATA_PROCESSED
LITTLELIFE_API_BASE
LITTLELIFE_INGEST_KEY
```

Model and API constants:

```
MODEL_VERSION             convlstm-unet-v3
CONFIDENCE_FLOOR          0.01
INFERENCE_THRESHOLD       0.5
MAX_TILES_PER_BATCH       500
MAX_BODY_BYTES            5,000,000
PAUSE_BETWEEN_BATCHES_SEC 0.25
FORECAST_HORIZON_HOURS    48
```

Important: the model forecasts a weekly map, but `FORECAST_HORIZON_HOURS` is 48. If the backend uses `valid_until` for "current" predictions, the published validity window is shorter than the model's true horizon. Raise this to 168 hours if you want the API window to match a 7-day forecast.

## 8.3 `trigger.py`

### What it does

1. Initializes Earth Engine with project `fyp-flood-model`.
2. Queries the latest Sentinel-1 scene over Pakistan:

```python
latest = (ee.ImageCollection('COPERNICUS/S1_GRD')
          .filterBounds(pakistan)
          .filter(ee.Filter.eq('instrumentMode', 'IW'))
          .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
          .sort('system:time_start', False)
          .first())
ts = latest.get('system:time_start').getInfo()
return datetime.utcfromtimestamp(ts / 1000.0)
```

3. Reads the last processed date from `configs/last_processed_s1_date.json`.
4. If `latest <= last`, exits.
5. Otherwise runs, in order:

```python
run([py, "preprocess.py", latest.isoformat()], "Phase 1 — Preprocess")
run([py, "predict.py"],                          "Phase 2 — Predict")
run([py, "upload.py"],                         "Phase 3 — Upload")
save_last_processed(latest)
```

### Important operational facts

- It is a **single poll**, not a daemon. Schedule it externally.
- `FORCE_DATE = None` in the file. To reproduce the historical W23 run, set `FORCE_DATE = "2026-09-02"`.
- The tracking file is only updated after all three phases succeed. If upload fails, the next run retries the same date.
- `subprocess.run(..., check=False)` plus a manual return-code check means a failed phase raises `RuntimeError` and aborts the pipeline.
- It does not pass the forecast date to `upload.py`. Because `upload.py` is invoked as a script, its `__main__` uses `datetime.now(timezone.utc)` as `valid_from`, not the satellite/forecast date. This is an important mismatch if you need the API window to reflect the forecast issue time.

### Manual historical test

```python
FORCE_DATE = "2026-09-02"
```

Then:

```bash
python src/trigger.py
```

## 8.4 `preprocess.py`

### What it does

1. Initializes Earth Engine.
2. Reads `latest_date` from `sys.argv[1]`.
3. Builds four week-start dates:

```python
week_starts = [
    latest_date - timedelta(days=28 - i * 7)
    for i in range(4)
]
```

For `latest_date = 2026-09-02`, this is:

```
2026-08-05, 2026-08-12, 2026-08-19, 2026-08-26
```

4. For each week, builds the same 11-band composite as the GEE JavaScript.
5. Downloads it with `geemap.download_ee_image(..., scale=500, crs="EPSG:4326")` to `data/raw/week_i.tif`.
6. Loads `configs/band_stats.json`.
7. Reads each TIFF into an 11-band dictionary.
8. Extracts valid 128x128 patches with the same QA and Pakistan filters.
9. Keeps only patch positions shared by all four weeks.
10. Stacks features to `(4, 6, 128, 128)`.
11. Z-scores each band with training statistics.
12. Forces outside-Pakistan pixels to 0.
13. Computes each patch bbox in lon/lat from the raster transform.
14. Saves `data/processed/inference_data.npz` with:

```
keys:     (N,) string "row_col"
bboxes:   (N, 4) [min_lon, min_lat, max_lon, max_lat]
features: (N, 4, 6, 128, 128) float32
```

### Important operational facts

- The raw cache filenames are fixed (`week_0.tif` ... `week_3.tif`). They do **not** include the date. If the files already exist, the script will reuse them even for a different date. Clear `data/raw` before a new run, or change the naming to include the week start.
- The label band is downloaded but not used as a feature. This is correct for inference.
- The script uses the last week's `pk_mask` to zero outside-Pakistan pixels.
- The actual run extracted 185 valid patches per week and 185 shared sequences.

### Manual run

```bash
python src/preprocess.py 2026-09-02
```

## 8.5 `predict.py`

### What it does

1. Loads `inference_data.npz`.
2. Selects CUDA if available.
3. Loads the checkpoint:

```python
ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
MODEL_CONFIG = ckpt["model_config"]
model = FloodForecastModel(**MODEL_CONFIG).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
```

4. Runs inference in batches of 8:

```python
logits = model(feat)
probs = torch.sigmoid(logits).cpu().numpy()[:, 0]
preds = (probs >= 0.5).astype(np.uint8)
```

5. Saves raw masks:

```
data/processed/predictions_masks.npz
  masks: (N, 128, 128) uint8
```

6. Polygonizes each patch:

```python
tfm = rasterio.transform.from_bounds(
    min_lon, min_lat, max_lon, max_lat, 128, 128
)
shapes_iter = rasterio.features.shapes(
    prob_map, mask=pred_mask, transform=tfm
)
```

7. Cleans geometries with Shapely:

```python
make_valid()
force_2d()
set_precision(1e-6)
```

8. Keeps only valid, non-empty, positive-area Polygons.
9. Computes confidence:

```python
conf = float(prob_map[pred_mask == 1].mean())
```

10. Saves `data/processed/predictions.json`:

```json
[
  {
    "boundary": { "type": "Polygon", "coordinates": [[[...]]] },
    "confidence_score": 0.8421
  }
]
```

### Important operational facts and caveats

- **Polygon fragmentation:** `rasterio.features.shapes` is given the float `prob_map` as the source and `pred_mask` as the mask. It groups regions by equal source value, so every distinct probability value can become a separate polygon. In the logged run this produced **112,169 polygons from 185 patches**. If you want compact contiguous flood regions, pass `pred_mask` as the source instead of `prob_map`.
- **Confidence is patch-level:** the mean is computed over all predicted pixels in the patch and assigned to every polygon from that patch. It is not a per-polygon mean.
- **Confidence floor:** polygons with `conf < 0.01` are dropped before saving. The backend also enforces a 0.01 floor.
- **Threshold:** 0.5 is hardcoded in `main`.
- **No flood:** if `pred_mask.sum() == 0`, the patch is skipped in the polygon output but its all-zero mask is still saved for evaluation.
- **`model.py`:** it is not a complete script. Use `predict.py` as the executable architecture source.

### Manual run

```bash
python src/predict.py
```

## 8.6 `evaluate.py`

### What it does

1. Initializes Earth Engine.
2. Downloads the ground-truth flood label for the hardcoded window if `gt_w23.tif` is not cached.
3. Loads `predictions_masks.npz` and `inference_data.npz`.
4. For each patch:
   - Builds a destination transform from the patch bbox.
   - Reprojects the country GT raster into a 128x128 patch with nearest-neighbour resampling.
   - Flattens prediction and GT.
   - Accumulates TP, FP, FN, TN.
5. Computes:

```python
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
f1        = 2 * precision * recall / (precision + recall)
iou       = TP / (TP + FP + FN)
accuracy  = (TP + TN) / (TP + TN + FP + FN)
```

### Important operational facts

- The GT dates are hardcoded to `2026-09-02` to `2026-09-09`. Change them to evaluate another event.
- The GT is built with the same GEE logic as training: SAR < -16 dB, JRC monthly water, permanent-water removal, slope < 15, morphological opening.
- Accuracy includes outside-Pakistan pixels inside each patch bbox, which are dry in both prediction and GT. This inflates accuracy. Prefer IoU and recall for the real story.

### Manual run

```bash
python src/evaluate.py
```

## 8.7 `upload.py`

### What it does

1. Loads `predictions.json`.
2. Cleans each prediction:

```
confidence_score must be finite and in [0, 1]
confidence_score must be >= 0.01
boundary must parse as a Shapely geometry
geometry must become one or more valid 2D Polygons
duplicates (same WKB + confidence) are dropped
```

3. Batches:

```
at most 500 tiles per request
at most 5,000,000 bytes per request
0.25 s pause between requests
```

4. Sends:

```http
POST /api/v1/internal/flood-predictions
X-Internal-Service-Key: <secret>
Content-Type: application/json
```

Body:

```json
{
  "model_version": "convlstm-unet-v3",
  "valid_from": "2026-09-02T00:00:00Z",
  "valid_until": "2026-09-04T00:00:00Z",
  "tiles": [
    {
      "boundary": { "type": "Polygon", "coordinates": [[[...]]] },
      "confidence_score": 0.8421
    }
  ]
}
```

5. Checks every response:

```
HTTP 201 required
len(ingested) + skipped == number of tiles sent
if skipped == sent, fail loudly
```

6. Stops on the first error and does **not** auto-retry.

### Why no retry

The ingestion guide states there is no idempotency key. If a request times out, you do not know whether it was stored. Blindly re-sending can create duplicate hazard zones. The client therefore fails and leaves the tracking file unchanged, so the next scheduled run can decide what to do.

### Security

The API key is read from `LITTLELIFE_INGEST_KEY`. It is never hardcoded in the committed code. `kaggle.json` and secrets must not be committed.

### Backend behaviour you must know

From `docs/reports/ML_INGESTION_GUIDE.md`:

- The server stores `confidence_score` and computes `risk_level` itself:
  - `< 0.34` -> low
  - `< 0.67` -> medium
  - `>= 0.67` -> high
- Tiles below `0.01` are skipped and not stored.
- Citizens are only shown `medium` or above.
- A `201` response echoes the ingested tiles.
- A non-`201` response stores nothing from that request.
- Bad geometry can break map requests for everyone, which is why `make_valid`, `force_2d`, and Polygon splitting matter.
- The server does not de-duplicate. The client de-duplicates before sending.

### Important operational facts

- When run directly, `valid_from` is `datetime.now(timezone.utc)` and `valid_until` is +48 hours. The model's horizon is one week, so consider raising `FORECAST_HORIZON_HOURS` to 168 if the API is meant to represent the full weekly forecast.
- `trigger.py` invokes `python upload.py`, so the same "now + 48h" behaviour applies.
- The `/healthz` health check uses `API_BASE`. In the `config` import branch, `API_BASE` is not imported, so this can raise a `NameError`. It is caught by the broad `except Exception`, so the upload still proceeds, but the health check is unreliable. Define `API_BASE` in that branch or build it from `URL`.

### Manual run

```bash
set LITTLELIFE_API_BASE=http://localhost:8080
set LITTLELIFE_INGEST_KEY=your-internal-service-key
python src/upload.py
```

On PowerShell:

```powershell
$env:LITTLELIFE_API_BASE="http://localhost:8080"
$env:LITTLELIFE_INGEST_KEY="your-internal-service-key"
python src/upload.py
```

## 8.8 The actual files produced by the logged run

```
data/raw/week_0.tif ... week_3.tif
data/processed/inference_data.npz
data/processed/predictions_masks.npz
data/processed/predictions.json
data/processed/gt_w23.tif
configs/last_processed_s1_date.json
```

Logged values:

```
185 valid patches per week
185 shared sequences
185 prediction masks
112,169 flood polygons
GT window: 2026-09-02 to 2026-09-09
```

## 8.9 Expected presentation questions — production pipeline

**Q1. How does the system know when to run?**
A: `trigger.py` queries GEE for the latest Sentinel-1 acquisition over Pakistan and compares it with the date in `last_processed_s1_date.json`. If the satellite date is newer, it runs preprocess, predict, and upload. It is a one-shot poll, so it must be scheduled externally.

**Q2. Why Sentinel-1 as the trigger?**
A: Sentinel-1 is the all-weather SAR source that detects water. A new pass means new observable evidence. CHIRPS updates daily, but the SAR pass is the meaningful trigger for a new flood map.

**Q3. What happens if there is no new satellite pass?**
A: The pipeline exits without doing work. This avoids duplicate predictions and unnecessary GEE downloads.

**Q4. What happens if one phase fails?**
A: `trigger.py` raises and exits non-zero. The tracking date is not advanced, so the next run retries the same date. This is safer than silently marking a failed run as complete.

**Q5. What are the four operational phases?**
A: Preprocess downloads four weeks and builds normalized sequences. Predict runs the model, thresholds at 0.5, and polygonizes. Evaluate is a separate validation script. Upload cleans geometries and sends batches to the API.

**Q6. How are polygons created from the probability map?**
A: `rasterio.features.shapes` traces connected regions on the probability grid, then Shapely repairs and validates the geometry. Each polygon is converted to a GeoJSON boundary.

**Q7. What is `confidence_score`?**
A: It is the mean predicted flood probability over the pixels in the predicted flood region. The backend maps it to low/medium/high risk: below 0.34 low, below 0.67 medium, 0.67+ high.

**Q8. Why does the API only show medium and high zones to citizens?**
A: To avoid low-confidence noise. The backend stores low-confidence tiles for admin/analysis, but citizens see only zones at medium or above.

**Q9. Why batch at 500 tiles and 5 MB?**
A: The API hard-limits 500 tiles per request. About 5 MB keeps request/response time reasonable and avoids gateway timeouts. The client pauses 0.25 s between batches.

**Q10. What happens if a batch is rejected?**
A: The client stops immediately. A non-201 response means nothing from that batch was stored. The tracking date is not advanced, so the run can be investigated and retried deliberately.

**Q11. Why not retry automatically on timeout?**
A: The API has no idempotency key. A timeout is ambiguous: the batch may or may not have been stored. Automatic retry can create duplicate hazard zones. The safe policy is to fail and investigate.

**Q12. How do you prevent bad geometry from breaking the map?**
A: The client runs `make_valid`, `force_2d`, and `set_precision`, splits MultiPolygons into Polygons, drops empty/degenerate shapes, checks lon/lat bounds, and de-duplicates before sending.

**Q13. What is the biggest production risk in the current code?**
A: The fixed raw-week cache names and the one-week label alignment. The cache can silently reuse stale weeks for a new date, and the W23 evaluation is not aligned with the standard training target. Both should be fixed before calling the system fully autonomous.

**Q14. How would you monitor the system?**
A: Track the GEE latest date, number of valid patches, inference threshold output, polygon count, upload stored/skipped counts, API latency, and the fraction of tiles above 0.67. A sudden drop in patches or a jump in skipped tiles is an alarm.

**Q15. Is the pipeline truly autonomous?**
A: It is automated end-to-end once triggered, but `trigger.py` itself is one-shot. You still need an external scheduler, GEE credentials, the API key, and a model file. It is better described as "scheduled automation" than a self-running daemon.

---

# PART 9 — How to run everything

## 9.1 Environment

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
earthengine authenticate
```

## 9.2 Set the API key

PowerShell:

```powershell
$env:LITTLELIFE_API_BASE="http://localhost:8080"
$env:LITTLELIFE_INGEST_KEY="your-internal-service-key"
```

## 9.3 Full automated run

```bash
python src/trigger.py
```

## 9.4 Step-by-step run

```bash
python src/preprocess.py 2026-09-02
python src/predict.py
python src/upload.py
python src/evaluate.py
```

## 9.5 Historical W23 reproduction

1. Set `FORCE_DATE = "2026-09-02"` in `src/trigger.py`.
2. Clear `data/raw` if the cached weeks are from a different run.
3. Run `python src/trigger.py`.
4. Run `python src/evaluate.py`.

## 9.6 Expected runtime and artifacts

- GEE download: about 40-60 seconds per week in the logged run (132 tiles per week).
- Patch extraction: a few seconds to a minute per week, depending on disk.
- Inference: 185 patches on CPU in the logged run; GPU is faster.
- Outputs: `inference_data.npz`, `predictions_masks.npz`, `predictions.json`, `gt_w23.tif`.

---

# PART 10 — Final presentation cheat sheet

## 10.1 The 60-second explanation

> "We forecast flood inundation for Pakistan one week ahead. We use Google Earth Engine to build weekly 11-band composites from Sentinel-1 radar, CHIRPS rainfall, SRTM elevation and slope, ESA land cover, and JRC water history. Each file contains six model features, a future flood label, and QA masks. We split the country into 128x128 patches at 500 m, filter out border and low-quality patches, z-score using training-year statistics only, and stack four consecutive weeks. The tensors are sharded, uploaded to Kaggle, and used to train a ResNet-34 encoder with a ConvLSTM temporal bottleneck and a U-Net decoder. The model is trained with pure Dice loss to handle extreme class imbalance and avoid the baseline's over-prediction. We test on the unseen 2022 mega-flood and report precision, recall, F1, and IoU. The production pipeline then monitors Sentinel-1, downloads four weeks, runs inference, polygonizes the flood map, and uploads the zones to the LittleLife backend."

## 10.2 Numbers to remember

| Item | Value |
|---|---|
| Forecast horizon | 1 week (4 input weeks -> next weekly map) |
| Spatial resolution | 500 m |
| Patch size | 128 x 128 (~64 km x 64 km) |
| Input tensor | 4 x 6 x 128 x 128 |
| Feature bands | VV, VH, Rainfall, Elevation, Slope, LandCover |
| Label bands | FloodLabel_1w + 3 QA + country mask |
| Train years | 2016-2021, 2024-2025 |
| Validation year | 2023 |
| Test year | 2022 |
| Architecture | ResNet-34 + ConvLSTM + U-Net decoder |
| ConvLSTM hidden | 256 |
| Loss | Pure Dice |
| Optimizer | Adam, lr 1e-4 |
| Scheduler | ReduceLROnPlateau, patience 2 |
| Epochs in v2 notebook | 10 |
| Batch size | 16 (2x T4) |
| Inference threshold | 0.5 |
| API floor | 0.01 |
| API batch | 500 tiles / ~5 MB |
| API window | 48 hours as configured |
| Documented 2022 benchmark | P 67.36%, R 83.65%, F1 74.62%, IoU 63.84% |
| Logged 2026 W23 smoke test | P 58.94%, R 83.65%, F1 69.16%, IoU 52.85% |

## 10.3 The three sentences that answer almost any metric question

1. **Recall** answers: "Did we catch the flood?" It is the life-safety metric.
2. **Precision** answers: "Are we crying wolf?" It is the credibility metric.
3. **IoU** answers: "Does the predicted shape match the real flood shape?" It is the spatial-accuracy metric.

## 10.4 The three caveats an honest presenter should mention

1. The 2026 W23 operational run has a one-week label-timing misalignment relative to standard training; the 2022 blind test is the clean benchmark.
2. The pipeline's raw-week cache uses fixed filenames, so it can reuse stale data unless `data/raw` is cleared.
3. The current polygonizer fragments the probability map into many tiny polygons because it passes float probabilities to `rasterio.features.shapes`; using the binary mask would produce cleaner zones.

## 10.5 Final summary

The project is a complete remote-sensing-to-API pipeline:

```
GEE acquisition
  -> 11-band weekly composites
  -> QA-filtered 128x128 patches
  -> leakage-free z-score normalization
  -> 4-week tensors
  -> Kaggle-backed training
  -> ResNet-34 + ConvLSTM + U-Net
  -> pure Dice optimization
  -> 0.5-threshold segmentation
  -> GeoJSON polygons
  -> batched ingestion into LittleLife
```

The strongest engineering decisions are:

- real Pakistan polygon instead of a bounding box,
- all-weather SAR instead of optical,
- permanent-water and slope filtering for cleaner labels,
- train-only normalization statistics,
- temporal year-based train/val/test split,
- pure Dice loss for class imbalance,
- worker-partitioned sharded streaming,
- and a complete operational path from satellite pass to backend hazard zones.

The most important things to fix next are:

- date-stamped raw cache filenames,
- explicit label-alignment bookkeeping between training, W23 testing, and production,
- binary-mask polygonization,
- per-polygon confidence instead of patch-mean confidence,
- matching the API validity window to the weekly horizon,
- and a proper scheduler/monitor around `trigger.py`.

---

## Appendix A — Exact band order

| Index | Band | Role |
|---|---|---|
| 0 | VV | feature |
| 1 | VH | feature |
| 2 | Rainfall | feature |
| 3 | Elevation | feature |
| 4 | Slope | feature |
| 5 | LandCover | feature |
| 6 | FloodLabel_1w | label |
| 7 | QA_SAR | QA |
| 8 | QA_Rain | QA |
| 9 | QA_Label | QA |
| 10 | QA_InPakistan | country mask |

## Appendix B — File and artifact map

```
gee/01_gee_full_export.js               historical 2016-2026 export
gee/01a_gee_recent_update_export.js     recent 2026 update export
notebooks/training/02_preprocess_v2.ipynb
notebooks/training/03_migrate_to_kaggle_v2.ipynb
notebooks/training/04_train_v2.ipynb
notebooks/training/05_test_v2.ipynb
notebooks/training/02a_preprocess_recent_weeks.ipynb
notebooks/training/02a_preprocess_test_w23.ipynb
configs/band_stats.json                 training-only z-score stats
configs/patch_geo_index.json            row_col -> lon/lat bbox
configs/last_processed_s1_date.json     trigger watermark
models/final_model_v2.pkl               exported inference checkpoint
data/raw/week_0..3.tif                  cached GEE weekly composites
data/processed/inference_data.npz       keys, bboxes, features
data/processed/predictions_masks.npz    binary masks for evaluation
data/processed/predictions.json         GeoJSON polygons for API
data/processed/gt_w23.tif               cached ground truth
src/trigger.py                          one-shot Sentinel-1 monitor
src/preprocess.py                       GEE download + patch extraction
src/predict.py                          inference + polygonization
src/evaluate.py                         GT download + metrics
src/upload.py                           API ingestion client
src/config.py                           paths and constants
src/model.py                            architecture fragment
```

## Appendix C — Glossary

| Term | Meaning |
|---|---|
| GEE | Google Earth Engine |
| SAR | Synthetic Aperture Radar |
| VV | Vertical transmit, vertical receive |
| VH | Vertical transmit, horizontal receive |
| CHIRPS | Climate Hazards Group InfraRed Precipitation with Station data |
| SRTM | Shuttle Radar Topography Mission digital elevation model |
| JRC | Joint Research Centre Global Surface Water dataset |
| QA | Quality assurance / data availability flag |
| Patch | 128x128 pixel crop of the country raster |
| Shard | Compressed `.npz` file containing many training samples |
| Logit | Raw model output before sigmoid |
| Dice | Overlap coefficient, also used as a loss |
| IoU | Intersection over Union / Jaccard index |
| TP/FP/FN/TN | True positive, false positive, false negative, true negative |
| ConvLSTM | Convolutional Long Short-Term Memory |
| U-Net | Encoder-decoder with skip connections |
| AMP | Automatic mixed precision |
| DataParallel | PyTorch multi-GPU data parallelism |
| GeoJSON | JSON format for geographic geometries |
| RFC 3339 | Timestamp format required by the ingestion API |
