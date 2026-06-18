"""
preprocess.py  —  Faithful port of 02a_preprocess_recent_weeks.ipynb
=======================================================================
Downloads 4 weekly GEE composites (weeks T-4 to T-1) in the EXACT same
11-band format as the training TIFs, then extracts 128×128 patches
using the EXACT same QA filters and normalization as the training pipeline.

TIF band order (11 bands — matching 01a_gee_recent_update_export.js):
  0  VV
  1  VH
  2  Rainfall
  3  Elevation
  4  Slope
  5  LandCover
  6  FloodLabel_1w   ← NOT used as feature; included to match TIF format
  7  QA_SAR
  8  QA_Rain
  9  QA_Label
  10 QA_InPakistan

Patch filter (from 02a_preprocess_recent_weeks.ipynb):
  MIN_QA_COVERAGE  = 0.90  → QA_SAR, QA_Rain, QA_Label all ≥ 0.90
  MIN_PK_COVERAGE  = 0.90  → QA_InPakistan ≥ 0.90

Normalization (z-score, from training stats in band_stats.json):
  1. Set pixels where value == NODATA (-9999) → 0
  2. feature = (feature - mean) / std          ← training stats
  3. Pixels where QA_InPakistan == 0 → 0

Saved to temp_processed/inference_data.npz:
  keys    : (N,)   string patch keys  "row_col"
  bboxes  : (N, 4) [min_lon, min_lat, max_lon, max_lat] in EPSG:4326
  features: (N, 4, 6, 128, 128)  float32  T=4 timesteps, C=6 feature bands
"""

from __future__ import annotations

import os, sys, json, gc
import numpy as np
import rasterio
from datetime import datetime, timedelta

# Local-only mode: use cached week_0..week_3.tif and do not touch Earth Engine.
# Usage: python preprocess.py 2026-09-02 --local
LOCAL_MODE = (
    "--local" in sys.argv
    or os.environ.get("LITTLELIFE_LOCAL_RAW", "").strip().lower() in {"1", "true", "yes"}
)

if not LOCAL_MODE:
    import ee
    import geemap
    # ── Earth Engine ──────────────────────────────────────────────────────────
    try:
        ee.Initialize(project='fyp-flood-model')
    except Exception as e:
        print(f"EE init failed: {e}")
        raise

# ── Paths & Config ────────────────────────────────────────────────────────────
try:
    from config import DATA_RAW_DIR, DATA_PROCESSED_DIR, STATS_PATH
    RAW_DIR    = str(DATA_RAW_DIR)
    OUT_DIR    = str(DATA_PROCESSED_DIR)
    STATS_FILE = str(STATS_PATH)
except ImportError:
    RAW_DIR    = os.environ.get("RAW_DIR", "data/raw" if os.path.exists("data") else "temp_raw_tiffs")
    OUT_DIR    = os.environ.get("OUT_DIR", "data/processed" if os.path.exists("data") else "temp_processed")
    STATS_FILE = os.environ.get("STATS_FILE", "configs/band_stats.json" if os.path.exists("configs/band_stats.json") else "../band_stats.json")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# ── Constants matching notebooks ──────────────────────────────────────────────
PATCH_SIZE      = 128
MIN_QA_COVERAGE = 0.90
MIN_PK_COVERAGE = 0.90
NODATA_SENTINEL = -9999
TEMPORAL_STEPS  = 4

# TIF band order — MUST match 01a_gee_recent_update_export.js buildWeeklyComposite()
BAND_ORDER = [
    "VV", "VH", "Rainfall",
    "Elevation", "Slope", "LandCover",
    "FloodLabel_1w",
    "QA_SAR", "QA_Rain", "QA_Label",
    "QA_InPakistan"
]
FEATURE_BANDS    = ["VV", "VH", "Rainfall", "Elevation", "Slope", "LandCover"]
QA_BANDS         = ["QA_SAR", "QA_Rain", "QA_Label"]
COUNTRY_MASK_BAND = "QA_InPakistan"

# ── GEE region ────────────────────────────────────────────────────────────────
if not LOCAL_MODE:
    PAKISTAN_GEOM = (ee.FeatureCollection('USDOS/LSIB_SIMPLE/2017')
                     .filter(ee.Filter.eq('country_na', 'Pakistan'))
                     .geometry()
                     .simplify(maxError=1000))
    EXPORT_REGION = PAKISTAN_GEOM.bounds()

    # ── Static layers (computed once — same as JS) ────────────────────────────
    srtm         = ee.Image('USGS/SRTMGL1_003').select('elevation')
    elevNorm     = srtm.divide(8611).clamp(0, 1).rename('Elevation').unmask(0)
    slopeRaw     = ee.Terrain.slope(srtm)
    slopeNorm    = slopeRaw.divide(60).clamp(0, 1).rename('Slope').unmask(0)
    landCoverNorm = (ee.ImageCollection('ESA/WorldCover/v200')
                     .filterBounds(EXPORT_REGION).first().select('Map')
                     .subtract(10).divide(90).clamp(0, 1).rename('LandCover').unmask(0))
    jrcOccurrence = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence')
    permWaterMask = jrcOccurrence.gte(80).unmask(0)
    countryMask   = ee.Image.constant(1).clip(PAKISTAN_GEOM).unmask(0).rename('QA_InPakistan')

# ── GEE functions — exact copy of 01a_gee_recent_update_export.js ─────────────
def get_sar(start, end):
    s1 = (ee.ImageCollection('COPERNICUS/S1_GRD')
          .filterBounds(EXPORT_REGION).filterDate(start, end)
          .filter(ee.Filter.eq('instrumentMode', 'IW'))
          .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
          .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
          .select(['VV', 'VH']))
    hasData = s1.size().gt(0)
    def speckle(img):
        vv = img.select('VV').focal_median(radius=3, kernelType='circle', units='pixels')
        vh = img.select('VH').focal_median(radius=3, kernelType='circle', units='pixels')
        return vv.rename('VV').addBands(vh.rename('VH')).copyProperties(img, ['system:time_start'])
    median = ee.Image(ee.Algorithms.If(hasData, s1.map(speckle).median(),
                       ee.Image.constant([0, 0]).rename(['VV', 'VH'])))
    vvNorm = median.select('VV').add(25).divide(25).clamp(0, 1).rename('VV')
    vhNorm = median.select('VH').add(30).divide(25).clamp(0, 1).rename('VH')
    return {
        'image': vvNorm.addBands(vhNorm).unmask(0),
        'qa':    ee.Image(ee.Algorithms.If(hasData, ee.Image.constant(1), ee.Image.constant(0))).rename('QA_SAR')
    }

def get_rain(start, end):
    chirps = (ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
              .filterBounds(EXPORT_REGION).filterDate(start, end).select('precipitation'))
    hasData = chirps.size().gt(0)
    total = ee.Image(ee.Algorithms.If(hasData, chirps.sum(),
                     ee.Image.constant(0).rename('precipitation')))
    return {
        'image': total.divide(200).clamp(0, 1).rename('Rainfall').unmask(0),
        'qa':    ee.Image(ee.Algorithms.If(hasData, ee.Image.constant(1), ee.Image.constant(0))).rename('QA_Rain')
    }

def get_flood_label(label_start, label_end):
    """Compute FloodLabel_1w — only used for the 11-band TIF format; not a feature."""
    s1Col = (ee.ImageCollection('COPERNICUS/S1_GRD')
             .filterBounds(EXPORT_REGION).filterDate(label_start, label_end)
             .filter(ee.Filter.eq('instrumentMode', 'IW'))
             .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
             .select('VV'))
    hasS1    = s1Col.size().gt(0)
    s1Img    = ee.Image(ee.Algorithms.If(hasS1, s1Col.median(), ee.Image.constant(-999).rename('VV')))
    sarWater = ee.Image(ee.Algorithms.If(hasS1, s1Img.lt(-16), ee.Image.constant(0))).rename('sarWater')
    jrcCol   = (ee.ImageCollection('JRC/GSW1_4/MonthlyHistory')
                .filterBounds(EXPORT_REGION).filterDate(label_start, label_end)
                .map(lambda img: img.select('water').eq(2)))
    hasJRC   = jrcCol.size().gt(0)
    jrcWater = ee.Image(ee.Algorithms.If(hasJRC, jrcCol.max(), ee.Image.constant(0))).rename('jrcWater')
    rawFlood  = sarWater.Or(jrcWater)
    anomalous = rawFlood.And(permWaterMask.Not())
    filtered  = anomalous.And(slopeRaw.lt(15))
    eroded    = filtered.focal_min(radius=1, kernelType='circle', units='pixels')
    cleaned   = eroded.focal_max(radius=1,   kernelType='circle', units='pixels')
    labelQA   = ee.Image(ee.Algorithms.If(hasS1.Or(hasJRC), ee.Image.constant(1), ee.Image.constant(0))).rename('QA_Label')
    return {
        'image': cleaned.rename('FloodLabel_1w').toByte().unmask(0),
        'qa':    labelQA
    }

def build_weekly_composite(week_start_date: datetime) -> ee.Image:
    """Build one 11-band composite — identical to buildWeeklyComposite() in JS."""
    ee_start = ee.Date(week_start_date.strftime('%Y-%m-%d'))
    ee_end   = ee_start.advance(7, 'day')

    sar   = get_sar(ee_start, ee_end)
    rain  = get_rain(ee_start, ee_end)

    label_start = ee_end.advance(7, 'day')   # leadDays = 7
    label_end   = label_start.advance(7, 'day')  # labelWindow = 7
    label = get_flood_label(label_start, label_end)

    comp = (sar['image']
            .addBands(rain['image'])
            .addBands(elevNorm)
            .addBands(slopeNorm)
            .addBands(landCoverNorm)
            .addBands(label['image'])
            .addBands(sar['qa'])
            .addBands(rain['qa'])
            .addBands(label['qa'])
            .addBands(countryMask)
            .toFloat())
    comp = comp.where(countryMask.eq(0), NODATA_SENTINEL)
    return comp   # 11 bands in BAND_ORDER

# ── Read a TIF into a dict of {band_name: 2-D array} ─────────────────────────
def read_geotiff(path: str) -> dict:
    with rasterio.open(path) as src:
        arr = src.read()   # (11, H, W)
    assert arr.shape[0] == len(BAND_ORDER), \
        f"Expected {len(BAND_ORDER)} bands, got {arr.shape[0]} in {path}"
    return {name: arr[i] for i, name in enumerate(BAND_ORDER)}

# ── Extract valid patches from a single week's bands dict ─────────────────────
def extract_valid_patches(bands: dict) -> dict:
    """
    Returns dict: (y0, x0) → {"features": (6, 128, 128), "label": (128, 128), "pk_mask": (128, 128)}
    Filters: QA_InPakistan mean >= MIN_PK_COVERAGE
             QA_SAR, QA_Rain, QA_Label means all >= MIN_QA_COVERAGE
    (Exact copy of extract_valid_patches() in 02a_preprocess_recent_weeks.ipynb)
    """
    h, w = bands[FEATURE_BANDS[0]].shape
    patches = {}
    country = bands[COUNTRY_MASK_BAND]

    for y0 in range(0, h - PATCH_SIZE + 1, PATCH_SIZE):
        for x0 in range(0, w - PATCH_SIZE + 1, PATCH_SIZE):
            y1, x1 = y0 + PATCH_SIZE, x0 + PATCH_SIZE

            pk_patch = country[y0:y1, x0:x1]
            if pk_patch.mean() < MIN_PK_COVERAGE:
                continue
            if not all(bands[qb][y0:y1, x0:x1].mean() >= MIN_QA_COVERAGE for qb in QA_BANDS):
                continue

            feature_stack = np.stack([bands[b][y0:y1, x0:x1] for b in FEATURE_BANDS], axis=0).astype(np.float32)
            pk_mask = (pk_patch > 0.5).astype(np.uint8)

            # NODATA → 0  (before normalisation)
            for c in range(feature_stack.shape[0]):
                feature_stack[c][feature_stack[c] == NODATA_SENTINEL] = 0.0

            label_patch = bands['FloodLabel_1w'][y0:y1, x0:x1].astype(np.uint8)
            label_patch[pk_mask == 0] = 0

            patches[(y0, x0)] = {
                "features": feature_stack,
                "label":    label_patch,
                "pk_mask":  pk_mask
            }
    return patches

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    if len(sys.argv) < 2:
        print("Usage: python preprocess.py <latest_date_iso>")
        sys.exit(1)

    latest_date = datetime.fromisoformat(sys.argv[1])

    # 4 week-start dates: T-28, T-21, T-14, T-7
    # latest_date is the START of the "trigger" week (= end of the input sequence)
    week_starts = [latest_date - timedelta(days=28 - i * 7) for i in range(TEMPORAL_STEPS)]
    print(f"Input weeks  : {[d.strftime('%Y-%m-%d') for d in week_starts]}")
    print(f"Forecast for : {latest_date.strftime('%Y-%m-%d')} + 7 days")

    # ── Download TIFFs (or use cached local TIFFs) ───────────────────────────
    tiff_paths = [os.path.join(RAW_DIR, f"week_{i}.tif") for i in range(TEMPORAL_STEPS)]

    if LOCAL_MODE:
        missing = [p for p in tiff_paths if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(
                "Local mode requires all four cached TIFFs. Missing: " + ", ".join(missing)
            )
        print("LOCAL MODE: using cached week_0..week_3.tif; Earth Engine will not be called.")

    for i, w_start in enumerate(week_starts):
        out_path = tiff_paths[i]
        if not os.path.exists(out_path):
            print(f"  Downloading week {i+1} / {TEMPORAL_STEPS}  ({w_start.strftime('%Y-%m-%d')}) ...")
            comp = build_weekly_composite(w_start)
            geemap.download_ee_image(comp, filename=out_path, scale=500,
                                     region=EXPORT_REGION, crs="EPSG:4326")
        else:
            print(f"  Week {i+1} already cached.")

    # ── Load stats ────────────────────────────────────────────────────────────
    with open(STATS_FILE, 'r') as f:
        stats = json.load(f)
    means = np.array([stats[b]["mean"] for b in FEATURE_BANDS], dtype=np.float32)
    stds  = np.array([stats[b]["std"]  for b in FEATURE_BANDS], dtype=np.float32)

    # ── Read all 4 TIFFs ──────────────────────────────────────────────────────
    print("Reading TIFFs and extracting patches per week ...")
    weekly_patches = []
    for i, path in enumerate(tiff_paths):
        bands = read_geotiff(path)
        patches = extract_valid_patches(bands)
        weekly_patches.append(patches)
        del bands
        gc.collect()
        print(f"  Week {i+1}: {len(patches)} valid patches")

    # ── Build 4-step sequences (exact copy of process_test_weeks in notebook) ─
    print("Building temporal sequences ...")
    # Only keep patches present in ALL 4 weeks
    shared_keys = set(weekly_patches[0].keys())
    for wp in weekly_patches[1:]:
        shared_keys &= set(wp.keys())
    print(f"  Shared patch positions: {len(shared_keys)}")

    # Get geographic transform from TIFF 0 to build bboxes
    with rasterio.open(tiff_paths[0]) as src:
        tif_transform = src.transform

    valid_sequences = []
    for (y0, x0) in sorted(shared_keys):
        y1, x1 = y0 + PATCH_SIZE, x0 + PATCH_SIZE

        # Stack features across time: (T, 6, 128, 128)
        feature_seq = np.stack([weekly_patches[t][(y0, x0)]["features"]
                                 for t in range(TEMPORAL_STEPS)], axis=0).astype(np.float32)

        # Z-score normalise using training stats
        for c in range(len(FEATURE_BANDS)):
            feature_seq[:, c, :, :] = (feature_seq[:, c, :, :] - means[c]) / stds[c]

        # Mask outside Pakistan to 0
        pk_mask = weekly_patches[-1][(y0, x0)]["pk_mask"]
        outside_pk = (pk_mask == 0)
        if outside_pk.any():
            for t in range(TEMPORAL_STEPS):
                for c in range(len(FEATURE_BANDS)):
                    feature_seq[t, c][outside_pk] = 0.0

        # Compute bbox in lon/lat from raster pixel coords
        col_off, row_off = x0, y0
        min_lon, max_lat = rasterio.transform.xy(tif_transform, row_off, col_off, offset='ul')
        max_lon, min_lat = rasterio.transform.xy(tif_transform, row_off + PATCH_SIZE,
                                                  col_off + PATCH_SIZE, offset='ul')

        valid_sequences.append({
            "key":      f"{y0}_{x0}",
            "bbox":     [min_lon, min_lat, max_lon, max_lat],
            "features": feature_seq
        })

    print(f"Extracted {len(valid_sequences)} valid sequences for inference.")

    # ── Free per-week patch memory ─────────────────────────────────────────────
    del weekly_patches
    gc.collect()

    # ── Save NPZ ──────────────────────────────────────────────────────────────
    keys_arr     = np.array([s["key"]  for s in valid_sequences])
    bboxes_arr   = np.array([s["bbox"] for s in valid_sequences], dtype=np.float32)
    features_arr = np.zeros((len(valid_sequences), TEMPORAL_STEPS, len(FEATURE_BANDS),
                              PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    for i, s in enumerate(valid_sequences):
        features_arr[i] = s["features"]
        s["features"] = None   # free
    del valid_sequences
    gc.collect()

    out_path = os.path.join(OUT_DIR, "inference_data.npz")
    np.savez_compressed(out_path, keys=keys_arr, bboxes=bboxes_arr, features=features_arr)
    print(f"Saved {len(keys_arr)} sequences to {out_path}")

if __name__ == "__main__":
    main()

