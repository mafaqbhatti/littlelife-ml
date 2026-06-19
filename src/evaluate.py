"""
evaluate.py  —  Patch-level evaluation matching 05a_test_w23_recent.ipynb
==========================================================================
Uses raw binary masks from predictions_masks.npz (no polygon round-trip).
Ground truth = FloodLabel_1w recomputed from GEE using the EXACT same logic
as 01a_gee_recent_update_export.js:
  - permWaterMask = jrcOccurrence.gte(80)
  - focal_min then focal_max (morphological open)
  - slope < 15 degrees

GT date window for W23:
  W21.weekEnd (2026-08-26) + leadDays(7) = 2026-09-02
  label_end = 2026-09-02 + labelWindow(7) = 2026-09-09
"""

from __future__ import annotations

import os, sys
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import reproject, Resampling

LOCAL_MODE = (
    "--local" in sys.argv
    or os.environ.get("LITTLELIFE_LOCAL_GT", "").strip().lower() in {"1", "true", "yes"}
)

# ── Config ────────────────────────────────────────────────────────────────────
GT_START   = '2026-09-02'
GT_END     = '2026-09-09'
PATCH_SIZE = 128

try:
    from config import DATA_PROCESSED_DIR
    MASKS_NPZ = str(DATA_PROCESSED_DIR / 'predictions_masks.npz')
    if not os.path.exists(MASKS_NPZ) and os.path.exists('temp_processed/predictions_masks.npz'):
        MASKS_NPZ = 'temp_processed/predictions_masks.npz'
    INF_NPZ   = str(DATA_PROCESSED_DIR / 'inference_data.npz')
    if not os.path.exists(INF_NPZ) and os.path.exists('temp_processed/inference_data.npz'):
        INF_NPZ = 'temp_processed/inference_data.npz'
    GT_TIF    = str(DATA_PROCESSED_DIR / 'gt_w23.tif')
    if not os.path.exists(GT_TIF) and os.path.exists('temp_processed/gt_w23.tif'):
        GT_TIF = 'temp_processed/gt_w23.tif'
except ImportError:
    MASKS_NPZ  = 'temp_processed/predictions_masks.npz' if os.path.exists('temp_processed/predictions_masks.npz') else 'data/processed/predictions_masks.npz'
    INF_NPZ    = 'temp_processed/inference_data.npz' if os.path.exists('temp_processed/inference_data.npz') else 'data/processed/inference_data.npz'
    GT_TIF     = 'temp_processed/gt_w23.tif' if os.path.exists('temp_processed/gt_w23.tif') else 'data/processed/gt_w23.tif'

if not LOCAL_MODE:
    import ee, geemap

    try:
        ee.Initialize(project='fyp-flood-model')
        print("Earth Engine initialized.")
    except Exception as e:
        print(f"EE Auth failed: {e}")
        raise

    # ── Build GT label (identical to getFloodLabel in JS) ─────────────────────
    PAKISTAN = (ee.FeatureCollection('USDOS/LSIB_SIMPLE/2017')
                .filter(ee.Filter.eq('country_na', 'Pakistan'))
                .geometry().simplify(maxError=1000))
    srtm          = ee.Image('USGS/SRTMGL1_003').select('elevation')
    slopeRaw      = ee.Terrain.slope(srtm)
    jrcOccurrence = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence')
    permWaterMask = jrcOccurrence.gte(80).unmask(0)

    def build_flood_label(start, end):
        s1Col    = (ee.ImageCollection('COPERNICUS/S1_GRD')
                    .filterBounds(PAKISTAN).filterDate(start, end)
                    .filter(ee.Filter.eq('instrumentMode', 'IW'))
                    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
                    .select('VV'))
        hasS1    = s1Col.size().gt(0)
        s1Img    = ee.Image(ee.Algorithms.If(hasS1, s1Col.median(), ee.Image.constant(-999).rename('VV')))
        sarWater = ee.Image(ee.Algorithms.If(hasS1, s1Img.lt(-16), ee.Image.constant(0))).rename('sarWater')
        jrcCol   = (ee.ImageCollection('JRC/GSW1_4/MonthlyHistory')
                    .filterBounds(PAKISTAN).filterDate(start, end)
                    .map(lambda img: img.select('water').eq(2)))
        hasJRC   = jrcCol.size().gt(0)
        jrcWater = ee.Image(ee.Algorithms.If(hasJRC, jrcCol.max(), ee.Image.constant(0))).rename('jrcWater')
        rawFlood  = sarWater.Or(jrcWater)
        anomalous = rawFlood.And(permWaterMask.Not())
        filtered  = anomalous.And(slopeRaw.lt(15))
        eroded    = filtered.focal_min(radius=1, kernelType='circle', units='pixels')
        cleaned   = eroded.focal_max(radius=1,   kernelType='circle', units='pixels')
        return cleaned.rename('FloodLabel_1w').toByte().unmask(0)

    # ── Download GT once ──────────────────────────────────────────────────────
    if not os.path.exists(GT_TIF):
        print(f"Downloading GT FloodLabel ({GT_START} → {GT_END}) ...")
        gt_img = build_flood_label(GT_START, GT_END)
        geemap.download_ee_image(gt_img, filename=GT_TIF, scale=500,
                                  region=PAKISTAN.bounds(), crs='EPSG:4326')
    else:
        print(f"Using cached GT raster: {GT_TIF}")
else:
    if not os.path.exists(GT_TIF):
        raise FileNotFoundError(
            f"Local evaluation requires a cached GT raster. Missing: {GT_TIF}"
        )
    print(f"LOCAL MODE: using cached GT raster: {GT_TIF}; Earth Engine will not be called.")

# ── Load data ─────────────────────────────────────────────────────────────────
inf      = np.load(INF_NPZ, allow_pickle=True)
bboxes   = inf['bboxes']          # (N, 4)
masks    = np.load(MASKS_NPZ)['masks']  # (N, 128, 128) uint8

assert len(bboxes) == len(masks), f"Mismatch: {len(bboxes)} bboxes vs {len(masks)} masks"
N = len(bboxes)

gt_src       = rasterio.open(GT_TIF)
gt_arr       = gt_src.read(1)
gt_transform = gt_src.transform
gt_crs       = gt_src.crs

# ── Patch-level evaluation ────────────────────────────────────────────────────
total_tp = total_fp = total_fn = total_tn = 0
total_true_flood = total_pred_flood = 0

print(f"Evaluating {N} patches ...")
for idx in range(N):
    min_lon, min_lat = float(bboxes[idx][0]), float(bboxes[idx][1])
    max_lon, max_lat = float(bboxes[idx][2]), float(bboxes[idx][3])
    tfm = from_bounds(min_lon, min_lat, max_lon, max_lat, PATCH_SIZE, PATCH_SIZE)

    gt_patch = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    reproject(source=gt_arr, destination=gt_patch,
              src_transform=gt_transform, src_crs=gt_crs,
              dst_transform=tfm, dst_crs='EPSG:4326',
              resampling=Resampling.nearest)

    p = masks[idx].flatten()
    g = gt_patch.flatten()

    total_tp += int(np.sum((p == 1) & (g == 1)))
    total_fp += int(np.sum((p == 1) & (g == 0)))
    total_fn += int(np.sum((p == 0) & (g == 1)))
    total_tn += int(np.sum((p == 0) & (g == 0)))
    total_true_flood += int(g.sum())
    total_pred_flood += int(p.sum())

gt_src.close()

precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
recall    = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
iou       = total_tp / (total_tp + total_fp + total_fn) if (total_tp + total_fp + total_fn) > 0 else 0
accuracy  = (total_tp + total_tn) / (total_tp + total_tn + total_fp + total_fn)

print()
print('=' * 60)
print('  MODEL FORECAST W23 vs ACTUAL W23 FLOOD RESULTS')
print('=' * 60)
print(f'  Total Patches Evaluated  : {N}')
print(f'  Total True Flood Pixels  : {total_true_flood:,}')
print(f'  Total Pred Flood Pixels  : {total_pred_flood:,}')
print('-' * 60)
print(f'  Precision (How exact?)   : {precision:.4f} ({precision*100:.1f}%)')
print(f'  Recall    (How much?)    : {recall:.4f} ({recall*100:.1f}%)')
print(f'  Dice/F1 Score            : {f1:.4f} ({f1*100:.1f}%)')
print(f'  Overall IoU              : {iou:.4f} ({iou*100:.1f}%)')
print(f'  Accuracy                 : {accuracy:.4f} ({accuracy*100:.1f}%)')
print('=' * 60)

