"""
evaluate.py — Patch-level evaluation matching 05a_test_w23_recent.ipynb
=======================================================================
Uses raw binary masks from predictions_masks.npz (no polygon round-trip).
Ground truth = FloodLabel_1w recomputed from GEE using the exact same logic
as 01a_gee_recent_update_export.js:
  - permWaterMask = jrcOccurrence.gte(80)
  - focal_min then focal_max (morphological open)
  - slope < 15 degrees

Default GT date window = 2026 W23 (April-1 numbering):
  W23 start = 2026-09-02, W23 end = 2026-09-09
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from config import (  # noqa: E402
    DATA_PROCESSED_DIR,
    TARGET_END_WEEK,
    TARGET_YEAR,
    WEEK_LENGTH_DAYS,
    week_start_date,
)

PATCH_SIZE = 128


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_start = week_start_date(TARGET_YEAR, TARGET_END_WEEK + 1)
    default_end = default_start + timedelta(days=WEEK_LENGTH_DAYS)

    parser = argparse.ArgumentParser(description="Evaluate predicted flood masks against GEE ground truth.")
    parser.add_argument("--gt-start", default=default_start.strftime("%Y-%m-%d"), help="GT start date YYYY-MM-DD")
    parser.add_argument("--gt-end", default=default_end.strftime("%Y-%m-%d"), help="GT end date YYYY-MM-DD")
    parser.add_argument(
        "--local",
        action="store_true",
        default=os.environ.get("LITTLELIFE_LOCAL_GT", "").strip().lower() in {"1", "true", "yes"},
        help="Use cached GT raster without calling GEE.",
    )
    return parser.parse_args(argv)


def download_gt_label(gt_start: str, gt_end: str, gt_tif: Path) -> None:
    import ee
    from gee_auth import download_ee_image_tiled, init_ee

    init_ee()
    pakistan = (
        ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017")
        .filter(ee.Filter.eq("country_na", "Pakistan"))
        .geometry()
        .simplify(maxError=1000)
    )
    srtm = ee.Image("USGS/SRTMGL1_003").select("elevation")
    slope_raw = ee.Terrain.slope(srtm)
    jrc_occ = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence")
    perm_water_mask = jrc_occ.gte(80).unmask(0)

    s1_col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(pakistan)
        .filterDate(gt_start, gt_end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .select("VV")
    )
    has_s1 = s1_col.size().gt(0)
    s1_img = ee.Image(ee.Algorithms.If(has_s1, s1_col.median(), ee.Image.constant(-999).rename("VV")))
    sar_water = ee.Image(ee.Algorithms.If(has_s1, s1_img.lt(-16), ee.Image.constant(0))).rename("sarWater")

    jrc_col = (
        ee.ImageCollection("JRC/GSW1_4/MonthlyHistory")
        .filterBounds(pakistan)
        .filterDate(gt_start, gt_end)
        .map(lambda img: img.select("water").eq(2))
    )
    has_jrc = jrc_col.size().gt(0)
    jrc_water = ee.Image(ee.Algorithms.If(has_jrc, jrc_col.max(), ee.Image.constant(0))).rename("jrcWater")

    raw_flood = sar_water.Or(jrc_water)
    anomalous = raw_flood.And(perm_water_mask.Not())
    filtered = anomalous.And(slope_raw.lt(15))
    eroded = filtered.focal_min(radius=1, kernelType="circle", units="pixels")
    cleaned = eroded.focal_max(radius=1, kernelType="circle", units="pixels")
    gt_img = cleaned.rename("FloodLabel_1w").toByte().unmask(0)

    print(f"Downloading GT FloodLabel ({gt_start} -> {gt_end}) ...")
    download_ee_image_tiled(
        gt_img,
        region_geom=pakistan.bounds(),
        out_path=gt_tif,
        scale=500.0,
        crs="EPSG:4326",
        band_names=["FloodLabel_1w"],
        dtype="uint8",
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    masks_npz = DATA_PROCESSED_DIR / "predictions_masks.npz"
    inf_npz = DATA_PROCESSED_DIR / "inference_data.npz"
    gt_tif = DATA_PROCESSED_DIR / f"gt_{args.gt_start}_to_{args.gt_end}.tif"
    legacy_gt = DATA_PROCESSED_DIR / "gt_w23.tif"

    if args.local:
        if not gt_tif.exists() and legacy_gt.exists() and args.gt_start == "2026-09-02":
            gt_tif = legacy_gt
        if not gt_tif.exists():
            raise FileNotFoundError(f"Local evaluation requires a cached GT raster. Missing: {gt_tif}")
        print(f"LOCAL MODE: using cached GT raster: {gt_tif}; Earth Engine will not be called.")
    else:
        if not gt_tif.exists() and legacy_gt.exists() and args.gt_start == "2026-09-02":
            gt_tif = legacy_gt
        if not gt_tif.exists():
            download_gt_label(args.gt_start, args.gt_end, gt_tif)
        else:
            print(f"Using cached GT raster: {gt_tif}")

    inf = np.load(inf_npz, allow_pickle=True)
    bboxes = inf["bboxes"]
    masks = np.load(masks_npz)["masks"]

    if len(bboxes) != len(masks):
        raise ValueError(f"Mismatch: {len(bboxes)} bboxes vs {len(masks)} masks")
    n_patches = len(bboxes)

    with rasterio.open(gt_tif) as gt_src:
        gt_arr = gt_src.read(1)
        gt_transform = gt_src.transform
        gt_crs = gt_src.crs

    total_tp = total_fp = total_fn = total_tn = 0
    total_true_flood = total_pred_flood = 0

    print(f"Evaluating {n_patches} patches against GT ({args.gt_start} -> {args.gt_end}) ...")
    for idx in range(n_patches):
        min_lon, min_lat = float(bboxes[idx][0]), float(bboxes[idx][1])
        max_lon, max_lat = float(bboxes[idx][2]), float(bboxes[idx][3])
        tfm = from_bounds(min_lon, min_lat, max_lon, max_lat, PATCH_SIZE, PATCH_SIZE)

        gt_patch = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
        reproject(
            source=gt_arr,
            destination=gt_patch,
            src_transform=gt_transform,
            src_crs=gt_crs,
            dst_transform=tfm,
            dst_crs="EPSG:4326",
            resampling=Resampling.nearest,
        )

        p = masks[idx].flatten()
        g = gt_patch.flatten()

        total_tp += int(np.sum((p == 1) & (g == 1)))
        total_fp += int(np.sum((p == 1) & (g == 0)))
        total_fn += int(np.sum((p == 0) & (g == 1)))
        total_tn += int(np.sum((p == 0) & (g == 0)))
        total_true_flood += int(g.sum())
        total_pred_flood += int(p.sum())

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    iou = total_tp / (total_tp + total_fp + total_fn) if (total_tp + total_fp + total_fn) > 0 else 0.0
    accuracy = (total_tp + total_tn) / (total_tp + total_tn + total_fp + total_fn)

    print()
    print("=" * 60)
    print(f"  MODEL FORECAST vs ACTUAL FLOOD ({args.gt_start} -> {args.gt_end})")
    print("=" * 60)
    print(f"  Total Patches Evaluated  : {n_patches}")
    print(f"  Total True Flood Pixels  : {total_true_flood:,}")
    print(f"  Total Pred Flood Pixels  : {total_pred_flood:,}")
    print("-" * 60)
    print(f"  Precision (How exact?)   : {precision:.4f} ({precision * 100:.1f}%)")
    print(f"  Recall    (How much?)    : {recall:.4f} ({recall * 100:.1f}%)")
    print(f"  Dice/F1 Score            : {f1:.4f} ({f1 * 100:.1f}%)")
    print(f"  Overall IoU              : {iou:.4f} ({iou * 100:.1f}%)")
    print(f"  Accuracy                 : {accuracy:.4f} ({accuracy * 100:.1f}%)")
    print("=" * 60)


if __name__ == "__main__":
    main()
