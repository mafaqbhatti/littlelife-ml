"""
preprocess.py — Operational GEE weekly composite downloader & patch preprocessor
==============================================================================
Downloads 4 weekly GEE composites (default: 2026 W19-W22 using April-1 season
numbering from gee/01_gee_full_export.js) in the EXACT same 11-band format as
the training TIFs, then extracts 128x128 patches using the exact same QA filters
and z-score normalization as the training pipeline.

April-1 season week numbering (matching gee/01_gee_full_export.js):
  W01 = April 1 .. April 8
  W19 = 2026-08-05 .. 2026-08-12
  W20 = 2026-08-12 .. 2026-08-19
  W21 = 2026-08-19 .. 2026-08-26
  W22 = 2026-08-26 .. 2026-09-02
  Forecast start (W23) = 2026-09-02

TIF band order (11 bands — matching 01a_gee_recent_update_export.js):
  0  VV
  1  VH
  2  Rainfall
  3  Elevation
  4  Slope
  5  LandCover
  6  FloodLabel_1w   (not used as model feature; kept to match TIF format)
  7  QA_SAR
  8  QA_Rain
  9  QA_Label
  10 QA_InPakistan

Saved to data/processed/inference_data.npz:
  keys    : (N,)   string patch keys  "row_col"
  bboxes  : (N, 4) [min_lon, min_lat, max_lon, max_lat] in EPSG:4326
  features: (N, 4, 6, 128, 128)  float32  T=4 timesteps, C=6 feature bands
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import rasterio

# Ensure sibling imports work regardless of cwd
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from config import (  # noqa: E402
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    REDOWNLOAD_RAW,
    STATS_PATH,
    TARGET_END_WEEK,
    TARGET_START_WEEK,
    TARGET_YEAR,
    TEMPORAL_STEPS,
    WEEK_LENGTH_DAYS,
    date_to_season_week,
    raw_week_filename,
    week_range_dates,
)

# ── Constants matching notebooks ──────────────────────────────────────────────
PATCH_SIZE = 128
MIN_QA_COVERAGE = 0.90
MIN_PK_COVERAGE = 0.90
NODATA_SENTINEL = -9999

# TIF band order — MUST match 01a_gee_recent_update_export.js buildWeeklyComposite()
BAND_ORDER = [
    "VV", "VH", "Rainfall",
    "Elevation", "Slope", "LandCover",
    "FloodLabel_1w",
    "QA_SAR", "QA_Rain", "QA_Label",
    "QA_InPakistan",
]
FEATURE_BANDS = ["VV", "VH", "Rainfall", "Elevation", "Slope", "LandCover"]
# Only require input-feature QA bands (SAR + Rain) during inference so future live runs
# where FloodLabel_1w (W+14..W+21) is not yet available do not drop every patch.
# Verified identical (185/185 patches) on 2026 W19-W22.
QA_BANDS = ["QA_SAR", "QA_Rain"]
COUNTRY_MASK_BAND = "QA_InPakistan"


class _GEEContext:
    """Lazy Earth Engine context so --local mode never initializes or calls GEE."""

    def __init__(self):
        import ee
        from gee_auth import download_ee_image_tiled, init_ee

        self.ee = ee
        self.download_ee_image_tiled = download_ee_image_tiled
        init_ee()

        self.pakistan_geom = (
            ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017")
            .filter(ee.Filter.eq("country_na", "Pakistan"))
            .geometry()
            .simplify(maxError=1000)
        )
        self.export_region = self.pakistan_geom.bounds()

        # Static layers (computed once — exact match to 01_gee_full_export.js)
        srtm = ee.Image("USGS/SRTMGL1_003").select("elevation")
        self.elev_norm = srtm.divide(8611).clamp(0, 1).rename("Elevation").unmask(0)
        self.slope_raw = ee.Terrain.slope(srtm)
        self.slope_norm = self.slope_raw.divide(60).clamp(0, 1).rename("Slope").unmask(0)
        self.land_cover_norm = (
            ee.ImageCollection("ESA/WorldCover/v200")
            .filterBounds(self.export_region)
            .first()
            .select("Map")
            .subtract(10)
            .divide(90)
            .clamp(0, 1)
            .rename("LandCover")
            .unmask(0)
        )
        jrc_occ = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence")
        self.perm_water_mask = jrc_occ.gte(80).unmask(0)
        self.country_mask = (
            ee.Image.constant(1)
            .clip(self.pakistan_geom)
            .unmask(0)
            .rename("QA_InPakistan")
        )

    def get_sar(self, start, end):
        ee = self.ee
        s1 = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(self.export_region)
            .filterDate(start, end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            .select(["VV", "VH"])
        )
        has_data = s1.size().gt(0)

        def speckle(img):
            vv = img.select("VV").focal_median(radius=3, kernelType="circle", units="pixels")
            vh = img.select("VH").focal_median(radius=3, kernelType="circle", units="pixels")
            return vv.rename("VV").addBands(vh.rename("VH")).copyProperties(img, ["system:time_start"])

        median = ee.Image(
            ee.Algorithms.If(
                has_data,
                s1.map(speckle).median(),
                ee.Image.constant([0, 0]).rename(["VV", "VH"]),
            )
        )
        vv_norm = median.select("VV").add(25).divide(25).clamp(0, 1).rename("VV")
        vh_norm = median.select("VH").add(30).divide(25).clamp(0, 1).rename("VH")
        return {
            "image": vv_norm.addBands(vh_norm).unmask(0),
            "qa": ee.Image(ee.Algorithms.If(has_data, ee.Image.constant(1), ee.Image.constant(0))).rename("QA_SAR"),
        }

    def get_rain(self, start, end):
        ee = self.ee
        chirps = (
            ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
            .filterBounds(self.export_region)
            .filterDate(start, end)
            .select("precipitation")
        )
        has_data = chirps.size().gt(0)
        total = ee.Image(
            ee.Algorithms.If(has_data, chirps.sum(), ee.Image.constant(0).rename("precipitation"))
        )
        return {
            "image": total.divide(200).clamp(0, 1).rename("Rainfall").unmask(0),
            "qa": ee.Image(ee.Algorithms.If(has_data, ee.Image.constant(1), ee.Image.constant(0))).rename("QA_Rain"),
        }

    def get_flood_label(self, label_start, label_end):
        """Compute FloodLabel_1w — kept to match the 11-band TIF schema; not a model feature."""
        ee = self.ee
        s1_col = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(self.export_region)
            .filterDate(label_start, label_end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .select("VV")
        )
        has_s1 = s1_col.size().gt(0)
        s1_img = ee.Image(ee.Algorithms.If(has_s1, s1_col.median(), ee.Image.constant(-999).rename("VV")))
        sar_water = ee.Image(ee.Algorithms.If(has_s1, s1_img.lt(-16), ee.Image.constant(0))).rename("sarWater")

        jrc_col = (
            ee.ImageCollection("JRC/GSW1_4/MonthlyHistory")
            .filterBounds(self.export_region)
            .filterDate(label_start, label_end)
            .map(lambda img: img.select("water").eq(2))
        )
        has_jrc = jrc_col.size().gt(0)
        jrc_water = ee.Image(ee.Algorithms.If(has_jrc, jrc_col.max(), ee.Image.constant(0))).rename("jrcWater")

        raw_flood = sar_water.Or(jrc_water)
        anomalous = raw_flood.And(self.perm_water_mask.Not())
        filtered = anomalous.And(self.slope_raw.lt(15))
        eroded = filtered.focal_min(radius=1, kernelType="circle", units="pixels")
        cleaned = eroded.focal_max(radius=1, kernelType="circle", units="pixels")
        label_qa = ee.Image(
            ee.Algorithms.If(has_s1.Or(has_jrc), ee.Image.constant(1), ee.Image.constant(0))
        ).rename("QA_Label")
        return {
            "image": cleaned.rename("FloodLabel_1w").toByte().unmask(0),
            "qa": label_qa,
        }

    def build_weekly_composite(self, week_start_dt: datetime):
        """Build one 11-band composite — identical to buildWeeklyComposite() in JS."""
        ee = self.ee
        ee_start = ee.Date(week_start_dt.strftime("%Y-%m-%d"))
        ee_end = ee_start.advance(WEEK_LENGTH_DAYS, "day")

        sar = self.get_sar(ee_start, ee_end)
        rain = self.get_rain(ee_start, ee_end)

        label_start = ee_end.advance(7, "day")        # leadDays = 7
        label_end = label_start.advance(7, "day")     # labelWindow = 7
        label = self.get_flood_label(label_start, label_end)

        comp = (
            sar["image"]
            .addBands(rain["image"])
            .addBands(self.elev_norm)
            .addBands(self.slope_norm)
            .addBands(self.land_cover_norm)
            .addBands(label["image"])
            .addBands(sar["qa"])
            .addBands(rain["qa"])
            .addBands(label["qa"])
            .addBands(self.country_mask)
            .toFloat()
        )
        comp = comp.where(self.country_mask.eq(0), NODATA_SENTINEL)
        return comp

    def download_week(self, week_start_dt: datetime, out_path: Path) -> Path:
        comp = self.build_weekly_composite(week_start_dt)
        return self.download_ee_image_tiled(
            comp,
            region_geom=self.export_region,
            out_path=out_path,
            scale=500.0,
            crs="EPSG:4326",
            band_names=BAND_ORDER,
            dtype="float32",
        )


def read_geotiff(path: Path) -> dict[str, np.ndarray]:
    with rasterio.open(path) as src:
        arr = src.read()  # (11, H, W)
    if arr.shape[0] != len(BAND_ORDER):
        raise ValueError(f"Expected {len(BAND_ORDER)} bands, got {arr.shape[0]} in {path}")
    return {name: arr[i] for i, name in enumerate(BAND_ORDER)}


def extract_valid_patches(bands: dict[str, np.ndarray]) -> dict[tuple[int, int], dict[str, np.ndarray]]:
    """
    Returns dict: (y0, x0) -> {"features": (6, 128, 128), "label": (128, 128), "pk_mask": (128, 128)}
    Filters: QA_InPakistan mean >= MIN_PK_COVERAGE
             QA_SAR and QA_Rain means >= MIN_QA_COVERAGE
    """
    h, w = bands[FEATURE_BANDS[0]].shape
    patches: dict[tuple[int, int], dict[str, np.ndarray]] = {}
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

            # NODATA -> 0 (before normalization)
            for c in range(feature_stack.shape[0]):
                feature_stack[c][feature_stack[c] == NODATA_SENTINEL] = 0.0

            label_patch = bands["FloodLabel_1w"][y0:y1, x0:x1].astype(np.uint8)
            label_patch[pk_mask == 0] = 0

            patches[(y0, x0)] = {
                "features": feature_stack,
                "label": label_patch,
                "pk_mask": pk_mask,
            }
    return patches


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download 4 weekly GEE composites and build normalized 128x128 inference tensors."
    )
    parser.add_argument(
        "latest_date",
        nargs="?",
        default=None,
        help="Optional ISO trigger date (e.g. 2026-09-02). If omitted, uses April-1 season weeks --year/--start-week/--end-week.",
    )
    parser.add_argument("--year", type=int, default=TARGET_YEAR, help=f"Season year (default: {TARGET_YEAR})")
    parser.add_argument("--start-week", type=int, default=TARGET_START_WEEK, help=f"First April-1 week (default: {TARGET_START_WEEK})")
    parser.add_argument("--end-week", type=int, default=TARGET_END_WEEK, help=f"Last April-1 week (default: {TARGET_END_WEEK})")
    parser.add_argument(
        "--local",
        action="store_true",
        default=os.environ.get("LITTLELIFE_LOCAL_RAW", "").strip().lower() in {"1", "true", "yes"},
        help="Use cached local GeoTIFFs and do not call Google Earth Engine.",
    )
    parser.add_argument(
        "--redownload",
        action="store_true",
        default=REDOWNLOAD_RAW,
        help="Force re-downloading the 4 target weekly GeoTIFFs from GEE even if cached.",
    )
    return parser.parse_args(argv)


def resolve_target_weeks(args: argparse.Namespace) -> tuple[list[tuple[int, int, datetime]], datetime]:
    """
    Return ([(season_year, week_num, week_start_dt), ...], forecast_start_dt).
    """
    if args.latest_date:
        latest_date = datetime.fromisoformat(args.latest_date).replace(tzinfo=None)
        week_starts = [latest_date - timedelta(days=28 - i * WEEK_LENGTH_DAYS) for i in range(TEMPORAL_STEPS)]
        weeks = []
        for d in week_starts:
            s_year, s_week = date_to_season_week(d)
            weeks.append((s_year, s_week, d))
        return weeks, latest_date

    # Explicit April-1 season weeks (default: 2026 W19-W22)
    pairs = week_range_dates(args.year, args.start_week, args.end_week)
    weeks = [(args.year, wk, dt) for wk, dt in pairs]
    forecast_start = weeks[-1][2] + timedelta(days=WEEK_LENGTH_DAYS)
    return weeks, forecast_start


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    raw_dir = Path(os.environ.get("RAW_DIR", str(DATA_RAW_DIR)))
    out_dir = Path(os.environ.get("OUT_DIR", str(DATA_PROCESSED_DIR)))
    stats_file = Path(os.environ.get("STATS_FILE", str(STATS_PATH)))
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    weeks, forecast_start = resolve_target_weeks(args)
    print("Target input weeks (April-1 season numbering):")
    for idx, (s_yr, s_wk, w_start) in enumerate(weeks, start=1):
        w_end = w_start + timedelta(days=WEEK_LENGTH_DAYS)
        print(f"  Step {idx}/{TEMPORAL_STEPS}: {s_yr} W{s_wk:02d}  ({w_start.strftime('%Y-%m-%d')} -> {w_end.strftime('%Y-%m-%d')})")
    fc_yr, fc_wk = date_to_season_week(forecast_start)
    print(f"Forecast window : {fc_yr} W{fc_wk:02d} ({forecast_start.strftime('%Y-%m-%d')} + {WEEK_LENGTH_DAYS} days)")

    tiff_paths: list[Path] = [
        raw_dir / raw_week_filename(s_yr, s_wk, w_start)
        for (s_yr, s_wk, w_start) in weeks
    ]

    if args.local:
        # Backward compatibility: if date-stamped files don't exist locally, allow legacy week_0..3.tif
        resolved_local: list[Path] = []
        for i, canonical in enumerate(tiff_paths):
            legacy = raw_dir / f"week_{i}.tif"
            if canonical.exists():
                resolved_local.append(canonical)
            elif legacy.exists():
                resolved_local.append(legacy)
            else:
                raise FileNotFoundError(
                    f"Local mode missing cached GeoTIFF for step {i + 1}: "
                    f"checked {canonical} and {legacy}"
                )
        tiff_paths = resolved_local
        print("LOCAL MODE: using cached GeoTIFFs; Earth Engine will not be called.")
        for p in tiff_paths:
            print(f"  Using local file: {p.name}")
    else:
        need_download = [
            (i, weeks[i], tiff_paths[i])
            for i in range(TEMPORAL_STEPS)
            if args.redownload or not tiff_paths[i].exists()
        ]
        if need_download:
            gee = _GEEContext()
            for i, (s_yr, s_wk, w_start), out_path in need_download:
                w_end = w_start + timedelta(days=WEEK_LENGTH_DAYS)
                print(
                    f"  Downloading {s_yr} W{s_wk:02d} ({i + 1}/{TEMPORAL_STEPS}): "
                    f"{w_start.strftime('%Y-%m-%d')} -> {w_end.strftime('%Y-%m-%d')} ..."
                )
                gee.download_week(w_start, out_path)
        for i, p in enumerate(tiff_paths):
            if not args.redownload and (i, weeks[i], p) not in need_download:
                print(f"  Step {i + 1}/{TEMPORAL_STEPS} already cached: {p.name}")

    # ── Load training normalization stats ─────────────────────────────────────
    with open(stats_file, "r", encoding="utf-8") as f:
        stats = json.load(f)
    means = np.array([stats[b]["mean"] for b in FEATURE_BANDS], dtype=np.float32)
    stds = np.array([stats[b]["std"] for b in FEATURE_BANDS], dtype=np.float32)

    # ── Read all 4 TIFFs & extract valid patches ──────────────────────────────
    print("Reading TIFFs and extracting patches per week ...")
    weekly_patches = []
    for i, path in enumerate(tiff_paths):
        bands = read_geotiff(path)
        patches = extract_valid_patches(bands)
        weekly_patches.append(patches)
        del bands
        gc.collect()
        s_yr, s_wk, _ = weeks[i]
        print(f"  {s_yr} W{s_wk:02d} ({path.name}): {len(patches)} valid patches")

    # ── Build 4-step temporal sequences ───────────────────────────────────────
    print("Building temporal sequences ...")
    shared_keys = set(weekly_patches[0].keys())
    for wp in weekly_patches[1:]:
        shared_keys &= set(wp.keys())
    print(f"  Shared patch positions across all {TEMPORAL_STEPS} weeks: {len(shared_keys)}")

    if not shared_keys:
        raise RuntimeError(
            "Zero valid patches survived QA filtering across the 4 target weeks. "
            "Check GEE Sentinel-1/CHIRPS availability for the selected date range."
        )

    with rasterio.open(tiff_paths[0]) as src:
        tif_transform = src.transform

    valid_sequences = []
    for y0, x0 in sorted(shared_keys):
        feature_seq = np.stack(
            [weekly_patches[t][(y0, x0)]["features"] for t in range(TEMPORAL_STEPS)],
            axis=0,
        ).astype(np.float32)

        # Z-score normalize using training stats
        for c in range(len(FEATURE_BANDS)):
            feature_seq[:, c, :, :] = (feature_seq[:, c, :, :] - means[c]) / stds[c]

        # Mask outside Pakistan to 0 (neutral in z-score space)
        pk_mask = weekly_patches[-1][(y0, x0)]["pk_mask"]
        outside_pk = pk_mask == 0
        if outside_pk.any():
            for t in range(TEMPORAL_STEPS):
                for c in range(len(FEATURE_BANDS)):
                    feature_seq[t, c][outside_pk] = 0.0

        # Compute bbox in lon/lat from raster pixel coords
        col_off, row_off = x0, y0
        min_lon, max_lat = rasterio.transform.xy(tif_transform, row_off, col_off, offset="ul")
        max_lon, min_lat = rasterio.transform.xy(
            tif_transform, row_off + PATCH_SIZE, col_off + PATCH_SIZE, offset="ul"
        )

        valid_sequences.append(
            {
                "key": f"{y0}_{x0}",
                "bbox": [min_lon, min_lat, max_lon, max_lat],
                "features": feature_seq,
            }
        )

    print(f"Extracted {len(valid_sequences)} valid sequences for inference.")

    del weekly_patches
    gc.collect()

    keys_arr = np.array([s["key"] for s in valid_sequences])
    bboxes_arr = np.array([s["bbox"] for s in valid_sequences], dtype=np.float32)
    features_arr = np.zeros(
        (len(valid_sequences), TEMPORAL_STEPS, len(FEATURE_BANDS), PATCH_SIZE, PATCH_SIZE),
        dtype=np.float32,
    )
    for i, s in enumerate(valid_sequences):
        features_arr[i] = s["features"]
        s["features"] = None
    del valid_sequences
    gc.collect()

    out_path = out_dir / "inference_data.npz"
    week_labels = np.array([f"{y}_W{w:02d}_{d.strftime('%Y-%m-%d')}" for y, w, d in weeks])
    np.savez_compressed(
        out_path,
        keys=keys_arr,
        bboxes=bboxes_arr,
        features=features_arr,
        week_labels=week_labels,
        forecast_start=np.array(forecast_start.strftime("%Y-%m-%d")),
    )
    print(f"Saved {len(keys_arr)} sequences to {out_path}")


if __name__ == "__main__":
    main()
