"""
config.py — Central configuration & path management for LittleLife ML pipeline
==============================================================================
Resolves project paths dynamically so that pipeline scripts execute reliably
whether launched from repo root, from src/, or inside cloud containers.

Week numbering (matching gee/01_gee_full_export.js & 01a_gee_recent_update_export.js):
  - Season starts on April 1 (NOT January 1).
  - Non-overlapping 7-day bins:
      W01 = April 1  .. April 8
      W19 = August 5 .. August 12
      W20 = August 12 .. August 19
      W21 = August 19 .. August 26
      W22 = August 26 .. September 2
      W23 = September 2 .. September 9  (forecast target week for W19-W22 inputs)
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

# Resolve base directories
SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent

# Core asset paths with environment variable overrides
MODEL_PATH = Path(os.environ.get("LITTLELIFE_MODEL_PATH", ROOT_DIR / "models" / "final_model_v2.pkl"))
if not MODEL_PATH.exists():
    for alt in [ROOT_DIR / "final_model_v2.pkl", Path("../final_model_v2.pkl"), Path("models/final_model_v2.pkl")]:
        if alt.exists():
            MODEL_PATH = alt
            break

STATS_PATH = Path(os.environ.get("LITTLELIFE_STATS_PATH", ROOT_DIR / "configs" / "band_stats.json"))
if not STATS_PATH.exists():
    for alt in [ROOT_DIR / "band_stats.json", Path("../band_stats.json"), Path("configs/band_stats.json")]:
        if alt.exists():
            STATS_PATH = alt
            break

PATCH_INDEX_PATH = Path(os.environ.get("LITTLELIFE_PATCH_INDEX", ROOT_DIR / "configs" / "patch_geo_index.json"))
if not PATCH_INDEX_PATH.exists():
    for alt in [ROOT_DIR / "patch_geo_index.json", Path("../patch_geo_index.json")]:
        if alt.exists():
            PATCH_INDEX_PATH = alt
            break

TRACKING_FILE = Path(os.environ.get("LITTLELIFE_TRACKING_FILE", ROOT_DIR / "configs" / "last_processed_s1_date.json"))

# Data directories (raw download & processed patches)
DATA_RAW_DIR = Path(os.environ.get("LITTLELIFE_DATA_RAW", ROOT_DIR / "data" / "raw"))
DATA_PROCESSED_DIR = Path(os.environ.get("LITTLELIFE_DATA_PROCESSED", ROOT_DIR / "data" / "processed"))

# Ensure working directories exist
DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Google Earth Engine configuration
GEE_PROJECT = os.environ.get("GEE_PROJECT", "fyp-flood-model")

# Season week numbering (exact match to gee/01_gee_full_export.js)
SEASON_START_MONTH = 4   # April
SEASON_START_DAY = 1
SEASON_END_MONTH = 11    # November
SEASON_END_DAY = 30
WEEK_LENGTH_DAYS = 7
TEMPORAL_STEPS = 4

# Pipeline mode & target week window
# Default is locked to 2026 W19-W22 (Aug 5 .. Sep 2) for live cloud testing.
# Set LITTLELIFE_PIPELINE_MODE=live when switching to live Sentinel-1 polling.
PIPELINE_MODE = os.environ.get("LITTLELIFE_PIPELINE_MODE", "fixed_weeks").strip().lower()
TARGET_YEAR = int(os.environ.get("LITTLELIFE_TARGET_YEAR", "2026"))
TARGET_START_WEEK = int(os.environ.get("LITTLELIFE_START_WEEK", "19"))
TARGET_END_WEEK = int(os.environ.get("LITTLELIFE_END_WEEK", "22"))
FORCE_RUN = os.environ.get("LITTLELIFE_FORCE_RUN", "").strip().lower() in {"1", "true", "yes"}
REDOWNLOAD_RAW = os.environ.get("LITTLELIFE_REDOWNLOAD", "").strip().lower() in {"1", "true", "yes"}
SKIP_UPLOAD = os.environ.get("LITTLELIFE_SKIP_UPLOAD", "").strip().lower() in {"1", "true", "yes"}
DRY_RUN_UPLOAD = os.environ.get("LITTLELIFE_DRY_RUN", "").strip().lower() in {"1", "true", "yes"}

# API Ingestion Config
API_BASE_URL = os.environ.get("LITTLELIFE_API_BASE", "http://localhost:8080").rstrip("/")
API_KEY = os.environ.get("LITTLELIFE_INGEST_KEY", "")
INGESTION_ENDPOINT = f"{API_BASE_URL}/api/v1/internal/flood-predictions"

# Model hyper-parameters & thresholds
MODEL_VERSION = os.environ.get("LITTLELIFE_MODEL_VERSION", "convlstm-unet-v3")
CONFIDENCE_FLOOR = 0.01
INFERENCE_THRESHOLD = float(os.environ.get("LITTLELIFE_INFERENCE_THRESHOLD", "0.5"))
MAX_TILES_PER_BATCH = 500
MAX_BODY_BYTES = 5_000_000
PAUSE_BETWEEN_BATCHES_SEC = 0.25
# 168 hours = 7 days (matches the model's weekly forecast horizon so zones stay
# active in Go and the Agentic Orchestrator across the full forecast week).
FORECAST_HORIZON_HOURS = int(os.environ.get("LITTLELIFE_FORECAST_HORIZON_HOURS", "168"))


def week_start_date(year: int, week_num: int) -> datetime:
    """Return the start datetime (00:00:00) of season week `week_num` (1-indexed from April 1)."""
    if week_num < 1:
        raise ValueError(f"week_num must be >= 1 (April 1 = W01), got {week_num}")
    season_start = datetime(year, SEASON_START_MONTH, SEASON_START_DAY)
    return season_start + timedelta(days=(week_num - 1) * WEEK_LENGTH_DAYS)


def week_range_dates(year: int, start_week: int, end_week: int) -> list[tuple[int, datetime]]:
    """Return [(week_num, week_start_dt), ...] for inclusive [start_week, end_week]."""
    if end_week < start_week:
        raise ValueError(f"end_week ({end_week}) must be >= start_week ({start_week})")
    count = end_week - start_week + 1
    if count != TEMPORAL_STEPS:
        raise ValueError(
            f"Model requires exactly {TEMPORAL_STEPS} consecutive input weeks, "
            f"got W{start_week:02d}-W{end_week:02d} ({count} weeks)"
        )
    return [(w, week_start_date(year, w)) for w in range(start_week, end_week + 1)]


def date_to_season_week(dt: datetime) -> tuple[int, int]:
    """Map a datetime to (season_year, 1-indexed week number from April 1)."""
    season_start = datetime(dt.year, SEASON_START_MONTH, SEASON_START_DAY)
    if dt < season_start:
        season_start = datetime(dt.year - 1, SEASON_START_MONTH, SEASON_START_DAY)
    delta_days = (dt - season_start).days
    return season_start.year, (delta_days // WEEK_LENGTH_DAYS) + 1


def raw_week_filename(year: int, week_num: int, start_dt: datetime) -> str:
    """Canonical raw GeoTIFF cache filename matching GEE export convention."""
    return f"PK_{year}_W{week_num:02d}_{start_dt.strftime('%Y-%m-%d')}.tif"
