"""
config.py — Central configuration & path management for LittleLife ML pipeline
==============================================================================
Resolves project paths dynamically so that pipeline scripts execute reliably
whether launched from root, from src/, or within CI/CD containers.
"""

import os
from pathlib import Path

# Resolve base directories
SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent

# Core asset paths with environment variable overrides
MODEL_PATH = Path(os.environ.get("LITTLELIFE_MODEL_PATH", ROOT_DIR / "models" / "final_model_v2.pkl"))
if not MODEL_PATH.exists():
    # Fallback checks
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

# API Ingestion Config
API_BASE_URL = os.environ.get("LITTLELIFE_API_BASE", "http://localhost:8080")
API_KEY = os.environ.get("LITTLELIFE_INGEST_KEY", "")
INGESTION_ENDPOINT = f"{API_BASE_URL}/api/v1/internal/flood-predictions"

# Model hyper-parameters & thresholds
MODEL_VERSION = "convlstm-unet-v3"
CONFIDENCE_FLOOR = 0.01
INFERENCE_THRESHOLD = 0.5
MAX_TILES_PER_BATCH = 500
MAX_BODY_BYTES = 5_000_000
PAUSE_BETWEEN_BATCHES_SEC = 0.25
FORECAST_HORIZON_HOURS = 48
