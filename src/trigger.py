"""
trigger.py  —  Sentinel-1 monitor and pipeline orchestrator
============================================================
Polls GEE for the latest Sentinel-1 acquisition over Pakistan.
When new data arrives (compared to last run), fires the full pipeline:
  1. preprocess.py  → downloads 4 weeks, extracts patches
  2. predict.py     → runs model inference, saves masks + polygons
  3. upload.py      → sends predictions to LittleLife backend API

For historical evaluation / testing, set FORCE_DATE below instead
of querying live GEE.
"""

import ee, os, sys, json, subprocess
from datetime import datetime

try:
    from config import TRACKING_FILE as CFG_TRACKING
    TRACKING_FILE = str(CFG_TRACKING)
except ImportError:
    TRACKING_FILE = "configs/last_processed_s1_date.json" if os.path.exists("configs/last_processed_s1_date.json") else "last_processed_s1_date.json"

# ── Set this to a date string to test historically, e.g. "2026-09-02"
# ── Set to None for live production mode
FORCE_DATE = None   # W23 historical test

def init_ee():
    try:
        ee.Initialize(project='fyp-flood-model')
    except Exception as e:
        print(f"Earth Engine initialization failed: {e}")
        raise

def get_latest_s1_date() -> datetime:
    """Query GEE for the most recent Sentinel-1 image over Pakistan."""
    print("Querying GEE for latest Sentinel-1 date ...")
    pakistan = (ee.FeatureCollection('USDOS/LSIB_SIMPLE/2017')
                .filter(ee.Filter.eq('country_na', 'Pakistan'))
                .geometry().simplify(maxError=1000))
    latest = (ee.ImageCollection('COPERNICUS/S1_GRD')
              .filterBounds(pakistan)
              .filter(ee.Filter.eq('instrumentMode', 'IW'))
              .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
              .sort('system:time_start', False)
              .first())
    ts = latest.get('system:time_start').getInfo()
    return datetime.utcfromtimestamp(ts / 1000.0)

def get_last_processed() -> datetime | None:
    if not os.path.exists(TRACKING_FILE):
        return None
    with open(TRACKING_FILE) as f:
        return datetime.fromisoformat(json.load(f)['last_processed_date'])

def save_last_processed(dt: datetime):
    with open(TRACKING_FILE, 'w') as f:
        json.dump({'last_processed_date': dt.isoformat()}, f)
    print(f"Saved tracking date: {dt}")

def run(cmd: list[str], label: str):
    print(f"\n>>> {label}")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {result.returncode}")

def main():
    init_ee()

    if FORCE_DATE:
        latest = datetime.fromisoformat(FORCE_DATE)
        print(f"--- HISTORICAL TEST MODE: forced date = {latest} ---")
    else:
        latest = get_latest_s1_date()
        print(f"Latest Sentinel-1 date : {latest}")

    last = get_last_processed()
    if last:
        print(f"Last processed date    : {last}")

    if last is not None and latest <= last:
        print("\nNo new data. Pipeline not triggered.")
        return

    print("\n>>> NEW DATA DETECTED — starting pipeline <<<")
    py = sys.executable

    try:
        run([py, "preprocess.py", latest.isoformat()],  "Phase 1 — Preprocess")
        run([py, "predict.py"],                          "Phase 2 — Predict")
        run([py, "upload.py"],                         "Phase 3 — Upload")
        save_last_processed(latest)
        print("\nPipeline completed successfully.")
    except RuntimeError as e:
        print(f"\nPipeline aborted: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
