"""
trigger.py — Sentinel-1 monitor and automatic ML pipeline orchestrator
======================================================================
Runs the full 3-phase flood forecasting pipeline:
  1. preprocess.py -> downloads 4 weekly GEE composites, extracts normalized patches
  2. predict.py    -> runs ResNet-34 + ConvLSTM + U-Net inference, polygonizes flood zones
  3. upload.py     -> validates, batches, and POSTs polygons to LittleLife Go backend

Two operating modes (configured via LITTLELIFE_PIPELINE_MODE or --mode):
  - fixed_weeks (DEFAULT for live cloud testing):
      Fetches ONLY the configured April-1 season weeks (default: 2026 W19-W22:
      2026-08-05, 2026-08-12, 2026-08-19, 2026-08-26 -> forecast W23 2026-09-02).
      Does NOT query live GEE for other dates.
  - live:
      Queries GEE for the latest Sentinel-1 acquisition over Pakistan and triggers
      whenever a newer pass arrives compared to configs/last_processed_s1_date.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from config import (  # noqa: E402
    DRY_RUN_UPLOAD,
    FORCE_RUN,
    PIPELINE_MODE,
    REDOWNLOAD_RAW,
    SKIP_UPLOAD,
    SRC_DIR,
    TARGET_END_WEEK,
    TARGET_START_WEEK,
    TARGET_YEAR,
    TRACKING_FILE,
    WEEK_LENGTH_DAYS,
    week_range_dates,
)


def get_latest_s1_date() -> datetime:
    """Query GEE for the most recent Sentinel-1 IW VV image over Pakistan (live mode only)."""
    import ee
    from gee_auth import init_ee

    init_ee()
    print("Querying GEE for latest Sentinel-1 date ...")
    pakistan = (
        ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017")
        .filter(ee.Filter.eq("country_na", "Pakistan"))
        .geometry()
        .simplify(maxError=1000)
    )
    latest = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(pakistan)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .sort("system:time_start", False)
        .first()
    )
    ts = latest.get("system:time_start").getInfo()
    return datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc).replace(tzinfo=None)


def get_last_processed(tracking_file: Path) -> datetime | None:
    if not tracking_file.exists():
        return None
    with open(tracking_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    raw = data.get("last_processed_date")
    if not raw:
        return None
    return datetime.fromisoformat(raw).replace(tzinfo=None)


def save_last_processed(
    tracking_file: Path,
    dt: datetime,
    mode: str,
    weeks_summary: list[str] | None = None,
) -> None:
    tracking_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "last_processed_date": dt.isoformat(),
        "mode": mode,
        "target_weeks": weeks_summary or [],
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    tmp = tracking_file.with_suffix(".tmp.json")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    tmp.replace(tracking_file)
    print(f"Saved tracking state to {tracking_file}: {dt.isoformat()}")


def run(cmd: list[str], label: str) -> None:
    print(f"\n>>> {label}", flush=True)
    print("    Command:", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    result = subprocess.run(cmd, check=False, env=env)
    if result.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {result.returncode}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LittleLife ML automatic flood forecasting pipeline trigger.")
    parser.add_argument(
        "--mode",
        choices=["fixed_weeks", "live"],
        default=PIPELINE_MODE if PIPELINE_MODE in {"fixed_weeks", "live"} else "fixed_weeks",
        help="fixed_weeks fetches ONLY the specified April-1 season weeks (default); live polls GEE S1.",
    )
    parser.add_argument("--year", type=int, default=TARGET_YEAR, help=f"Target season year (default: {TARGET_YEAR})")
    parser.add_argument("--start-week", type=int, default=TARGET_START_WEEK, help=f"Start week from April 1 (default: {TARGET_START_WEEK})")
    parser.add_argument("--end-week", type=int, default=TARGET_END_WEEK, help=f"End week from April 1 (default: {TARGET_END_WEEK})")
    parser.add_argument("--force", action="store_true", default=FORCE_RUN, help="Run even if tracking date is already processed.")
    parser.add_argument("--redownload", action="store_true", default=REDOWNLOAD_RAW, help="Force re-download of GEE GeoTIFFs.")
    parser.add_argument("--local", action="store_true", default=False, help="Use locally cached GeoTIFFs (no GEE calls).")
    parser.add_argument("--skip-upload", action="store_true", default=SKIP_UPLOAD, help="Skip Phase 3 upload to Go API.")
    parser.add_argument("--dry-run", action="store_true", default=DRY_RUN_UPLOAD, help="Run Phase 3 upload in --dry-run mode.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = parse_args(argv)
    tracking_file = Path(TRACKING_FILE)
    py = sys.executable

    preprocess_script = str(SRC_DIR / "preprocess.py")
    predict_script = str(SRC_DIR / "predict.py")
    upload_script = str(SRC_DIR / "upload.py")

    weeks_summary: list[str] = []

    if args.mode == "fixed_weeks":
        week_pairs = week_range_dates(args.year, args.start_week, args.end_week)
        latest = week_pairs[-1][1] + timedelta(days=WEEK_LENGTH_DAYS)
        weeks_summary = [f"{args.year}_W{w:02d}_{d.strftime('%Y-%m-%d')}" for w, d in week_pairs]
        print("============================================================")
        print("  LITTLELIFE ML PIPELINE — FIXED-WEEK LIVE MODE (APRIL-1)")
        print("============================================================")
        print(f"  Target weeks : {args.year} W{args.start_week:02d}-W{args.end_week:02d}")
        for w, d in week_pairs:
            w_end = d + timedelta(days=WEEK_LENGTH_DAYS)
            print(f"    W{w:02d} : {d.strftime('%Y-%m-%d')} -> {w_end.strftime('%Y-%m-%d')}")
        print(f"  Trigger date : {latest.strftime('%Y-%m-%d')} (start of W{args.end_week + 1:02d})")
        print("============================================================")

        preprocess_cmd = [
            py,
            preprocess_script,
            "--year", str(args.year),
            "--start-week", str(args.start_week),
            "--end-week", str(args.end_week),
        ]
    else:
        latest = get_latest_s1_date()
        print(f"Latest Sentinel-1 date : {latest}")
        preprocess_cmd = [py, preprocess_script, latest.isoformat()]

    if args.local:
        preprocess_cmd.append("--local")
    if args.redownload:
        preprocess_cmd.append("--redownload")

    last = get_last_processed(tracking_file)
    if last:
        print(f"Last processed date    : {last}")

    if not args.force and last is not None and latest <= last:
        print("\nTarget date already processed. Pipeline not triggered (pass --force or LITTLELIFE_FORCE_RUN=true to re-run).")
        return

    print("\n>>> STARTING LITTLELIFE ML PIPELINE <<<")

    try:
        run(preprocess_cmd, "Phase 1 — Preprocess (GEE Download & Patch Extraction)")
        run([py, predict_script], "Phase 2 — Predict (Model Inference & Polygonization)")

        if args.skip_upload:
            print("\n>>> Phase 3 — Upload SKIPPED (--skip-upload / LITTLELIFE_SKIP_UPLOAD=true)")
        else:
            upload_cmd = [py, upload_script]
            if args.dry_run:
                upload_cmd.append("--dry-run")
            run(upload_cmd, "Phase 3 — Upload (Backend Ingestion)")

        if not args.skip_upload and not args.dry_run:
            save_last_processed(tracking_file, latest, mode=args.mode, weeks_summary=weeks_summary)
        else:
            print("\nNote: tracking date not advanced because upload was skipped or dry-run.")
        print("\nPipeline completed successfully.")
    except RuntimeError as exc:
        print(f"\nPipeline aborted: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
