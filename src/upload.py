"""
upload.py — Send flood predictions to the LittleLife Go backend API
===================================================================
Follows littlelifego/ML_INGESTION_GUIDE.md:
  - POST /api/v1/internal/flood-predictions
  - X-Internal-Service-Key header
  - Max 500 tiles per batch, ~5 MB per batch
  - 0.25 s pause between batches
  - Validates geometry (shapely make_valid, force_2d, closed rings, WGS84 bounds)
  - Drops confidence < 0.01 (server skips them anyway)
  - Checks len(ingested) + skipped == len(tiles_sent) invariant
  - Stops on first error — does NOT auto-retry to avoid duplicates
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from shapely import force_2d, make_valid, set_precision
from shapely.geometry import mapping, shape

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from config import (  # noqa: E402
    API_BASE_URL,
    API_KEY as CFG_KEY,
    CONFIDENCE_FLOOR as MIN_CONFIDENCE,
    DATA_PROCESSED_DIR,
    DRY_RUN_UPLOAD,
    FORECAST_HORIZON_HOURS as FORECAST_HOURS,
    INGESTION_ENDPOINT,
    MAX_BODY_BYTES,
    MAX_TILES_PER_BATCH as MAX_TILES,
    MODEL_VERSION,
    PAUSE_BETWEEN_BATCHES_SEC as PAUSE_SECONDS,
)


def polygons_of(geom):
    if geom is None or geom.is_empty:
        return
    if not geom.is_valid:
        geom = make_valid(geom)
    if geom.geom_type == "Polygon":
        candidates = [geom]
    else:
        candidates = [p for part in getattr(geom, "geoms", []) for p in polygons_of(part)]
    for p in candidates:
        p = set_precision(force_2d(p), 1e-6)
        if p.geom_type == "Polygon" and not p.is_empty and p.is_valid and p.area > 0:
            minx, miny, maxx, maxy = p.bounds
            if -180 <= minx and maxx <= 180 and -90 <= miny and maxy <= 90:
                yield p


def clean(predictions: list[dict]) -> tuple[list[dict], dict[str, int]]:
    """
    predictions: list of {"boundary": geojson_dict, "confidence_score": float}
    Returns (api_tiles list, dropped counts dict)
    """
    tiles, seen = [], set()
    dropped = {"bad_confidence": 0, "below_floor": 0, "bad_geometry": 0, "duplicate": 0}
    for pred in predictions:
        conf = pred.get("confidence_score")
        if conf is None or not math.isfinite(conf) or not 0 <= conf <= 1:
            dropped["bad_confidence"] += 1
            continue
        if conf < MIN_CONFIDENCE:
            dropped["below_floor"] += 1
            continue
        try:
            raw = shape(pred["boundary"])
        except Exception:
            dropped["bad_geometry"] += 1
            continue
        polys = list(polygons_of(raw))
        if not polys:
            dropped["bad_geometry"] += 1
            continue
        for p in polys:
            key = (p.wkb_hex, round(conf, 6))
            if key in seen:
                dropped["duplicate"] += 1
                continue
            seen.add(key)
            tiles.append({"boundary": mapping(p), "confidence_score": round(float(conf), 6)})
    return tiles, dropped


def batches(tiles: list[dict]):
    batch, size = [], 0
    for t in tiles:
        n = len(json.dumps(t))
        if batch and (len(batch) >= MAX_TILES or size + n > MAX_BODY_BYTES):
            yield batch
            batch, size = [], 0
        batch.append(t)
        size += n
    if batch:
        yield batch


def check_server_health(api_base: str) -> None:
    for path in ("/readyz", "/healthz"):
        try:
            resp = requests.get(f"{api_base}{path}", timeout=10)
            if resp.status_code == 200:
                print(f"  Server {path}: {resp.json()}")
                return
            print(f"  Warning: {path} returned HTTP {resp.status_code}")
        except Exception as exc:
            print(f"  Warning: could not reach {api_base}{path}: {exc}")


def send_run(
    tiles: list[dict],
    valid_from: str,
    valid_until: str,
    url: str,
    api_key: str,
) -> tuple[int, int]:
    if not api_key:
        raise ValueError("LITTLELIFE_INGEST_KEY env var is not set.")

    session = requests.Session()
    session.headers["X-Internal-Service-Key"] = api_key
    session.headers["Content-Type"] = "application/json"

    total_stored = 0
    total_skipped = 0
    batch_list = list(batches(tiles))
    for i, batch in enumerate(batch_list, start=1):
        body = {
            "model_version": MODEL_VERSION,
            "valid_from": valid_from,
            "valid_until": valid_until,
            "tiles": batch,
        }
        resp = session.post(url, json=body, timeout=60)
        if resp.status_code != 201:
            raise RuntimeError(f"Batch {i}/{len(batch_list)} rejected: HTTP {resp.status_code} {resp.text[:400]}")

        out = resp.json()
        sent = len(batch)
        stored = len(out["ingested"])
        skipped = out["skipped"]
        if stored + skipped != sent:
            raise RuntimeError(f"Batch {i}: invariant broken — sent {sent}, got {stored}+{skipped}")
        if skipped == sent:
            raise RuntimeError(
                f"Batch {i}: server skipped ALL tiles — check confidence_score field name or values"
            )
        if skipped:
            print(f"  [batch {i}/{len(batch_list)}] WARNING: server skipped {skipped} tiles")
        print(f"  [batch {i}/{len(batch_list)}] sent {sent:,}  stored {stored:,}  skipped {skipped}")
        total_stored += stored
        total_skipped += skipped
        if i < len(batch_list):
            time.sleep(PAUSE_SECONDS)
    return total_stored, total_skipped


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload cleaned flood prediction polygons to LittleLife Go API.")
    parser.add_argument(
        "--predictions",
        default=None,
        help="Path to predictions.json (defaults to data/processed/predictions.json).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=DRY_RUN_UPLOAD,
        help="Validate, clean, and batch polygons without sending HTTP requests.",
    )
    return parser.parse_args(argv)


def main(forecast_start: datetime | None = None, argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if forecast_start is None:
        # Use current UTC time so live-tested forecasts are immediately active
        # for the Go API and Agentic Orchestrator (valid_from <= now < valid_until).
        forecast_start = datetime.now(timezone.utc)

    pred_path = Path(args.predictions) if args.predictions else (DATA_PROCESSED_DIR / "predictions.json")
    if not pred_path.exists() and Path("temp_processed/predictions.json").exists():
        pred_path = Path("temp_processed/predictions.json")

    print(f"Loading predictions from {pred_path} ...")
    with open(pred_path, "r", encoding="utf-8") as f:
        raw_preds = json.load(f)
    print(f"  {len(raw_preds):,} raw polygons loaded.")

    tiles, dropped = clean(raw_preds)
    print(f"  After cleaning: {len(tiles):,} tiles  (dropped: {dropped})")

    if not tiles:
        print("No tiles to send. Exiting.")
        return

    # Risk tier breakdown for operational visibility
    high = sum(1 for t in tiles if t["confidence_score"] >= 0.67)
    med = sum(1 for t in tiles if 0.34 <= t["confidence_score"] < 0.67)
    low = sum(1 for t in tiles if t["confidence_score"] < 0.34)
    print(f"  Risk breakdown: high={high:,} (>=0.67), medium={med:,} (0.34-0.67), low={low:,} (<0.34)")

    fmt = "%Y-%m-%dT%H:%M:%SZ"
    valid_from = forecast_start.strftime(fmt)
    valid_until = (forecast_start + timedelta(hours=FORECAST_HOURS)).strftime(fmt)
    print(f"  model_version: {MODEL_VERSION}")
    print(f"  valid_from   : {valid_from}")
    print(f"  valid_until  : {valid_until} (+{FORECAST_HOURS}h)")

    batch_list = list(batches(tiles))
    print(f"  Planned batches: {len(batch_list)} (max {MAX_TILES} tiles / {MAX_BODY_BYTES:,} bytes)")

    if args.dry_run:
        print("DRY RUN: validation and batching succeeded; skipping HTTP upload.")
        return

    api_base = os.environ.get("LITTLELIFE_API_BASE", API_BASE_URL).rstrip("/")
    url = f"{api_base}/api/v1/internal/flood-predictions"
    api_key = os.environ.get("LITTLELIFE_INGEST_KEY", CFG_KEY)

    check_server_health(api_base)

    print(f"Uploading {len(tiles):,} tiles to {url} ...")
    stored, skipped = send_run(tiles, valid_from, valid_until, url=url, api_key=api_key)
    print(f"\nUpload complete.  Stored: {stored:,}   Skipped by server: {skipped}")


if __name__ == "__main__":
    main()
