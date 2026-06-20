"""
upload.py  —  Send flood predictions to the LittleLife backend API
===================================================================
Follows ML_INGESTION_GUIDE.md exactly:
  - POST /api/v1/internal/flood-predictions
  - X-Internal-Service-Key header
  - Max 500 tiles per batch, ~5 MB per batch
  - 0.25 s pause between batches
  - Validates geometry (shapely make_valid, force_2d, closed rings)
  - Drops confidence < 0.01 (server skips them anyway)
  - Checks len(ingested) + skipped == len(tiles_sent) invariant
  - Stops on first error — does NOT auto-retry to avoid duplicates
"""

import json, math, os, time
from datetime import datetime, timedelta, timezone

import requests
from shapely import force_2d, make_valid, set_precision
from shapely.geometry import mapping, shape

# ── Config (from environment — never hardcode secrets) ────────────────────────
try:
    from config import (
        INGESTION_ENDPOINT,
        API_KEY as CFG_KEY,
        DATA_PROCESSED_DIR,
        MODEL_VERSION,
        CONFIDENCE_FLOOR as MIN_CONFIDENCE,
        MAX_TILES_PER_BATCH as MAX_TILES,
        MAX_BODY_BYTES,
        PAUSE_BETWEEN_BATCHES_SEC as PAUSE_SECONDS,
        FORECAST_HORIZON_HOURS as FORECAST_HOURS,
    )
    URL = INGESTION_ENDPOINT
    API_KEY = CFG_KEY or os.environ.get("LITTLELIFE_INGEST_KEY", "")
    PRED_JSON = str(DATA_PROCESSED_DIR / "predictions.json")
    if not os.path.exists(PRED_JSON) and os.path.exists("temp_processed/predictions.json"):
        PRED_JSON = "temp_processed/predictions.json"
except ImportError:
    API_BASE       = os.environ.get("LITTLELIFE_API_BASE", "http://localhost:8080")
    API_KEY        = os.environ.get("LITTLELIFE_INGEST_KEY", "")
    URL            = f"{API_BASE}/api/v1/internal/flood-predictions"
    MODEL_VERSION  = "convlstm-unet-v3"
    MIN_CONFIDENCE = 0.01
    MAX_TILES      = 500
    MAX_BODY_BYTES = 5_000_000
    PAUSE_SECONDS  = 0.25
    FORECAST_HOURS = 48
    PRED_JSON      = "data/processed/predictions.json" if os.path.exists("data/processed/predictions.json") else "temp_processed/predictions.json"

# ── Geometry cleaning (from ML_INGESTION_GUIDE.md reference client) ───────────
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
            if -180 <= minx <= 180 and -90 <= miny <= 90:
                yield p

def clean(predictions):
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

def batches(tiles):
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

def send_run(tiles, valid_from, valid_until):
    if not API_KEY:
        raise ValueError("LITTLELIFE_INGEST_KEY env var is not set.")
    session = requests.Session()
    session.headers["X-Internal-Service-Key"] = API_KEY
    session.headers["Content-Type"] = "application/json"
    total_stored = total_skipped = 0
    for i, batch in enumerate(batches(tiles), start=1):
        body = {
            "model_version": MODEL_VERSION,
            "valid_from":    valid_from,
            "valid_until":   valid_until,
            "tiles":         batch
        }
        resp = session.post(URL, json=body, timeout=60)
        if resp.status_code != 201:
            raise RuntimeError(f"Batch {i} rejected: HTTP {resp.status_code}  {resp.text[:400]}")
        out = resp.json()
        sent = len(batch)
        stored  = len(out["ingested"])
        skipped = out["skipped"]
        if stored + skipped != sent:
            raise RuntimeError(f"Batch {i}: invariant broken — sent {sent}, got {stored}+{skipped}")
        if skipped == sent:
            raise RuntimeError(f"Batch {i}: server skipped ALL tiles — "
                               "check confidence_score field name or values")
        if skipped:
            print(f"  [batch {i}] WARNING: server skipped {skipped} tiles")
        print(f"  [batch {i}] sent {sent:,}  stored {stored:,}  skipped {skipped}")
        total_stored  += stored
        total_skipped += skipped
        time.sleep(PAUSE_SECONDS)
    return total_stored, total_skipped

def main(forecast_start: datetime):
    print(f"Loading predictions from {PRED_JSON} ...")
    with open(PRED_JSON, "r") as f:
        raw_preds = json.load(f)
    print(f"  {len(raw_preds):,} raw polygons loaded.")

    tiles, dropped = clean(raw_preds)
    print(f"  After cleaning: {len(tiles):,} tiles  (dropped: {dropped})")

    if not tiles:
        print("No tiles to send. Exiting.")
        return

    # validity window: forecast_start → forecast_start + 48 h  (RFC 3339 UTC)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    valid_from  = forecast_start.strftime(fmt)
    valid_until = (forecast_start + timedelta(hours=FORECAST_HOURS)).strftime(fmt)
    print(f"  valid_from : {valid_from}")
    print(f"  valid_until: {valid_until}")

    # Quick healthcheck
    try:
        hc = requests.get(f"{API_BASE}/healthz", timeout=10)
        print(f"  Server health: {hc.json()}")
    except Exception as e:
        print(f"  Warning: could not reach /healthz: {e}")

    print(f"Uploading {len(tiles):,} tiles in batches of up to {MAX_TILES} ...")
    stored, skipped = send_run(tiles, valid_from, valid_until)
    print(f"\nUpload complete.  Stored: {stored:,}   Skipped by server: {skipped}")

if __name__ == "__main__":
    # Called directly → use current time as forecast start
    main(datetime.now(timezone.utc))

