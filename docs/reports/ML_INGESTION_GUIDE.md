# Sending flood forecasts to the LittleLife API

**For:** the ML / forecasting backend team. You need to know Python and GeoJSON; you don't need to know anything about our backend.

**Applies to:** the API build that has the *ingest floor* (tiles below `0.01` are not stored) and the `skipped` field in the response. **Quick self-check:** a successful response contains a `"skipped"` key. If yours doesn't, you are talking to an older build — ask us to deploy the current one before you rely on anything below.

**Contents:** [1. Short version](#1-the-short-version) · [2. Routes](#2-routes) · [3. Authentication & headers](#3-authentication--headers) · [4. The request](#4-the-request) · [5. What the server does](#5-what-the-server-does-with-your-tiles) · [6. The response](#6-the-response) · [7. Batching](#7-batching) · [8. Sending clean data](#8-sending-clean-data) · [9. Failures & retries](#9-failures--retries) · [10. Known limitations](#10-known-limitations) · [11. Differences from the old draft](#11-differences-from-the-earlier-draft-contract) · [12. Reference client](#12-reference-client-python) · [13. curl](#13-curl-example) · [14. For our ops team](#14-for-our-ops-team-removing-a-run)

---

## 1. The short version

- **One route to write to:** `POST /api/v1/internal/flood-predictions`, authenticated with an `X-Internal-Service-Key` header.
- **One request = one batch of tiles** that share a `model_version` and a validity window. **At most 500 tiles and (our advice) about 5 MB per request. Send batches one at a time.**
- **A tile is a polygon plus a confidence number in `[0, 1]`.** You never send a risk level — the server works it out.
- **Send clean data.** The server does **not** repair or reject bad geometry, and some bad geometry **breaks the map for everyone** (see [section 8](#8-sending-clean-data)). Validate before you send.
- **Every request is all-or-nothing.** If it fails, nothing from it was stored.
- **Always check the response:** `len(ingested) + skipped` must equal the number of tiles you sent.
- **There is no idempotency key.** If a request times out and you don't know whether it landed, don't blindly re-send it ([section 9](#9-failures--retries)).

---

## 2. Routes

| Route | Auth | What it's for |
|---|---|---|
| **`POST /api/v1/internal/flood-predictions`** | `X-Internal-Service-Key` | **The only write route you need.** Ingest a batch of tiles. |
| `GET /healthz` | none | Liveness. Returns `{"status":"alive"}`. |
| `GET /readyz` | none | Readiness. Returns `{"checks":{"postgres":"up","redis":"up"},"status":"ready"}` when the API can reach its dependencies. A cheap preflight before a long run. |
| `GET /api/v1/map/flood-overlay?bbox=west,south,east,north` | none | See what **citizens** will see for a map rectangle (only model tiles at `medium` or above). Handy for eyeballing your output. |
| `GET /api/v1/flood-predictions?region_id=<uuid>` | none | The *current* predictions (metadata only, no geometry) for one region. |

The `/healthz` and `/readyz` routes are at the root; everything else is under `/api/v1`. There are admin routes that show everything (including low-confidence tiles) but they need an admin login, not your key — ask us if you want a walkthrough of your data.

**Base URL:** local development is `http://localhost:8080`. For any shared environment, ask us — and use `https://` for everything except local development (the key travels in a header).

---

## 3. Authentication & headers

| Header | Required | Value / notes |
|---|---|---|
| `X-Internal-Service-Key` | **yes** | The shared secret. Header names are case-insensitive. A missing, empty or wrong key gets `401 {"error":"invalid or missing service key"}`. A user login token (JWT) is **not** accepted on this route. |
| `Content-Type` | recommended | `application/json`. The server parses the body as JSON regardless, but send the right type. |
| `Accept-Encoding` | optional | `gzip`. Most HTTP clients (including Python `requests`) send it automatically; the response is then compressed. **Do not compress your request body** — a gzip-encoded request is rejected with `400`. |

**The secret.** It's a single value configured on the API server (as `ML_SERVICE_API_KEY`) and handed to you out-of-band. Keep it in your secret store or an environment variable — never in git, never in a URL, never in logs. If it leaks or needs rotating, tell us: it changes on both sides at once.

---

## 4. The request

```http
POST /api/v1/internal/flood-predictions
X-Internal-Service-Key: <secret>
Content-Type: application/json
```
```json
{
  "model_version": "convlstm-unet-v3",
  "valid_from":  "2026-09-25T06:00:00Z",
  "valid_until": "2026-09-27T06:00:00Z",
  "tiles": [
    {
      "boundary": {
        "type": "Polygon",
        "coordinates": [[[67.50, 24.50], [67.60, 24.50], [67.60, 24.60], [67.50, 24.60], [67.50, 24.50]]]
      },
      "confidence_score": 0.82,
      "probability_raster_url": "s3://littlelife-ml/2026-09-25/tile-0001.tif",
      "uncertainty_score": 0.10
    }
  ]
}
```

**Envelope (shared by every tile in the request)**

| Field | Required | Rules |
|---|---|---|
| `model_version` | yes | Non-blank string. Stored as-is and shown in admin views — use the model release, e.g. `convlstm-unet-v3`. |
| `valid_from` | yes | RFC 3339 timestamp **with a time**: `2026-09-25T06:00:00Z`. A UTC offset (`+05:00`) is fine; a bare date (`2026-09-25`) is rejected. |
| `valid_until` | yes | Same format; must be **strictly after** `valid_from`. |
| `tiles` | yes | Non-empty array, **at most 500** entries. |

**Per tile**

| Field | Required | Rules |
|---|---|---|
| `boundary` | yes | A GeoJSON **`Polygon`** object (just the geometry — not a `Feature`, not a `MultiPolygon`). `[longitude, latitude]` order, WGS 84 (EPSG:4326), closed ring, 2D. **Read [section 8](#8-sending-clean-data) before you send anything.** |
| `confidence_score` | yes, in practice | A JSON **number** from `0` to `1`. **Not enforced as "required":** if it's missing, `null`, or the key is misspelled, it silently becomes `0`, which is below the floor, so the tile is *skipped*. A string (`"0.5"`) is a `400`. Outside `[0, 1]` is a `400` for the **whole batch**. |
| `probability_raster_url` | no | Any string (or `null`). Stored and returned by `GET /flood-predictions`; not validated, not used by the map. |
| `uncertainty_score` | no | Any number (or `null`). Not validated — keep it in `[0, 1]` by convention. |

**Fields the API doesn't know are silently ignored — not rejected.** That includes everything from the earlier draft contract (`region_id`, `layers`, `projected_for`, `generated_at`) and, on purpose, `risk_level`: sending `"risk_level": "high"` with `confidence_score: 0.02` is stored as **low**. A misspelled *required* field will usually surface as a `400`; a misspelled *optional* one (like `confidence`) will not — see the `skipped` check below.

---

## 5. What the server does with your tiles

For each request, in one database transaction:

1. **Validate the envelope** (model_version, both timestamps, tile count).
2. **For every tile: check `confidence_score` is within `[0, 1]`** — even tiles that are about to be skipped. One bad value rejects the whole batch.
3. **Skip tiles below `0.01`.** They're counted in `skipped` and **not stored**. (The floor is inclusive: exactly `0.01` is stored.) A tile with no predicted flooding isn't a hazard zone; in the first real export, 72.7% of tiles were exactly `0` and another 7.4% were under `0.01`.
4. **Store the rest**, computing the fields you don't send:

| Server-set field | Value |
|---|---|
| `risk_level` | `confidence_score < 0.34` → **low** · `< 0.67` → **medium** · `≥ 0.67` → **high** |
| `generated_at` | The time the server received the request (not something you send). |
| Zone status / source | `active` / `ai_prediction`. |
| Region | Not stored. A zone's region is worked out by location whenever someone asks, so you never need a region id. |

**What happens to your data next:**

| `confidence_score` | Stored? | `risk_level` | Who sees it |
|---|---|---|---|
| `< 0.01` | no (skipped) | — | nobody |
| `0.01` – `< 0.34` | yes | low | **admins only** (map with a min-probability slider) |
| `0.34` – `< 0.67` | yes | medium | citizens **and** admins |
| `≥ 0.67` | yes | high | citizens **and** admins |

Citizens are only ever shown model tiles at `medium` or above, and the app colours them by `confidence_score` (green → yellow → red in our prototype). The personal "am I in a hazard zone?" check uses the same zones. So the number you choose for `confidence_score` directly decides what the public sees.

---

## 6. The response

**Success — `201 Created`:**
```json
{
  "ingested": [
    {
      "flood_prediction_id": "3cd04e25-f87e-43c4-bbad-9ada27c269df",
      "hazard_zone_id": "64d07a4b-6f35-485d-95b0-5ffcc4d599ba",
      "risk_level": "high",
      "confidence_score": 0.82,
      "boundary": { "type": "Polygon", "coordinates": [ ... ] }
    }
  ],
  "skipped": 0
}
```
`ingested` has one entry per **stored** tile, **in the order you sent them**, and echoes each boundary back (so responses are as big as your request — gzip helps).

> **The invariant to check on every response: `len(ingested) + skipped == len(tiles you sent)`.**
> **And treat a large `skipped` as an alarm.** If you already filter below `0.01`, `skipped` should be `0`. `skipped == len(tiles)` almost always means a misspelled `confidence_score` key, or scores on the wrong scale (values that are all tiny, like `0.000–0.005`).

A batch made *only* of tiles below the floor is not an error: `201` with `"ingested": []` and `skipped` equal to the batch size.

**Errors — for every non-`201`, nothing from that request was stored:**

| Status | Body | Cause |
|---|---|---|
| `401` | `{"error":"invalid or missing service key"}` | Missing/empty/wrong `X-Internal-Service-Key` (or a user JWT sent instead). |
| `400` | `{"error":"invalid request","detail":"…"}` | Body isn't JSON; a field has the wrong type (e.g. `confidence_score` as a string); `model_version`, `valid_from`, `valid_until` or `tiles` missing; a timestamp that isn't RFC 3339 with a time; `tiles` is `null` or not an array; a gzip-compressed body. `detail` is a human-readable message, **not stable** — don't parse it. |
| `400` | `{"error":"at least one tile is required"}` | `"tiles": []` |
| `400` | `{"error":"too many tiles in one request — submit in smaller batches"}` | More than 500 tiles. |
| `400` | `{"error":"confidence_score must be between 0 and 1"}` | Any tile outside `[0, 1]` (including ones that would have been skipped). |
| `400` | `{"error":"model_version is required"}` | Blank/whitespace `model_version`. |
| `400` | `{"error":"valid_from must be before valid_until"}` | Equal or reversed timestamps. |
| `400` | `{"error":"boundary is required"}` | A tile without a `boundary` key. |
| `500` | `{"error":"internal server error"}` | Usually a `boundary` that isn't a plain GeoJSON `Polygon` — see [section 8](#8-sending-clean-data). The whole batch is rolled back. |

**The response never says *which* tile was bad.** Validate locally before sending; if the server rejects a batch anyway, split it in half and retry the halves to find the culprit (safe, because a rejected batch stored nothing).

---

## 7. Batching

Send a big run as several requests. The limits:

- **Max 500 tiles per request** (hard: `400` above it).
- **Keep each request under about 5 MB** (our advice, not enforced — see the measurements). The server allows 15 seconds to read your request and 15 seconds to write the response.
- **One request at a time, in order.** We've only tested sequential sending, and it keeps the database calm. Pause a moment between batches (we used 250 ms).
- **Every batch of the same run uses the same `model_version` and the same `valid_from` / `valid_until`.**

Measured on the same machine as the API (add your own network time):

| Request | Size | Server time |
|---|---|---|
| 250 simple 5-point tiles | ~40 KB | ~0.2 s |
| 500 tiles × 100 vertices | ~2 MB | ~0.4 s |
| 500 tiles × 500 vertices | ~10 MB | ~1.0 s |
| 50 tiles × 5,000 vertices | ~10 MB | ~0.8 s |

For scale: the first real export (19,964 tiles) went in as 81 requests of 250 and took 26–40 s in total — and 80% of it was below the floor.

If your polygons are large, batch by **bytes as well as by count** (the reference client in [section 12](#12-reference-client-python) does).

**Validity window.** `valid_from` / `valid_until` say when this forecast applies; use the run time (or a few minutes before it, to absorb clock skew) and the end of the forecast horizon. A prediction whose window hasn't started yet is not "current" in `GET /flood-predictions` until it does. (See [section 10](#10-known-limitations): the map itself doesn't look at the window.)

---

## 8. Sending clean data

**This is the part that matters most.** The server checks that the JSON is well-formed and that `confidence_score` is in range. It does **not** check that a `boundary` is a sensible shape — and a bad one can break map requests for *everyone* whose view touches it. We tested each of these against the live API:

| What you send as `boundary` | What the API does | Consequence |
|---|---|---|
| A valid, closed `Polygon` (holes are fine) | `201`, stored | ✅ |
| `MultiPolygon`, a `Feature` wrapper, `Point`, `LineString`, coordinates with a Z value, a JSON *string* of GeoJSON, `{}`, `null` | **`500`**, whole batch rolled back | Nothing stored. Split MultiPolygons into Polygons; send only the bare 2D geometry. |
| `"coordinates": []` (empty) | `201`, **stored** | An empty polygon: invisible, but junk in the database. |
| A ring with fewer than 4 points | `201`, **stored** | ⚠️ **Any map request whose view touches it fails with `500`.** |
| A ring whose last point ≠ first (not closed) | `201`, **stored** | ⚠️ **The personal risk-check fails with `500` for any point whose nearest zone is this shape.** |
| Self-intersecting "bow-tie" | `201`, **stored** | An invalid geometry in the database; spatial answers near it can be wrong. |
| Zero area (all points identical) | `201`, **stored** | Invalid geometry. |
| Longitude outside ±180 (e.g. `200`, or projected metres like UTM) | `201`, **stored** | A shape in the wrong place. |
| **Latitude and longitude swapped** | `201`, **stored** | A perfectly valid shape **in the wrong place** — no error anywhere. Easy to do; check it. |

**Checklist — do all of it before you POST:**

1. **Exactly a `Polygon`.** Explode a `MultiPolygon` into separate tiles that each carry the same `confidence_score`.
2. **`[longitude, latitude]` order, WGS 84 (EPSG:4326).** GeoJSON is lon-first; many GIS/ML libraries are lat-first. A quick sanity check: for Pakistan, the first number is roughly `60–77` and the second `23–37`.
3. **Closed ring with at least 4 points** (first point repeated as the last).
4. **Valid geometry** — `shapely` `geom.is_valid`; repair with `shapely.make_valid(geom)`, then re-explode the result.
5. **2D only** (`shapely.force_2d`), **non-empty, non-zero area.**
6. **Round to about 6 decimal places** (~0.1 m) and simplify where you can — vertices are what make a request big.
7. **De-duplicate.** The API stores every tile you send; the same polygon twice is two zones.
8. **`confidence_score` finite and in `[0, 1]`**, and **drop anything below `0.01`** (the server would skip it anyway; don't spend the bandwidth).

**What to send (product-wise).**

- **Polygons of the predicted flood *extent*** — threshold the probability raster and polygonize it (`rasterio.features.shapes` → `shapely`) — **not the model's patch bounding boxes.** The citizen map fills each polygon, so a ~55 km box reads as "everything in this square is flooded". (The first export used the patch boxes as a stand-in; polygonized extents are what the map is designed for.)
- **`confidence_score` should be a probability-like number that grows with how likely / how much the area is flooded.** Avoid near-binary values: in the first export `peak_prob` was exactly `0` or exactly `1` for 99.2% of tiles, which would have put almost everything in `low` or `high` with nothing in `medium`; the mean pixel probability gave a usable spread, so that's what we loaded. The `0.34` / `0.67` cut-offs and the `0.01` floor are set on the backend — if your model's scores are calibrated differently, tell us and we'll adjust them together.

---

## 9. Failures & retries

| You get | Was anything stored? | What to do |
|---|---|---|
| `201` | Yes — exactly what's in `ingested` | Check the invariant, move to the next batch. |
| `400` | **No** | Fix the data (bisect the batch if you can't tell which tile). Re-sending the same batch will fail the same way. |
| `401` | **No** | Wrong/missing key. Stop and check the secret. |
| `500` | **No** (rolled back) | Almost always a bad `boundary` type. Fix and re-send; if it persists with clean data, tell us. |
| **No response** — timeout, connection reset, `502/503/504` from a gateway | **Unknown** | The batch may or may not have landed. **There is no idempotency key, so re-sending can store the same tiles twice** (we tested it: sending the same request twice stores everything twice). **Don't auto-retry.** Log which batch it was and roughly when, stop the run, and tell us — we can check and remove duplicates ([section 14](#14-for-our-ops-team-removing-a-run)). |

Keeping requests small and fast (section 7) makes the "unknown" case rare.

---

## 10. Known limitations

Please be aware of these — they're gaps in the API today, not things you did wrong.

1. **A new run does not replace the previous one.** Every stored tile stays *active* on the map until someone resolves it, so sending an area again shows it twice (the test export shows the same boxes up to 31 deep). The old draft contract says a new run should retire the previous run's zones; that isn't built (it needs a way to tell which requests belong to the same run). **Until it is: tell us before you send a second run covering an area we already have, and we'll clear the old one.**
2. **No forecast horizons.** One request is one snapshot with one validity window; there is no `projected_for` per tile. If you send several horizons (now / +12 h / +48 h), they all appear on the map at once. Send **one** time slice per run for now, and tell us if you need horizons.
3. **The map ignores the validity window.** It only looks at whether a zone is *active*; `valid_until` only affects `GET /flood-predictions` ("current" predictions). Zones stay on the map after `valid_until` until resolved.
4. **Geometry isn't validated** — see [section 8](#8-sending-clean-data). Hardening this is on our list; until then the burden is on the sender.
5. **No read-back for your key.** You can't list or delete what you sent. Use the public overlay route to look, or ask us.
6. **No de-duplication and no idempotency** ([section 9](#9-failures--retries)).

---

## 11. Differences from the earlier draft contract

If you have `FLOOD_PREDICTION_DATA_CONTRACT.md` (Parts 3–4), **this guide replaces it**. The implemented API is simpler and different:

| Earlier draft | What's actually built |
|---|---|
| Body has `region_id` and `generated_at` | Neither is accepted (ignored). The server sets `generated_at`; regions are worked out by location. |
| `layers[]` per run, each with `projected_for` (current / +12 h / +48 h) | **`tiles[]`**, no `projected_for`, one snapshot per request — see limitation 2. |
| Per-layer `risk_level` | Never sent; computed from `confidence_score`. |
| `hazard_zones.projected_for` etc. in the database | Not built. |
| A new run resolves the previous run's zones | Not built — limitation 1. |
| Route `POST /api/v1/internal/flood-predictions` | ✅ Same route. |
| Shared-secret service auth | ✅ `X-Internal-Service-Key`. |
| Polygon **and** raster per layer, polygon must be a real vector output | ✅ Polygon required; the raster URL is an optional string. |

---

## 12. Reference client (Python)

A working, tested starting point: it cleans the geometry, splits into batches by count **and** size, sends them in order, checks the invariant on every response, and **stops on the first problem**. It needs `pip install requests shapely`.

```python
"""Reference client: send one flood-forecast run to the LittleLife API - cleaned, batched, and checked.

Needs:  pip install requests shapely
Env:    LITTLELIFE_API_BASE   e.g. https://api.example.com   (no trailing slash)
        LITTLELIFE_INGEST_KEY the shared secret (from your secret store - never commit it)
"""
import json
import math
import os
import time
from datetime import datetime, timedelta, timezone

import requests
from shapely import force_2d, make_valid, set_precision
from shapely.geometry import mapping

URL = f"{os.environ['LITTLELIFE_API_BASE']}/api/v1/internal/flood-predictions"
KEY = os.environ["LITTLELIFE_INGEST_KEY"]

MIN_CONFIDENCE = 0.01        # the server drops anything below this anyway - don't spend bandwidth on it
MAX_TILES = 500              # hard cap per request (the server answers 400 above it)
MAX_BODY_BYTES = 5_000_000   # our own cap, so a request stays well inside the server's 15 s timeouts
PAUSE_SECONDS = 0.25         # breathing room for the database; send batches one at a time, in order


def polygons_of(geom):
    """Yield clean, valid, 2D Polygons from whatever shapely gives us (Polygon, MultiPolygon, collections...)."""
    if geom is None or geom.is_empty:
        return
    if not geom.is_valid:
        geom = make_valid(geom)                      # repairs bow-ties, unclosed and degenerate rings
    if geom.geom_type == "Polygon":
        candidates = [geom]
    else:                                            # MultiPolygon / GeometryCollection: keep the polygonal parts
        candidates = [p for part in getattr(geom, "geoms", []) for p in polygons_of(part)]
    for p in candidates:
        p = set_precision(force_2d(p), 1e-6)         # drop Z, round to ~0.1 m
        if p.geom_type == "Polygon" and not p.is_empty and p.is_valid and p.area > 0:
            yield p


def in_range(p):
    minx, miny, maxx, maxy = p.bounds
    return -180 <= minx and maxx <= 180 and -90 <= miny and maxy <= 90


def clean(features):
    """features: iterable of (shapely_geometry, confidence). Returns (api_tiles, dropped_counts).

    One input feature can become several tiles (a MultiPolygon is split); each tile keeps the confidence.
    """
    tiles, seen = [], set()
    dropped = {"bad_confidence": 0, "below_floor": 0, "bad_geometry": 0, "duplicate": 0}
    for geom, conf in features:
        if conf is None or not math.isfinite(conf) or not 0 <= conf <= 1:
            dropped["bad_confidence"] += 1
            continue
        if conf < MIN_CONFIDENCE:
            dropped["below_floor"] += 1
            continue
        polys = [p for p in polygons_of(geom) if in_range(p)]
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
    """Yield lists of tiles: at most MAX_TILES each, and at most ~MAX_BODY_BYTES once serialised."""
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


def window(run_time, hours=48):
    """The validity window as the API wants it: RFC 3339, UTC, 'Z' suffix."""
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    return run_time.strftime(fmt), (run_time + timedelta(hours=hours)).strftime(fmt)


def send_run(tiles, model_version, valid_from, valid_until):
    """POST the tiles in batches. Raises on the first problem; returns (stored, skipped)."""
    session = requests.Session()
    session.headers["X-Internal-Service-Key"] = KEY
    stored = skipped = 0
    for i, batch in enumerate(batches(tiles), start=1):
        body = {"model_version": model_version, "valid_from": valid_from, "valid_until": valid_until, "tiles": batch}
        resp = session.post(URL, json=body, timeout=60)
        if resp.status_code != 201:
            # 4xx/5xx: the server rolled the whole batch back - nothing from it was stored.
            raise RuntimeError(f"batch {i} rejected: HTTP {resp.status_code} {resp.text[:300]}")
        out = resp.json()
        if len(out["ingested"]) + out["skipped"] != len(batch):
            raise RuntimeError(f"batch {i}: sent {len(batch)} but got {len(out['ingested'])} stored + {out['skipped']} skipped")
        if out["skipped"] == len(batch):
            raise RuntimeError(f"batch {i}: the server skipped EVERY tile - misspelled field, or all confidences below its floor?")
        if out["skipped"]:
            print(f"warning: batch {i}: server skipped {out['skipped']} tiles we had already filtered - has its floor changed?")
        stored += len(out["ingested"])
        skipped += out["skipped"]
        print(f"batch {i}: sent {len(batch)}, stored {len(out['ingested'])}, skipped {out['skipped']}")
        time.sleep(PAUSE_SECONDS)
    return stored, skipped
```

**Using it:**

```python
from datetime import datetime, timezone
import ml_ingest_client as c

# my_model_output() yields (shapely_geometry, confidence) - polygons of predicted flood extent
tiles, dropped = c.clean(my_model_output())
print("dropped before sending:", dropped)        # e.g. {'bad_confidence': 0, 'below_floor': 31842, 'bad_geometry': 3, 'duplicate': 0}

valid_from, valid_until = c.window(datetime.now(timezone.utc), hours=48)
stored, skipped = c.send_run(tiles, "convlstm-unet-v3", valid_from, valid_until)
print(f"stored {stored}, skipped by the server {skipped}")
```

We ran this against the live API with deliberately dirty input — bow-ties, MultiPolygons, NaN and out-of-range confidences, Z coordinates, longitude 200, degenerate rings, duplicates: it repaired or dropped exactly what it should, everything it sent was stored as valid geometry, and it stopped with a clear error on a wrong key, a rejected batch, and a misspelled field.

It deliberately does **not** retry automatically — see [section 9](#9-failures--retries).

---

## 13. curl example

```bash
curl -X POST "$LITTLELIFE_API_BASE/api/v1/internal/flood-predictions" \
  -H "X-Internal-Service-Key: $LITTLELIFE_INGEST_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model_version": "convlstm-unet-v3",
    "valid_from":  "2026-09-25T06:00:00Z",
    "valid_until": "2026-09-27T06:00:00Z",
    "tiles": [
      { "boundary": { "type": "Polygon", "coordinates": [[[67.50,24.50],[67.60,24.50],[67.60,24.60],[67.50,24.60],[67.50,24.50]]] },
        "confidence_score": 0.82 }
    ]
  }'
```
Expected: `HTTP 201` and `{"ingested":[{…"risk_level":"high"…}],"skipped":0}`.

---

## 14. For our ops team: removing a run

There's no API for it. Each ingested tile is a `flood_predictions` row plus a `hazard_zones` row pointing at it; a run is identified by its `model_version` and the time it was received (`generated_at`). Delete the zones first (they reference the predictions), in one transaction:

```sql
BEGIN;
DELETE FROM hazard_zones
 WHERE flood_prediction_id IN (
   SELECT id FROM flood_predictions
    WHERE model_version = '<model_version>'
      AND generated_at BETWEEN '<run start>' AND '<run end>');
DELETE FROM flood_predictions
 WHERE model_version = '<model_version>'
   AND generated_at BETWEEN '<run start>' AND '<run end>';
COMMIT;
```
Check the row counts in a `BEGIN … ROLLBACK` first. Zones can also be retired individually (without deleting) by an admin with `PATCH /api/v1/admin/hazard-zones/{id}/resolve`.
