"""
gee_auth.py — Cloud-ready Google Earth Engine initialization & tiled GeoTIFF download
=====================================================================================
Supports headless cloud deployment AND local developer setups:
  1. GEE_SERVICE_ACCOUNT_JSON      — raw JSON or base64-encoded GCP service account key
  2. GEE_SERVICE_ACCOUNT_KEY_FILE  — path to service account JSON key file
     (also checks GOOGLE_APPLICATION_CREDENTIALS if it contains a service_account key)
  3. GEE_CREDENTIALS_JSON          — raw JSON or base64-encoded user OAuth credentials
     (contents of ~/.config/earthengine/credentials)
  4. Local fallback                — existing ~/.config/earthengine/credentials or ADC

Also provides `download_ee_image_tiled()`, which downloads an ee.Image directly via
`ee.data.computePixels()` into a compressed GeoTIFF on the exact WGS84 500 m grid —
eliminating heavy notebook dependencies (`geemap`, `geedim`, `python-box`, Jupyter).
"""

from __future__ import annotations

import base64
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Sequence

import ee
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import Affine
from rasterio.windows import Window

try:
    from config import GEE_PROJECT as DEFAULT_GEE_PROJECT
except ImportError:
    DEFAULT_GEE_PROJECT = os.environ.get("GEE_PROJECT", "fyp-flood-model")

# Exact WGS84 equatorial arc length in meters per degree (matches GEE / geedim)
_METERS_PER_DEGREE = 6378137.0 * math.pi / 180.0


def _decode_json_env(raw: str) -> str:
    """Accept either plain JSON text or base64-encoded JSON text."""
    text = raw.strip()
    if text.startswith("{"):
        return text
    decoded = base64.b64decode(text).decode("utf-8").strip()
    if not decoded.startswith("{"):
        raise ValueError("Decoded credential environment variable is not valid JSON.")
    return decoded


def init_ee(project: str | None = None) -> None:
    """Initialize Google Earth Engine using cloud credentials or local OAuth."""
    ee_project = (project or os.environ.get("GEE_PROJECT") or DEFAULT_GEE_PROJECT).strip()

    # 1. Service account JSON directly in environment variable (best for cloud)
    sa_json_env = os.environ.get("GEE_SERVICE_ACCOUNT_JSON", "").strip()
    if sa_json_env:
        key_data = _decode_json_env(sa_json_env)
        info = json.loads(key_data)
        email = os.environ.get("GEE_SERVICE_ACCOUNT_EMAIL", "").strip() or info.get("client_email")
        if not email:
            raise ValueError("GEE_SERVICE_ACCOUNT_JSON is missing 'client_email'.")
        credentials = ee.ServiceAccountCredentials(email, key_data=key_data)
        ee.Initialize(credentials=credentials, project=ee_project)
        print(f"Earth Engine initialized via GEE_SERVICE_ACCOUNT_JSON (project={ee_project}).")
        return

    # 2. Service account key file path
    key_file = (
        os.environ.get("GEE_SERVICE_ACCOUNT_KEY_FILE", "").strip()
        or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    )
    if key_file and os.path.exists(key_file):
        with open(key_file, "r", encoding="utf-8") as f:
            info = json.load(f)
        if info.get("type") == "service_account":
            email = os.environ.get("GEE_SERVICE_ACCOUNT_EMAIL", "").strip() or info.get("client_email")
            if not email:
                raise ValueError(f"Service account key file {key_file} is missing 'client_email'.")
            credentials = ee.ServiceAccountCredentials(email, key_file=key_file)
            ee.Initialize(credentials=credentials, project=ee_project)
            print(f"Earth Engine initialized via service account key file (project={ee_project}).")
            return

    # 3. Exported OAuth credentials JSON in env var (writes ~/.config/earthengine/credentials)
    oauth_json_env = os.environ.get("GEE_CREDENTIALS_JSON", "").strip()
    if oauth_json_env:
        cred_text = _decode_json_env(oauth_json_env)
        # Validate JSON before writing
        json.loads(cred_text)
        cred_path = Path.home() / ".config" / "earthengine" / "credentials"
        cred_path.parent.mkdir(parents=True, exist_ok=True)
        cred_path.write_text(cred_text, encoding="utf-8")
        try:
            os.chmod(cred_path, 0o600)
        except OSError:
            pass
        ee.Initialize(project=ee_project)
        print(f"Earth Engine initialized via GEE_CREDENTIALS_JSON (project={ee_project}).")
        return

    # 4. Default local ~/.config/earthengine/credentials or GCP ADC
    ee.Initialize(project=ee_project)
    print(f"Earth Engine initialized via default credentials (project={ee_project}).")


def _fetch_tile(
    image: ee.Image,
    col0: int,
    row0: int,
    tile_w: int,
    tile_h: int,
    origin_x: float,
    origin_y: float,
    scale_deg: float,
    crs: str,
    max_retries: int = 4,
) -> tuple[int, int, int, int, bytes]:
    """Download one GeoTIFF tile from GEE computePixels with exponential backoff."""
    params = {
        "expression": image,
        "fileFormat": "GEO_TIFF",
        "grid": {
            "dimensions": {"width": tile_w, "height": tile_h},
            "affineTransform": {
                "scaleX": scale_deg,
                "shearX": 0.0,
                "translateX": origin_x + col0 * scale_deg,
                "shearY": 0.0,
                "scaleY": -scale_deg,
                "translateY": origin_y - row0 * scale_deg,
            },
            "crsCode": crs,
        },
    }

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            tile_bytes = ee.data.computePixels(params)
            if not tile_bytes:
                raise RuntimeError("Empty response from ee.data.computePixels")
            return col0, row0, tile_w, tile_h, tile_bytes
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                sleep_sec = min(2.0 ** attempt, 15.0)
                print(
                    f"    [retry {attempt}/{max_retries - 1}] tile ({row0},{col0}) failed: {exc} "
                    f"— retrying in {sleep_sec:.0f}s ..."
                )
                time.sleep(sleep_sec)
    raise RuntimeError(f"Failed to download GEE tile ({row0},{col0}) after {max_retries} attempts: {last_err}")


def download_ee_image_tiled(
    image: ee.Image,
    region_geom: ee.Geometry,
    out_path: str | Path,
    scale: float = 500.0,
    crs: str = "EPSG:4326",
    band_names: Sequence[str] | None = None,
    dtype: str = "float32",
    tile_size: int = 512,
    max_workers: int = 4,
) -> Path:
    """
    Download an ee.Image over `region_geom` as a compressed GeoTIFF by tiling
    requests through `ee.data.computePixels()` (stays well under GEE's 48 MB/request cap).

    The output pixel grid snaps to integer multiples of `scale` in degrees
    (exact match to GEE/geedim 500 m EPSG:4326 exports).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.tif")

    coords = region_geom.bounds().coordinates().getInfo()[0]
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)

    scale_deg = float(scale) / _METERS_PER_DEGREE
    col_min = math.floor(minx / scale_deg)
    col_max = math.ceil(maxx / scale_deg)
    row_min = math.floor(miny / scale_deg)
    row_max = math.ceil(maxy / scale_deg)

    width = col_max - col_min
    height = row_max - row_min
    origin_x = col_min * scale_deg
    origin_y = row_max * scale_deg
    transform = Affine(scale_deg, 0.0, origin_x, 0.0, -scale_deg, origin_y)

    # Build tile grid
    tiles: list[tuple[int, int, int, int]] = []
    for row0 in range(0, height, tile_size):
        tile_h = min(tile_size, height - row0)
        for col0 in range(0, width, tile_size):
            tile_w = min(tile_size, width - col0)
            tiles.append((col0, row0, tile_w, tile_h))

    total_tiles = len(tiles)
    print(f"    Grid: {height}x{width} px ({crs}, scale={scale}m), {total_tiles} tiles (tile_size={tile_size})")

    t0 = time.monotonic()
    completed = 0
    dst = None

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(
                    _fetch_tile,
                    image,
                    col0,
                    row0,
                    tile_w,
                    tile_h,
                    origin_x,
                    origin_y,
                    scale_deg,
                    crs,
                ): (col0, row0, tile_w, tile_h)
                for (col0, row0, tile_w, tile_h) in tiles
            }

            for fut in as_completed(futures):
                col0, row0, tile_w, tile_h, tile_bytes = fut.result()
                with MemoryFile(tile_bytes) as memfile:
                    with memfile.open() as src:
                        tile_arr = src.read()
                        band_count = src.count
                        tile_dtype = src.dtypes[0] if dtype is None else dtype

                if dst is None:
                    profile = {
                        "driver": "GTiff",
                        "height": height,
                        "width": width,
                        "count": band_count,
                        "dtype": tile_dtype,
                        "crs": crs,
                        "transform": transform,
                        "compress": "deflate",
                        "tiled": True,
                        "blockxsize": 256,
                        "blockysize": 256,
                    }
                    dst = rasterio.open(tmp_path, "w", **profile)
                    if band_names and len(band_names) == band_count:
                        for b_idx, name in enumerate(band_names, start=1):
                            dst.set_band_description(b_idx, name)

                dst.write(tile_arr.astype(dst.dtypes[0], copy=False), window=Window(col0, row0, tile_w, tile_h))
                completed += 1
                if completed % 10 == 0 or completed == total_tiles:
                    elapsed = time.monotonic() - t0
                    print(f"    Progress: {completed}/{total_tiles} tiles ({elapsed:.1f}s)")
    except Exception:
        if dst is not None:
            dst.close()
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    else:
        if dst is not None:
            dst.close()

    os.replace(tmp_path, out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"    Saved {out_path.name} ({size_mb:.1f} MB) in {time.monotonic() - t0:.1f}s")
    return out_path
