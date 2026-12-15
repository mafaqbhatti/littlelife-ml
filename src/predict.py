"""
predict.py — Inference matching 05a_test_w23_recent.ipynb
=========================================================
Loads data/processed/inference_data.npz, runs FloodForecastModel patch-by-patch,
applies the 0.5 threshold, then:
  1. Saves raw binary masks -> data/processed/predictions_masks.npz (for evaluation)
  2. Polygonizes contiguous binary flood extents -> data/processed/predictions.json (for backend API)

Each contiguous flood polygon receives its own per-polygon mean pixel probability
(instead of fragmenting every float pixel into separate polygons or sharing one
patch-wide confidence score).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import rasterio.features
import rasterio.transform
import torch
from shapely import force_2d, make_valid, set_precision
from shapely.geometry import mapping, shape

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from config import (  # noqa: E402
    CONFIDENCE_FLOOR,
    DATA_PROCESSED_DIR,
    INFERENCE_THRESHOLD,
    MODEL_PATH as CFG_MODEL,
)
from model import FloodForecastModel  # noqa: E402


def polygons_of(geom):
    """Yield clean, valid, 2-D Polygons inside valid WGS84 lon/lat bounds."""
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


def main() -> None:
    threshold = INFERENCE_THRESHOLD
    confidence_floor = CONFIDENCE_FLOOR
    batch_size = int(os.environ.get("LITTLELIFE_INFERENCE_BATCH_SIZE", "8"))

    model_path = Path(os.environ.get("MODEL_PATH", str(CFG_MODEL)))
    out_dir = Path(os.environ.get("OUT_DIR", str(DATA_PROCESSED_DIR)))
    out_dir.mkdir(parents=True, exist_ok=True)

    data_path = Path(os.environ.get("DATA_PATH", str(out_dir / "inference_data.npz")))
    if not data_path.exists() and Path("temp_processed/inference_data.npz").exists():
        data_path = Path("temp_processed/inference_data.npz")

    print(f"Loading inference data from {data_path} ...")
    with np.load(data_path, allow_pickle=True) as d:
        bboxes = d["bboxes"]      # (N, 4) float32
        features = d["features"]  # (N, 4, 6, 128, 128)
    n_patches = len(features)
    print(f"Loaded {n_patches} patches.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"Loading model from {model_path} ...")
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    model_config = ckpt["model_config"]
    print(f"Model config: {model_config}")
    model = FloodForecastModel(**model_config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_polygons = []
    all_masks = []

    print(f"Running inference on {n_patches} patches (batch={batch_size}, threshold={threshold}) ...")
    with torch.no_grad():
        for start in range(0, n_patches, batch_size):
            end = min(start + batch_size, n_patches)
            feat = torch.tensor(features[start:end], dtype=torch.float32).to(device)
            logits = model(feat)                                 # (B, 1, 128, 128)
            probs = torch.sigmoid(logits).cpu().numpy()[:, 0]    # (B, 128, 128)
            preds = (probs >= threshold).astype(np.uint8)

            for i in range(end - start):
                idx = start + i
                prob_map = probs[i]
                pred_mask = preds[i]
                all_masks.append(pred_mask)

                if pred_mask.sum() == 0:
                    continue

                # Polygonize contiguous binary flood regions (NOT per-pixel float fragments)
                min_lon, min_lat = float(bboxes[idx][0]), float(bboxes[idx][1])
                max_lon, max_lat = float(bboxes[idx][2]), float(bboxes[idx][3])
                tfm = rasterio.transform.from_bounds(min_lon, min_lat, max_lon, max_lat, 128, 128)

                patch_fallback_conf = float(prob_map[pred_mask == 1].mean())
                shapes_iter = rasterio.features.shapes(
                    pred_mask, mask=pred_mask, transform=tfm, connectivity=4
                )
                for geom_dict, _ in shapes_iter:
                    # Compute true mean probability across the pixels inside this polygon
                    poly_mask = (
                        rasterio.features.geometry_mask(
                            [geom_dict],
                            out_shape=prob_map.shape,
                            transform=tfm,
                            invert=True,
                        )
                        & (pred_mask == 1)
                    )
                    conf = float(prob_map[poly_mask].mean()) if poly_mask.any() else patch_fallback_conf
                    if conf < confidence_floor:
                        continue

                    raw_geom = shape(geom_dict)
                    for poly in polygons_of(raw_geom):
                        all_polygons.append(
                            {
                                "boundary": mapping(poly),
                                "confidence_score": round(conf, 6),
                            }
                        )

    masks_arr = np.stack(all_masks, axis=0)  # (N, 128, 128) uint8
    masks_path = out_dir / "predictions_masks.npz"
    np.savez_compressed(masks_path, masks=masks_arr)
    print(f"Saved raw masks: {masks_arr.shape} -> {masks_path}")

    json_path = out_dir / "predictions.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_polygons, f)
    print(f"Saved {len(all_polygons):,} contiguous flood polygons -> {json_path}")


if __name__ == "__main__":
    main()
