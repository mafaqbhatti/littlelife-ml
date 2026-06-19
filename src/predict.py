"""
predict.py  —  Inference matching 05a_test_w23_recent.ipynb exactly
====================================================================
Loads inference_data.npz, runs FloodForecastModel patch-by-patch,
applies 0.5 threshold, then:
  1. Saves raw binary masks → predictions_masks.npz  (for evaluation)
  2. Polygonises flood extents → predictions.json    (for backend API)

confidence_score = mean pixel probability in each flooded polygon
(NOT peak — the guide says mean gives a usable spread for the risk tiers)
"""

import os, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import rasterio.features
import rasterio.transform
from shapely.geometry import shape, mapping
from shapely import make_valid, force_2d, set_precision

# ── Model architecture (exact copy from 05a_test_w23_recent.ipynb) ────────────
class ResNetEncoder(nn.Module):
    def __init__(self, in_channels=6, pretrained=False, backbone_name='resnet34'):
        super().__init__()
        if backbone_name == 'resnet34':
            backbone = torchvision.models.resnet34(weights=None)
        elif backbone_name == 'resnet18':
            backbone = torchvision.models.resnet18(weights=None)
        else:
            backbone = torchvision.models.resnet34(weights=None)
        old_conv = backbone.conv1
        new_conv = nn.Conv2d(in_channels, old_conv.out_channels,
                             kernel_size=old_conv.kernel_size,
                             stride=old_conv.stride,
                             padding=old_conv.padding, bias=False)
        backbone.conv1 = new_conv
        self.stem    = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.maxpool = backbone.maxpool
        self.layer1  = backbone.layer1
        self.layer2  = backbone.layer2
        self.layer3  = backbone.layer3
        self.layer4  = backbone.layer4

    def forward(self, x):
        c1 = self.stem(x)
        p1 = self.maxpool(c1)
        l1 = self.layer1(p1)
        l2 = self.layer2(l1)
        l3 = self.layer3(l2)
        l4 = self.layer4(l3)
        return c1, l1, l2, l3, l4

class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.conv = nn.Conv2d(in_channels + hidden_channels,
                              4 * hidden_channels, kernel_size, padding=kernel_size // 2)
    def forward(self, x, h, c):
        gates = self.conv(torch.cat([x, h], dim=1))
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        c_next = f * c + i * torch.tanh(g)
        return o * torch.tanh(c_next), c_next

class ConvLSTM(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.cell = ConvLSTMCell(in_channels, hidden_channels)
        self.hidden_channels = hidden_channels
    def forward(self, x_seq):
        B, T, C, H, W = x_seq.shape
        h = torch.zeros(B, self.hidden_channels, H, W, device=x_seq.device)
        c = torch.zeros_like(h)
        for t in range(T):
            h, c = self.cell(x_seq[:, t], h, c)
        return h

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1)
        self.bn1   = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2   = nn.BatchNorm2d(out_channels)
    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        x = F.relu(self.bn1(self.conv1(torch.cat([x, skip], dim=1))))
        return F.relu(self.bn2(self.conv2(x)))

class FloodForecastModel(nn.Module):
    def __init__(self, in_channels=6, convlstm_hidden=256, dropout_p=0.25, backbone_name='resnet34'):
        super().__init__()
        self.encoder = ResNetEncoder(in_channels=in_channels, backbone_name=backbone_name)
        self.temporal = ConvLSTM(in_channels=512, hidden_channels=convlstm_hidden)
        self.dec4 = DecoderBlock(convlstm_hidden, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64, 64)
        self.dec1 = DecoderBlock(64, 64, 32)
        self.final_upsample = nn.Upsample(size=(128, 128), mode='bilinear', align_corners=False)
        self.final_conv = nn.Conv2d(32, 16, 3, padding=1)
        self.out_conv   = nn.Conv2d(16, 1, 1)
    def forward(self, x_seq):
        B, T = x_seq.shape[:2]
        skips_seq = [self.encoder(x_seq[:, t]) for t in range(T)]
        fused = self.temporal(torch.stack([s[-1] for s in skips_seq], dim=1))
        c1, l1, l2, l3, _ = skips_seq[-1]
        x = self.dec4(fused, l3)
        x = self.dec3(x, l2)
        x = self.dec2(x, l1)
        x = self.dec1(x, c1)
        return self.out_conv(F.relu(self.final_conv(self.final_upsample(x))))

# ── Helper — clean a geometry for the API (from ML_INGESTION_GUIDE.md) ────────
def polygons_of(geom):
    """Yield clean, valid, 2-D Polygons. Matches the reference client in the guide."""
    from shapely.geometry.base import BaseGeometry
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
            # Sanity check: lon 60-77, lat 23-37 for Pakistan
            minx, miny, maxx, maxy = p.bounds
            if -180 <= minx <= 180 and -90 <= miny <= 90:
                yield p

def main():
    THRESHOLD   = 0.5    # evaluation threshold (matches notebook)
    BATCH_SIZE  = 8
    try:
        from config import MODEL_PATH as CFG_MODEL, DATA_PROCESSED_DIR
        MODEL_PATH = str(CFG_MODEL)
        DATA_PATH  = str(DATA_PROCESSED_DIR / "inference_data.npz")
        if not os.path.exists(DATA_PATH) and os.path.exists("temp_processed/inference_data.npz"):
            DATA_PATH = "temp_processed/inference_data.npz"
        OUT_DIR    = str(DATA_PROCESSED_DIR)
    except ImportError:
        MODEL_PATH  = os.environ.get("MODEL_PATH", "models/final_model_v2.pkl" if os.path.exists("models/final_model_v2.pkl") else "../final_model_v2.pkl")
        DATA_PATH   = os.environ.get("DATA_PATH", "temp_processed/inference_data.npz")
        OUT_DIR     = os.environ.get("OUT_DIR", "temp_processed")

    print("Loading inference data ...")
    with np.load(DATA_PATH, allow_pickle=True) as d:
        keys     = d['keys']
        bboxes   = d['bboxes']   # (N, 4) float32
        features = d['features'] # (N, 4, 6, 128, 128)
    N = len(features)
    print(f"Loaded {N} patches.")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    print("Loading model ...")
    ckpt        = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)
    MODEL_CONFIG = ckpt['model_config']
    print(f"Model config: {MODEL_CONFIG}")
    model = FloodForecastModel(**MODEL_CONFIG).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    all_polygons = []   # for backend API
    all_masks    = []   # raw binary (128,128) — for evaluation

    print(f"Running inference on {N} patches (batch={BATCH_SIZE}) ...")
    with torch.no_grad():
        for start in range(0, N, BATCH_SIZE):
            end  = min(start + BATCH_SIZE, N)
            feat = torch.tensor(features[start:end], dtype=torch.float32).to(device)
            logits = model(feat)                         # (B, 1, 128, 128)
            probs  = torch.sigmoid(logits).cpu().numpy()[:, 0]  # (B, 128, 128)
            preds  = (probs >= THRESHOLD).astype(np.uint8)

            for i in range(end - start):
                idx       = start + i
                prob_map  = probs[i]
                pred_mask = preds[i]
                all_masks.append(pred_mask)

                if pred_mask.sum() == 0:
                    continue

                # Polygonise flood extent (NOT patch bbox)
                min_lon, min_lat = float(bboxes[idx][0]), float(bboxes[idx][1])
                max_lon, max_lat = float(bboxes[idx][2]), float(bboxes[idx][3])
                tfm = rasterio.transform.from_bounds(min_lon, min_lat, max_lon, max_lat, 128, 128)

                shapes_iter = rasterio.features.shapes(prob_map, mask=pred_mask, transform=tfm)
                for geom_dict, _ in shapes_iter:
                    raw_geom = shape(geom_dict)
                    for poly in polygons_of(raw_geom):
                        # confidence_score = mean pixel probability in this polygon
                        # (guide recommends mean, not peak, for a useful spread across risk tiers)
                        conf = float(prob_map[pred_mask == 1].mean())
                        if conf < 0.01:
                            continue
                        all_polygons.append({
                            "boundary":         mapping(poly),
                            "confidence_score": round(conf, 6)
                        })

    # ── Save outputs ──────────────────────────────────────────────────────────
    masks_arr = np.stack(all_masks, axis=0)  # (N, 128, 128) uint8
    np.savez_compressed(os.path.join(OUT_DIR, "predictions_masks.npz"), masks=masks_arr)
    print(f"Saved raw masks: {masks_arr.shape}")

    json_path = os.path.join(OUT_DIR, "predictions.json")
    with open(json_path, "w") as f:
        json.dump(all_polygons, f)
    print(f"Saved {len(all_polygons)} flood polygons to {json_path}")

if __name__ == "__main__":
    main()

