import os
import pptx
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# ------------------------------------------------------------------------------
# PRESENTATION INITIALIZATION (Widescreen 16:9)
# ------------------------------------------------------------------------------
prs = pptx.Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank_layout = prs.slide_layouts[6]

# ------------------------------------------------------------------------------
# COLOR PALETTE (Modern Executive Slate & Tech Blue)
# ------------------------------------------------------------------------------
COLOR_BG        = RGBColor(0xF8, 0xFA, 0xFC)  # Slate 50
COLOR_HEADER_BG = RGBColor(0x1E, 0x29, 0x3B)  # Slate 800
COLOR_CARD_BG   = RGBColor(0xFF, 0xFF, 0xFF)  # White
COLOR_CARD_LINE = RGBColor(0xE2, 0xE8, 0xF0)  # Slate 200
COLOR_TEXT_MAIN = RGBColor(0x0F, 0x17, 0x2A)  # Slate 900
COLOR_TEXT_MUT  = RGBColor(0x47, 0x55, 0x69)  # Slate 600
COLOR_TEXT_WHITE= RGBColor(0xFF, 0xFF, 0xFF)  # White

COLOR_BLUE_HDR  = RGBColor(0x1E, 0x40, 0xAF)  # Blue 800
COLOR_TEAL_HDR  = RGBColor(0x0D, 0x94, 0x88)  # Teal 600
COLOR_INDIGO_HDR= RGBColor(0x43, 0x38, 0xCA)  # Indigo 700
COLOR_EMERALD_H = RGBColor(0x05, 0x96, 0x69)  # Emerald 600
COLOR_AMBER_HDR = RGBColor(0xD9, 0x77, 0x06)  # Amber 600
COLOR_RED_ACC   = RGBColor(0xDC, 0x26, 0x26)  # Red 600

FONT_NAME = "Calibri"

def add_header(slide, title_text, subtitle_text):
    # Slide Background
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = COLOR_BG
    bg.line.color.rgb = COLOR_BG

    # Header Banner
    header = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(0.35), Inches(11.733), Inches(0.95))
    header.fill.solid()
    header.fill.fore_color.rgb = COLOR_HEADER_BG
    header.line.color.rgb = COLOR_HEADER_BG

    tf = header.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.25)
    tf.margin_top = Inches(0.12)
    tf.margin_right = Inches(0.25)
    tf.margin_bottom = Inches(0.08)

    p1 = tf.paragraphs[0]
    p1.text = title_text
    p1.font.name = FONT_NAME
    p1.font.size = Pt(20)
    p1.font.bold = True
    p1.font.color.rgb = COLOR_TEXT_WHITE

    p2 = tf.add_paragraph()
    p2.text = subtitle_text
    p2.font.name = FONT_NAME
    p2.font.size = Pt(11)
    p2.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8) # Slate 400

def create_card(slide, left, top, width, height, header_color, header_text, body_paragraphs):
    # Card Container
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = COLOR_CARD_BG
    card.line.color.rgb = COLOR_CARD_LINE
    card.line.width = Pt(1)

    # Card Header
    hdr_h = Inches(0.40)
    hdr = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, hdr_h)
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = header_color
    hdr.line.color.rgb = header_color
    
    htf = hdr.text_frame
    htf.margin_left = Inches(0.15)
    htf.margin_top = Inches(0.06)
    p = htf.paragraphs[0]
    p.text = header_text
    p.font.name = FONT_NAME
    p.font.size = Pt(11.5)
    p.font.bold = True
    p.font.color.rgb = COLOR_TEXT_WHITE

    # Card Body
    tb = slide.shapes.add_textbox(left + Inches(0.12), top + hdr_h + Inches(0.08), width - Inches(0.24), height - hdr_h - Inches(0.12))
    btf = tb.text_frame
    btf.word_wrap = True
    btf.margin_left = 0
    btf.margin_top = 0
    btf.margin_right = 0
    btf.margin_bottom = 0

    for i, bp in enumerate(body_paragraphs):
        p = btf.paragraphs[0] if i == 0 else btf.add_paragraph()
        p.space_after = Pt(4)
        if isinstance(bp, tuple):
            title, desc = bp
            r1 = p.add_run()
            r1.text = "• " + title + ": "
            r1.font.name = FONT_NAME
            r1.font.size = Pt(9.5)
            r1.font.bold = True
            r1.font.color.rgb = COLOR_TEXT_MAIN

            r2 = p.add_run()
            r2.text = desc
            r2.font.name = FONT_NAME
            r2.font.size = Pt(9)
            r2.font.color.rgb = COLOR_TEXT_MUT
        else:
            r = p.add_run()
            r.text = "• " + bp
            r.font.name = FONT_NAME
            r.font.size = Pt(9)
            r.font.color.rgb = COLOR_TEXT_MAIN

def create_image_card(slide, left, top, width, height, header_color, header_text, img_path, bullets):
    # Card Container
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = COLOR_CARD_BG
    card.line.color.rgb = COLOR_CARD_LINE
    card.line.width = Pt(1)

    # Card Header
    hdr_h = Inches(0.38)
    hdr = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, hdr_h)
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = header_color
    hdr.line.color.rgb = header_color
    
    htf = hdr.text_frame
    htf.margin_left = Inches(0.12)
    htf.margin_top = Inches(0.06)
    p = htf.paragraphs[0]
    p.text = header_text
    p.font.name = FONT_NAME
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = COLOR_TEXT_WHITE

    # Add Image
    img_h = Inches(2.55)
    img_w = width - Inches(0.24)
    if os.path.exists(img_path):
        slide.shapes.add_picture(img_path, left + Inches(0.12), top + hdr_h + Inches(0.08), width=img_w, height=img_h)

    # Bullets below image
    bullet_top = top + hdr_h + img_h + Inches(0.12)
    bullet_h = height - (hdr_h + img_h + Inches(0.16))
    tb = slide.shapes.add_textbox(left + Inches(0.12), bullet_top, width - Inches(0.24), bullet_h)
    btf = tb.text_frame
    btf.word_wrap = True
    btf.margin_left = 0
    btf.margin_top = 0
    btf.margin_right = 0
    btf.margin_bottom = 0

    for i, bp in enumerate(bullets):
        p = btf.paragraphs[0] if i == 0 else btf.add_paragraph()
        p.space_after = Pt(2)
        if isinstance(bp, tuple):
            title, desc = bp
            r1 = p.add_run()
            r1.text = "• " + title + ": "
            r1.font.name = FONT_NAME
            r1.font.size = Pt(8.5)
            r1.font.bold = True
            r1.font.color.rgb = COLOR_TEXT_MAIN

            r2 = p.add_run()
            r2.text = desc
            r2.font.name = FONT_NAME
            r2.font.size = Pt(8)
            r2.font.color.rgb = COLOR_TEXT_MUT
        else:
            r = p.add_run()
            r.text = "• " + bp
            r.font.name = FONT_NAME
            r.font.size = Pt(8)
            r.font.color.rgb = COLOR_TEXT_MAIN

# ==============================================================================
# SLIDE 1: Problem Formulation & Remote Sensing Physics (UNCHANGED)
# ==============================================================================
slide1 = prs.slides.add_slide(blank_layout)
add_header(slide1, 
           "The ML Problem Formulation & Remote Sensing Physics",
           "Predicting 1-Week-Ahead Flood Inundation (T=4 → T+1) at 500m Scale Across Pakistan (Modules M2–M4)")

create_card(slide1, Inches(0.8), Inches(1.45), Inches(3.7), Inches(4.3), COLOR_BLUE_HDR,
            "1. Disaster Impact & Early Warning",
            [
                ("7-Day Early Warning", "Predicts inundation extent 1 week ahead (T+1) to grant NDMA/PDMA actionable lead time for evacuations and levee reinforcement."),
                ("Pakistan Vulnerability", "2022 Mega-Flood submerged 1/3 of the country, affecting 33M people and causing $30B+ in damage. Timely alerting is life-critical."),
                ("Spatiotemporal Input", "Rather than static single frames, model ingests 4 consecutive weeks of history [t-3, t-2, t-1, t] as a 5D tensor: (B=16, T=4, C=6, 128, 128)."),
                ("Hydrological Memory", "Floods are dynamic accumulation processes; multi-week memory captures upstream rainfall runoff and progressive soil saturation.")
            ])

create_card(slide1, Inches(4.8), Inches(1.45), Inches(3.7), Inches(4.3), COLOR_TEAL_HDR,
            "2. Optical Failure vs. SAR Solution",
            [
                ("Optical Satellites Fail", "Monsoons bring 100% thick storm clouds, heavy rainfall, and haze. Optical satellites (Sentinel-2, Landsat) are completely blinded during floods."),
                ("The SAR Radar Solution", "Sentinel-1 C-band Synthetic Aperture Radar (~5.4 GHz) emits microwave pulses that penetrate clouds, rain, and darkness (24/7 all-weather)."),
                ("Specular Reflection", "Smooth standing floodwater acts like a mirror, deflecting radar pulses away. Water appears pitch black in radar imagery (<-16 dB)."),
                ("Dual Polarization (VV/VH)", "VV co-polarization detects open water; VH cross-polarization detects water mixed with submerged vegetation and crops.")
            ])

create_card(slide1, Inches(8.8), Inches(1.45), Inches(3.733), Inches(4.3), COLOR_INDIGO_HDR,
            "3. Extreme Imbalance & Quality Guards",
            [
                ("Severe Class Imbalance", "Flooded pixels represent only ~3-5% of landmass even during mega-floods. Naive models predict 100% dry land (95% false accuracy)."),
                ("Permanent Water Masking", "JRC Surface Water (≥80% recurrence) excludes the permanent Indus River, Lake Manchar, and Tarbela Dam from false flood alerts."),
                ("Topographic Slope Filter", "Filters out steep terrain (Slope ≥ 15°) to eliminate dark mountain radar shadows that mimic standing water backscatter."),
                ("Territorial Polygon Guard", "Extracts official Pakistan polygon (USDOS/LSIB) with ≥90% coverage threshold, eliminating foreign border noise.")
            ])

# Bottom Callout Banner
callout1 = slide1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(5.9), Inches(11.733), Inches(1.15))
callout1.fill.solid()
callout1.fill.fore_color.rgb = RGBColor(0xEE, 0xF2, 0xFF) # Indigo 50
callout1.line.color.rgb = RGBColor(0xC7, 0xD2, 0xFE)
ctf1 = callout1.text_frame
ctf1.word_wrap = True
ctf1.margin_left = Inches(0.2)
ctf1.margin_top = Inches(0.1)
cp1 = ctf1.paragraphs[0]
cp1.text = "Ground Truth Formulation (FloodLabel_1w): Evaluates anomalous water at week t+1 (SAR VV < -16 dB ∪ JRC Monthly History) with morphological opening (radius 1px) to erase sensor noise, coupled with permanent water masking and 90% boundary verification."
cp1.font.name = FONT_NAME
cp1.font.size = Pt(10)
cp1.font.bold = True
cp1.font.color.rgb = COLOR_BLUE_HDR

# ==============================================================================
# SLIDE 2: M2 Data Gathering: Part 1 — AOI, LandCover, Radar VV & VH
# ==============================================================================
slide2 = prs.slides.add_slide(blank_layout)
add_header(slide2, 
           "M2: Planetary Data Gathering (Sample: All-Pakistan August 2022 — Part 1)",
           "Google Earth Engine Ingestion: Sovereign Territory, Surface Permeability & Microwave Radar Physics")

gee_dir = "littlelife-ml/GEE Screenshots"
col_w = Inches(2.78)
card_h = Inches(5.6)
top_y = Inches(1.45)

s2_cards = [
    ("Area of Interest (AOI)", COLOR_BLUE_HDR, os.path.join(gee_dir, "Region of interest.png"), [
        ("Pakistan Boundary", "Official polygon (USDOS/LSIB_SIMPLE/2017)."),
        ("Strict Clipping", "Eliminates foreign marine/land border distortion."),
        ("Scale", "500m ground sampling resolution across all provinces.")
    ]),
    ("Land Classification", COLOR_TEAL_HDR, os.path.join(gee_dir, "LandCover.png"), [
        ("ESA WorldCover 10m", "Captures global land use & permeability."),
        ("Urban Asphalt", "Impervious concrete creates immediate flash flooding."),
        ("Absorption Factor", "Croplands and natural vegetation absorb runoff.")
    ]),
    ("Sentinel-1 VV Radar", COLOR_INDIGO_HDR, os.path.join(gee_dir, "VV.png"), [
        ("C-Band Radar", "Active microwave pulse penetrates all clouds & rain."),
        ("Specular Reflection", "Smooth floodwater deflects beam away from sensor."),
        ("Dark Signature", "Standing water appears pitch black (<-16 dB).")
    ]),
    ("Sentinel-1 VH Radar", COLOR_HEADER_BG, os.path.join(gee_dir, "VH.png"), [
        ("Cross-Polarization", "Transmits vertical, receives horizontal waves."),
        ("Volume Scattering", "Submerged standing crops & turbulent water rotate wave."),
        ("Resolves Noise", "Detects flooded agriculture where VV alone is noisy.")
    ])
]

for idx, (title, color, img_path, bullets) in enumerate(s2_cards):
    left = Inches(0.8) + idx * Inches(2.98)
    create_image_card(slide2, left, top_y, col_w, card_h, color, title, img_path, bullets)

# ==============================================================================
# SLIDE 3: M2 Data Gathering: Part 2 — Rainfall, Elevation, Slope & Ground Truth
# ==============================================================================
slide3 = prs.slides.add_slide(blank_layout)
add_header(slide3, 
           "M2: Planetary Data Gathering (Sample: All-Pakistan August 2022 — Part 2)",
           "Google Earth Engine Ingestion: Precipitation Drivers, Topographic Gravitational Sinks & Target Label")

s3_cards = [
    ("CHIRPS Precipitation", COLOR_BLUE_HDR, os.path.join(gee_dir, "CHIRPS Rainfall.png"), [
        ("Precipitation Driver", "UCSB-CHG infrared daily precipitation (~5.5km)."),
        ("Upgraded from GPM", "Replaced coarse ~10km GPM IMERG with 5.5km CHIRPS."),
        ("200mm Outlier Cap", "Clips extreme monsoon cloudbursts to stabilize gradients.")
    ]),
    ("NASA SRTM Elevation", COLOR_EMERALD_H, os.path.join(gee_dir, "SRTM Elevation.png"), [
        ("Gravitational Physics", "Digital Elevation Model (DEM) at 30m resolution."),
        ("Normalized by K2", "Divided by 8,611m to scale physical heights [0, 1]."),
        ("Catchment Basins", "Water naturally flows from northern peaks into Indus plains.")
    ]),
    ("Topographic Slope", COLOR_AMBER_HDR, os.path.join(gee_dir, "Topographic Slope.png"), [
        ("Terrain Slope (°)", "Computed from SRTM elevation, normalized by 60°."),
        ("Stagnant Plains", "Flat terrain (<5°) indicates prolonged flood inundation."),
        ("Mountain Runoff", "Steep slopes promote immediate overland storm runoff.")
    ]),
    ("Target: Ground Truth", COLOR_RED_ACC, os.path.join(gee_dir, "Ground Truth.png"), [
        ("FloodLabel_1w Target", "Evaluates anomalous water 1 week in the future (T+1)."),
        ("Permanent Water Mask", "JRC ≥80% removes Tarbela, Mangla, and Indus River."),
        ("Noise Filtered", "Morphological opening erases 1-pixel sensor artifacts.")
    ])
]

for idx, (title, color, img_path, bullets) in enumerate(s3_cards):
    left = Inches(0.8) + idx * Inches(2.98)
    create_image_card(slide3, left, top_y, col_w, card_h, color, title, img_path, bullets)

# ==============================================================================
# SLIDE 4: Preprocessing Engineering & Value Distributions
# ==============================================================================
slide4 = prs.slides.add_slide(blank_layout)
add_header(slide4, 
           "M3: Data Pre-Processing & Value Distribution Normalization",
           "Two-Pass Streaming Normalization, Sharded NPZ Generation & Zero Data Leakage")

create_card(slide4, Inches(0.8), Inches(1.45), Inches(5.2), Inches(4.3), COLOR_TEAL_HDR,
            "Two-Pass Streaming Pipeline (Zero Leakage)",
            [
                ("Spatial Patch Extraction", "Slices national GeoTIFFs into uniform 128x128 pixel patches (64km x 64km), capturing regional river basins and drainage channels."),
                ("Pass 1: Streaming Normalization", "Streams exclusively across 8 training years (2016-2021, 2024-2025) to compute running mean and std. ZERO data leakage from test year (2022)."),
                ("Border Neutralization", "Any pixel falling outside Pakistan polygon is set to exactly 0.0 (mathematical mean) to prevent border false gradients."),
                ("Pass 2: 4-Week Sliding Sequences", "Assembles 4 consecutive timesteps [t-3, t-2, t-1, t] → Target Label at t+1. Saved as 5D tensors: (B=16, T=4, C=6, 128, 128)."),
                ("Compressed NPZ Sharding", "Packaged into 250 sequences per shard. Allows multi-threaded PyTorch DataLoader workers to stream from disk without RAM bottlenecks.")
            ])

# Embed Band Distributions Graph on Right
dist_img_path = "littlelife-ml/report_graphs/band_value_distributions.png"
if os.path.exists(dist_img_path):
    slide4.shapes.add_picture(dist_img_path, Inches(6.2), Inches(1.45), width=Inches(6.333), height=Inches(4.3))

# Bottom Callout Banner
callout4 = slide4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(5.9), Inches(11.733), Inches(1.15))
callout4.fill.solid()
callout4.fill.fore_color.rgb = RGBColor(0xFE, 0xF3, 0xC7) # Amber 50
callout4.line.color.rgb = RGBColor(0xFD, 0xE6, 0x8A)
ctf4 = callout4.text_frame
ctf4.word_wrap = True
ctf4.margin_left = Inches(0.2)
ctf4.margin_top = Inches(0.1)
cp4 = ctf4.paragraphs[0]
cp4.text = "Strategic Temporal Holdout Split: 8 Training Years (2016-2021, 2024-2025) capturing varied hydrological cycles; 1 Validation Year (2023) for learning rate scheduling; and the catastrophic 2022 Pakistan Mega-Flood as an untouched, completely blind holdout test set."
cp4.font.name = FONT_NAME
cp4.font.size = Pt(10)
cp4.font.bold = True
cp4.font.color.rgb = COLOR_AMBER_HDR

# ==============================================================================
# SLIDE 5: Deep Learning Spatiotemporal Architecture
# ==============================================================================
slide5 = prs.slides.add_slide(blank_layout)
add_header(slide5, 
           "M4: Deep Learning Spatiotemporal Architecture (ResNet-34 + ConvLSTM)",
           "Dual Spatial Feature Extraction + Temporal Recurrent Memory + Symmetric U-Net Decoder")

create_card(slide5, Inches(0.8), Inches(1.45), Inches(3.7), Inches(4.3), COLOR_INDIGO_HDR,
            "1. Spatial Encoder (ResNet-34)",
            [
                ("Custom 6-Channel Stem", "Replaces standard 3-channel RGB stem with 6-channel Conv7x7 (stride 2) accepting multi-modal radar, rain, DEM, and land cover."),
                ("Doubled Residual Depth", "16 residual blocks [3, 4, 6, 3] across 4 stages totaling 21.8M parameters (2x depth of ResNet-18 baseline)."),
                ("Hierarchical Representation", "Early layers resolve local river levee contours; deeper layers map macro-topography and regional drainage catchments."),
                ("Time-Distributed Weights", "Spatial encoder is applied across all 4 timesteps (t=1..4), sharing convolutional weights to extract consistent spatial features.")
            ])

create_card(slide5, Inches(4.8), Inches(1.45), Inches(3.7), Inches(4.3), COLOR_TEAL_HDR,
            "2. Temporal Bottleneck (ConvLSTM)",
            [
                ("Feature Map Dimension", "Operates directly on deepest bottleneck features at Layer 4 (B, T=4, C=512, H=8, W=8)."),
                ("Doubled Hidden Capacity", "256 hidden channels (upgraded from 128 in ResNet-18), storing complex multi-week hydrological dynamics."),
                ("2D Convolutional Gates", "Replaces standard LSTM matrix multiplications with 3x3 convolutions to preserve 2D spatial arrangement."),
                ("Dynamic Accumulation", "Learns how rain from 3 weeks ago saturates soil, enabling the model to predict how moderate rain in week 4 triggers overflow.")
            ])

create_card(slide5, Inches(8.8), Inches(1.45), Inches(3.733), Inches(4.3), COLOR_BLUE_HDR,
            "3. Symmetric U-Net Decoder",
            [
                ("4-Stage Upsampling", "Progressively restores feature resolution from 8x8 back to the original 128x128 ground resolution."),
                ("High-Resolution Skips", "Concatenates fine-grained spatial feature maps from encoder's latest timestep (Wt) to restore crisp levee and river boundaries."),
                ("Spatial Dropout2D (p=0.25)", "Randomly drops feature channels during training, preventing over-reliance on any single radar band."),
                ("Calibrated Probability Output", "Final 1x1 Conv + Sigmoid activation outputs calibrated 1-week-ahead flood inundation probability map.")
            ])

# Bottom Callout Banner
callout5 = slide5.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(5.9), Inches(11.733), Inches(1.15))
callout5.fill.solid()
callout5.fill.fore_color.rgb = RGBColor(0xF1, 0xF5, 0xF9) # Slate 100
callout5.line.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
ctf5 = callout5.text_frame
ctf5.word_wrap = True
ctf5.margin_left = Inches(0.2)
ctf5.margin_top = Inches(0.1)
cp5 = ctf5.paragraphs[0]
cp5.text = "High-Performance GPU Training Engine: Trained on Kaggle Dual NVIDIA Tesla T4 GPUs using PyTorch DataParallel, Worker-Partitioned IterableDataset (zero shard duplication), Context-Managed np.load (zero memory leaks), and FP16 Mixed Precision (GradScaler) saving 45% VRAM."
cp5.font.name = FONT_NAME
cp5.font.size = Pt(10)
cp5.font.bold = True
cp5.font.color.rgb = COLOR_HEADER_BG

# ==============================================================================
# SLIDE 6: Baseline Evaluation: ResNet-18 Test Results & Failure Analysis
# ==============================================================================
slide6 = prs.slides.add_slide(blank_layout)
add_header(slide6, 
           "Baseline Model Evaluation: ResNet-18 Test Results & Failure Diagnostics",
           "Holdout Testing on 2022 Mega-Flood: Demonstrating the SMAP Coarse Grid Trap & Over-Prediction Failure Mode")

res18_img = "littlelife-ml/ResNet18-Test-Results.jpg"
if os.path.exists(res18_img):
    slide6.shapes.add_picture(res18_img, Inches(0.8), Inches(1.45), width=Inches(11.733), height=Inches(4.5))

# Bottom Alert Callout Card
callout6 = slide6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(6.05), Inches(11.733), Inches(1.1))
callout6.fill.solid()
callout6.fill.fore_color.rgb = RGBColor(0xFE, 0xF2, 0xF2) # Red 50
callout6.line.color.rgb = RGBColor(0xFE, 0xCA, 0xCA) # Red 200
ctf6 = callout6.text_frame
ctf6.word_wrap = True
ctf6.margin_left = Inches(0.2)
ctf6.margin_top = Inches(0.08)
cp6_1 = ctf6.paragraphs[0]
cp6_1.text = "ResNet-18 Baseline Failure Diagnostics (Holdout Precision: 51.80% | Recall: 74.20% | IoU: 44.90%):"
cp6_1.font.name = FONT_NAME
cp6_1.font.size = Pt(10)
cp6_1.font.bold = True
cp6_1.font.color.rgb = COLOR_RED_ACC

cp6_2 = ctf6.add_paragraph()
cp6_2.text = "1. Blocky Rectangular Artifacts: Coarse ~9km SMAP soil moisture injected square grid artifacts into 500m feature maps.\n2. 'Whole Country Turns Red' Problem: BCE(pos_weight=9) + Dice double-corrected class imbalance, causing rampant false alarms across dry terrain."
cp6_2.font.name = FONT_NAME
cp6_2.font.size = Pt(9)
cp6_2.font.color.rgb = COLOR_TEXT_MAIN

# ==============================================================================
# SLIDE 7: Production Evaluation: ResNet-34 Test Results (2022 Mega-Flood)
# ==============================================================================
slide7 = prs.slides.add_slide(blank_layout)
add_header(slide7, 
           "Production Model Evaluation: ResNet-34 Test Results (2022 Mega-Flood)",
           "Holdout Testing on Unseen 2022 Disaster: Clean Boundary Alignment, Crisp Contours & Verified Generalization")

res34_img = "littlelife-ml/ResNet34-Test-Results.jpg"
if os.path.exists(res34_img):
    slide7.shapes.add_picture(res34_img, Inches(0.8), Inches(1.45), width=Inches(11.733), height=Inches(4.5))

# Bottom Success Callout Card
callout7 = slide7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(6.05), Inches(11.733), Inches(1.1))
callout7.fill.solid()
callout7.fill.fore_color.rgb = RGBColor(0xEC, 0xFD, 0xF5) # Emerald 50
callout7.line.color.rgb = RGBColor(0xA7, 0xF3, 0xD0) # Emerald 200
ctf7 = callout7.text_frame
ctf7.word_wrap = True
ctf7.margin_left = Inches(0.2)
ctf7.margin_top = Inches(0.08)
cp7_1 = ctf7.paragraphs[0]
cp7_1.text = "ResNet-34 Production Model Empirical Breakthrough (Precision: 67.36% | Recall: 83.65% | IoU: 63.84%):"
cp7_1.font.name = FONT_NAME
cp7_1.font.size = Pt(10)
cp7_1.font.bold = True
cp7_1.font.color.rgb = COLOR_EMERALD_H

cp7_2 = ctf7.add_paragraph()
cp7_2.text = "1. Pure Dice Loss Breakthrough: Optimizing geometric set overlap directly completely eliminated false alarms and map-wide over-prediction.\n2. Natural Boundary Adherence: Dropping coarse SMAP and upgrading to 5.5km CHIRPS enables predictions to tightly hug real physical river basin contours."
cp7_2.font.name = FONT_NAME
cp7_2.font.size = Pt(9)
cp7_2.font.color.rgb = COLOR_TEXT_MAIN

# ==============================================================================
# SLIDE 8: Model Architecture Comparison & Benchmark Summary
# ==============================================================================
slide8 = prs.slides.add_slide(blank_layout)
add_header(slide8, 
           "Model Architecture Comparison & Benchmark Summary",
           "Table 4.3: ResNet-18 Baseline vs. ResNet-34 Production Model Evaluated on the 2022 Blind Test Set")

# Benchmark Table
table_shape = slide8.shapes.add_table(9, 4, Inches(0.8), Inches(1.45), Inches(11.733), Inches(3.6))
table = table_shape.table
table.columns[0].width = Inches(2.7)
table.columns[1].width = Inches(2.9)
table.columns[2].width = Inches(3.1)
table.columns[3].width = Inches(3.033)

headers = ["Evaluation Attribute", "Architecture 3 (ResNet-18 Baseline)", "Architecture 4 (ResNet-34 Production)", "Engineering Impact / Significance"]
for col_idx, h in enumerate(headers):
    cell = table.cell(0, col_idx)
    cell.fill.solid()
    cell.fill.fore_color.rgb = COLOR_HEADER_BG
    p = cell.text_frame.paragraphs[0]
    p.text = h
    p.font.name = FONT_NAME
    p.font.size = Pt(10)
    p.font.bold = True
    p.font.color.rgb = COLOR_TEXT_WHITE

rows_data = [
    ("Input Features", "7 Bands (Includes SMAP ~9km)", "6 Clean Bands (No SMAP, CHIRPS 5.5km)", "Eliminated blocky rectangular artifacts"),
    ("Backbone Capacity", "ResNet-18 (11.7M params)", "ResNet-34 (21.8M params)", "Doubled depth for multi-scale topography"),
    ("ConvLSTM Hidden Dim", "128 channels", "256 channels", "Doubled temporal memory capacity"),
    ("Loss Function", "Combined BCE(pos_weight=9) + Dice", "Pure Dice Loss", "Solved map-wide over-prediction problem"),
    ("Territorial Filter", "50% Pakistan Coverage", "90% Pakistan Coverage", "Eliminated border artifact false alarms"),
    ("Precision (Exactness)", "51.80%", "67.36% (+15.56%)", "Massive reduction in false alarms"),
    ("Recall (Detection)", "74.20%", "83.65% (+9.45%)", "Detects ~84 of every 100 flood pixels"),
    ("IoU (Spatial Overlap)", "44.90%", "63.84% (+18.94%)", "Tightly hugs physical river basin boundaries")
]

for row_idx, rdata in enumerate(rows_data):
    for col_idx, val in enumerate(rdata):
        cell = table.cell(row_idx + 1, col_idx)
        cell.fill.solid()
        if row_idx % 2 == 0:
            cell.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        else:
            cell.fill.fore_color.rgb = RGBColor(0xF8, 0xFA, 0xFC)
        p = cell.text_frame.paragraphs[0]
        p.text = val
        p.font.name = FONT_NAME
        p.font.size = Pt(9)
        if col_idx == 0:
            p.font.bold = True
            p.font.color.rgb = COLOR_TEXT_MAIN
        elif col_idx == 2 and ("+" in val or "67.36%" in val or "83.65%" in val or "63.84%" in val):
            p.font.bold = True
            p.font.color.rgb = COLOR_EMERALD_H
        else:
            p.font.color.rgb = COLOR_TEXT_MUT

# Bottom Two Cards
create_card(slide8, Inches(0.8), Inches(5.2), Inches(5.7), Inches(1.9), COLOR_RED_ACC,
            "ResNet-18 Failure Diagnostics",
            [
                ("1. Coarse SMAP Trap", "Ingesting 9km SMAP into 500m grid created blocky square artifacts."),
                ("2. Double Correction Bug", "BCE(pos_weight=9) + Dice double-corrected imbalance, causing model to predict flood everywhere across dry deserts ('whole country turns red').")
            ])

create_card(slide8, Inches(6.8), Inches(5.2), Inches(5.733), Inches(1.9), COLOR_EMERALD_H,
            "ResNet-34 Production Breakthrough",
            [
                ("Pure Dice Loss Solution", "Optimizing geometric set overlap directly forced model to predict tight, crisp contours, driving Precision +15.56% and IoU +18.94%."),
                ("Holdout Validation", "Evaluated on unseen 2022 Mega-Flood: detects 84/100 flood zones while maintaining high operational precision (67.4%).")
            ])

# ------------------------------------------------------------------------------
# SAVE PRESENTATION DECK
# ------------------------------------------------------------------------------
output_pptx = "littlelife-ml/LittleLife_ML_Final_Presentation_Deck_8Slides.pptx"
prs.save(output_pptx)
print(f"Successfully generated expanded 8-slide presentation deck: {output_pptx}")

# Also try saving to original name if not locked
orig_pptx = "littlelife-ml/LittleLife_ML_Final_Presentation_Deck.pptx"
try:
    prs.save(orig_pptx)
    print(f"Successfully updated original deck: {orig_pptx}")
except PermissionError:
    print(f"Note: {orig_pptx} is currently open in PowerPoint. Saved to {output_pptx}!")

