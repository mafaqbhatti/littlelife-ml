// ==============================================================================
// LITTLELIFE FLOOD FORECASTING SYSTEM: GOOGLE EARTH ENGINE (GEE) VISUALIZER
// ==============================================================================
// Target Region : Entire Sovereign Territory of Pakistan (Official Polygon)
// Event Shown   : Peak of Historic 2022 Pakistan Mega-Flood (August 15 - 28, 2022)
// Resolution    : 500-meter analytical scale across Pakistan
//
// HOW TO USE IN GOOGLE EARTH ENGINE:
// 1. Open Google Earth Engine Code Editor: https://code.earthengine.google.com/
// 2. Paste this entire script into the code editor panel.
// 3. Click "Run" at the top.
// 4. In the "Layers" panel (top-right of map), toggle each layer on/off to inspect:
//    - Area of Interest (Pakistan Red Border)
//    - ESA WorldCover Land Classification (10m)
//    - Sentinel-1 SAR Radar (VV - Co-polarization, dark = water)
//    - Sentinel-1 SAR Radar (VH - Cross-polarization, vegetation/floods)
//    - CHIRPS Precipitation (~5.5km Rainfall Heatmap)
//    - NASA SRTM Elevation (0 to 8,611m normalized)
//    - Topographic Slope (Drainage angles)
//    - Ground Truth Flood Extent (August 2022 Inundation Mask)
// 5. Take screenshots or use the built-in GEE camera tool for your slides.
// ==============================================================================

// ------------------------------------------------------------------------------
// 1. DEFINE PAKISTAN NATIONAL BOUNDARY POLYGON
// ------------------------------------------------------------------------------
var pakistanGeom = ee.FeatureCollection('USDOS/LSIB_SIMPLE/2017')
  .filter(ee.Filter.eq('country_na', 'Pakistan'))
  .geometry()
  .simplify({maxError: 1000});

// Center map view on Pakistan
Map.setCenter(69.3451, 30.3753, 6);
Map.setOptions('SATELLITE');

// ------------------------------------------------------------------------------
// 2. TEMPORAL WINDOW: PEAK MONSOON MEGA-FLOOD (AUGUST 2022)
// ------------------------------------------------------------------------------
var startDate = '2022-08-15';
var endDate   = '2022-08-28';

// ------------------------------------------------------------------------------
// 3. LAYER 1: AREA OF INTEREST (RED VECTOR BOUNDARY)
// ------------------------------------------------------------------------------
var emptyImage = ee.Image().byte();
var pakistanOutline = emptyImage.paint({
  featureCollection: ee.FeatureCollection([ee.Feature(pakistanGeom)]),
  color: 1,
  width: 3
});
Map.addLayer(pakistanOutline, {palette: ['#FF0000']}, '1. Area of Interest (Pakistan Border)', true);

// ------------------------------------------------------------------------------
// 4. LAYER 2: ESA WORLDCOVER 10m LAND CLASSIFICATION
// ------------------------------------------------------------------------------
var worldCover = ee.ImageCollection('ESA/WorldCover/v200')
  .filterBounds(pakistanGeom)
  .first()
  .clip(pakistanGeom);

var worldCoverVis = {
  bands: ['Map'],
  min: 10,
  max: 100,
  palette: [
    '006400', // 10: Tree cover (Dark Green)
    'ffbb22', // 20: Shrubland (Orange-Yellow)
    'ffff4c', // 30: Grassland (Light Yellow)
    'f096ff', // 40: Cropland (Pink / Purple)
    'fa0000', // 50: Built-up Urban (Red)
    'b4b4b4', // 60: Bare / sparse vegetation (Gray)
    'f0f0f0', // 70: Snow and Ice (White)
    '0064c8', // 80: Permanent Water Bodies (Blue)
    '0096a0', // 90: Herbaceous wetland (Cyan)
    '00cf75', // 95: Mangroves (Bright Green)
    'fae6a0'  // 100: Moss and lichen
  ]
};
Map.addLayer(worldCover, worldCoverVis, '2. Land Classification (ESA WorldCover 10m)', false);

// ------------------------------------------------------------------------------
// 5. LAYER 3 & 4: SENTINEL-1 C-BAND SAR MICROWAVE RADAR (VV & VH)
// ------------------------------------------------------------------------------
var s1Col = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(pakistanGeom)
  .filterDate(startDate, endDate)
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'));

// Apply 3x3 circular focal median filter to remove radar speckle noise
var s1SpeckleFiltered = s1Col.map(function(img) {
  var vv = img.select('VV').focal_median({radius: 3, kernelType: 'circle', units: 'pixels'});
  var vh = img.select('VH').focal_median({radius: 3, kernelType: 'circle', units: 'pixels'});
  return vv.rename('VV').addBands(vh.rename('VH'));
});

var s1Composite = s1SpeckleFiltered.median().clip(pakistanGeom);

// VV Co-polarization (smooth water = dark / specular reflection)
var vvVis = {
  bands: ['VV'],
  min: -25,
  max: 0,
  palette: ['#000000', '#2B2B2B', '#5A5A5A', '#8E8E8E', '#C2C2C2', '#FFFFFF']
};
Map.addLayer(s1Composite.select('VV'), vvVis, '3. Sentinel-1 SAR VV (Radar Water Absorption)', false);

// VH Cross-polarization (volume scattering on submerged vegetation)
var vhVis = {
  bands: ['VH'],
  min: -30,
  max: -5,
  palette: ['#000000', '#2B2B2B', '#5A5A5A', '#8E8E8E', '#C2C2C2', '#FFFFFF']
};
Map.addLayer(s1Composite.select('VH'), vhVis, '4. Sentinel-1 SAR VH (Cross-Pol Backscatter)', false);

// ------------------------------------------------------------------------------
// 6. LAYER 5: CHIRPS DAILY PRECIPITATION (~5.5km RESOLUTION)
// ------------------------------------------------------------------------------
var chirpsCol = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
  .filterBounds(pakistanGeom)
  .filterDate(startDate, endDate)
  .select('precipitation');

var totalRainfallMm = chirpsCol.sum().clip(pakistanGeom);

var rainVis = {
  min: 0,
  max: 200,
  palette: ['#FFFFFF', '#C6DBEF', '#6BAED6', '#3182BD', '#08519C', '#08306B', '#49006A']
};
Map.addLayer(totalRainfallMm, rainVis, '5. CHIRPS Precipitation (August 2022 Storm Sum)', false);

// ------------------------------------------------------------------------------
// 7. LAYER 6 & 7: NASA SRTM DIGITAL ELEVATION (DEM) & TOPOGRAPHIC SLOPE
// ------------------------------------------------------------------------------
var srtm = ee.Image('USGS/SRTMGL1_003').select('elevation').clip(pakistanGeom);
var slope = ee.Terrain.slope(srtm).clip(pakistanGeom);

var elevVis = {
  min: 0,
  max: 5000,
  palette: ['#1A9850', '#91CF60', '#D9EF8B', '#FEE08B', '#FC8E59', '#D73027', '#7F0000', '#FFFFFF']
};
Map.addLayer(srtm, elevVis, '6. NASA SRTM Elevation (Drainage Catchments)', false);

var slopeVis = {
  min: 0,
  max: 30,
  palette: ['#FFFFFF', '#F0F0F0', '#BDBDBD', '#636363', '#000000']
};
Map.addLayer(slope, slopeVis, '7. Topographic Slope (Flat Inundation Plains vs Mountain Runoff)', false);

// ------------------------------------------------------------------------------
// 8. LAYER 8: GROUND TRUTH FLOOD EXTENT (1-WEEK AHEAD TARGET)
// ------------------------------------------------------------------------------
// Mask permanent rivers (Indus, Jhelum, etc.) and dams (Tarbela, Lake Manchar)
var jrcPermanentWater = ee.Image('JRC/GSW1_4/GlobalSurfaceWater')
  .select('occurrence')
  .gte(80)
  .unmask(0);

// Detect anomalous SAR water (VV < -16 dB)
var sarWater = s1Composite.select('VV').lt(-16);

// Filter steep mountain radar shadows (Slope < 15 degrees)
var floodAnomalous = sarWater.and(jrcPermanentWater.not()).and(slope.lt(15));

// Morphological opening (focal min then max) to remove 1-pixel sensor noise
var floodCleaned = floodAnomalous
  .focal_min({radius: 1, kernelType: 'circle', units: 'pixels'})
  .focal_max({radius: 1, kernelType: 'circle', units: 'pixels'})
  .clip(pakistanGeom);

var floodMaskVis = {
  min: 0,
  max: 1,
  palette: ['#00000000', '#00E5FF'] // Transparent dry land, electric cyan floodwater
};
Map.addLayer(floodCleaned.selfMask(), {palette: ['#00E5FF']}, '8. Ground Truth Flood Extent (August 2022 Mega-Flood)', true);

print('Pakistan Multi-Modal Earth Observation Layers Loaded Successfully.');
print('Toggle layers in the top-right "Layers" menu to inspect any individual band.');

