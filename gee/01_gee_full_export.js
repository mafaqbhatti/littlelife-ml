// ================================================================
// PAKISTAN FLOOD DATASET v2 — FULL EXPORT SCRIPT
// ================================================================
// Region : Whole Pakistan (real polygon, NOT bounding box)
// Years  : 2016 - 2026 (auto-capped to latest safely usable week)
// Weeks  : non-overlapping 7-day bins, April 1 - Nov 30 each year
// Scale  : 500m | Format: GeoTIFF (cloud-optimized)
//
// VERIFIED DATA SOURCES (confirmed from console output 2026-09-13):
//   Sentinel-1  : available 2014-10-03 to 2026-09-13 ✓
//   CHIRPS daily: available 1981-01-01 to 2026-08-31 ✓
//   (weeks after CHIRPS cutoff will have QA_Rain=0, dropped in preprocessing)
//
// FEATURE BANDS (6):
//   VV, VH, Rainfall, Elevation, Slope, LandCover
//
// ALL BANDS PER FILE (11):
//   VV, VH, Rainfall, Elevation, Slope, LandCover,
//   FloodLabel_1w, QA_SAR, QA_Rain, QA_Label, QA_InPakistan
//
// CHANGES FROM PREVIOUS PIPELINE:
//   1. Rainfall: CHIRPS (~5.5km) replaces GPM IMERG (~10km)
//   2. SoilMoisture (SMAP ~9km): DROPPED — caused blocky predictions
//   3. Feature bands: 6 (was 7), total bands: 11 (was 13)
//
// DRIVE STRUCTURE:
//   pak_flood_final_data/
//     pak_flood_final_2016/
//       PK_6band_2016_W01_2016-04-01.tif
//       PK_6band_2016_W02_2016-04-08.tif
//       ...
//     pak_flood_final_2017/
//       ...
//     pak_flood_final_2026/
//       ...
//
// OUTSIDE-PAKISTAN PIXELS:
//   All bands set to -9999 for pixels outside the Pakistan polygon.
//   QA_InPakistan band = 1 inside, 0 outside.
//   Preprocessing MUST use this to drop or mask border pixels —
//   the previous pipeline's bug was filling -9999 with mean values.
// ================================================================

// ================================================================
// SECTION 1: CONFIGURATION
// ================================================================
var CONFIG = {
  startYear        : 2016,
  endYear          : 2026,
  seasonStartMonth : 4,    // April
  seasonStartDay   : 1,
  seasonEndMonth   : 11,   // November
  seasonEndDay     : 30,
  weekLengthDays   : 7,
  scale            : 500,
  crs              : 'EPSG:4326',
  maxPixels        : 1e13,
  leadDays         : 7,    // forecast horizon = 1 week ahead
  labelWindow      : 7,    // days after lead offset for flood evidence
  driveRootFolder  : 'pak_flood_final_data'
};

// ================================================================
// SECTION 2: REGION — REAL PAKISTAN POLYGON
// ================================================================
var pakistanGeom = ee.FeatureCollection('USDOS/LSIB_SIMPLE/2017')
  .filter(ee.Filter.eq('country_na', 'Pakistan'))
  .geometry()
  .simplify({maxError: 1000});

var exportRegion = pakistanGeom.bounds();

var countryMask = ee.Image.constant(1)
  .clip(pakistanGeom)
  .unmask(0)
  .rename('QA_InPakistan');

print('Pakistan polygon loaded.');

// ================================================================
// SECTION 3: DATA AVAILABILITY CHECK
// ================================================================
print('=== DATA AVAILABILITY CHECK ===');

var s1Latest = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(exportRegion)
  .sort('system:time_start', false)
  .first();
print('Latest Sentinel-1 date:',
  ee.Date(s1Latest.get('system:time_start')).format('YYYY-MM-dd'));

var chirpsLatest = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
  .filterBounds(exportRegion)
  .sort('system:time_start', false)
  .first();
print('Latest CHIRPS date:',
  ee.Date(chirpsLatest.get('system:time_start')).format('YYYY-MM-dd'));

print('If CHIRPS latest date is before your end date, weeks after');
print('that will have QA_Rain=0 — expected, handled by preprocessing.');

// ================================================================
// SECTION 4: STATIC LAYERS
// ================================================================
var srtm = ee.Image('USGS/SRTMGL1_003').select('elevation');
var elevNorm = srtm.divide(8611).clamp(0, 1).rename('Elevation').unmask(0);

var slopeRaw = ee.Terrain.slope(srtm);
var slopeNorm = slopeRaw.divide(60).clamp(0, 1).rename('Slope').unmask(0);

var landCoverRaw = ee.ImageCollection('ESA/WorldCover/v200')
  .filterBounds(exportRegion)
  .first()
  .select('Map');
var landCoverNorm = landCoverRaw.subtract(10).divide(90)
  .clamp(0, 1).rename('LandCover').unmask(0);

var jrcOccurrence = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence');
var permWaterMask = jrcOccurrence.gte(80).unmask(0);

print('Static layers ready.');

// ================================================================
// SECTION 5: SAR (unchanged)
// ================================================================
function getSAR(startDate, endDate) {
  var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
    .filterBounds(exportRegion)
    .filterDate(startDate, endDate)
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
    .select(['VV', 'VH']);

  var hasData = s1.size().gt(0);

  var speckleFiltered = s1.map(function(image) {
    var vv = image.select('VV').focal_median({radius: 3, kernelType: 'circle', units: 'pixels'});
    var vh = image.select('VH').focal_median({radius: 3, kernelType: 'circle', units: 'pixels'});
    return vv.rename('VV').addBands(vh.rename('VH'))
             .copyProperties(image, ['system:time_start']);
  });

  var median = ee.Image(ee.Algorithms.If(
    hasData, speckleFiltered.median(),
    ee.Image.constant([0, 0]).rename(['VV', 'VH'])
  ));

  var vvNorm = median.select('VV').add(25).divide(25).clamp(0, 1).rename('VV');
  var vhNorm = median.select('VH').add(30).divide(25).clamp(0, 1).rename('VH');

  return {
    image: vvNorm.addBands(vhNorm).unmask(0),
    qa: ee.Image.constant(ee.Algorithms.If(hasData, 1, 0)).rename('QA_SAR')
  };
}

// ================================================================
// SECTION 6: RAINFALL — CHIRPS (~5.5km, replaces GPM ~10km)
// ================================================================
function getRainfall(startDate, endDate) {
  var chirps = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
    .filterBounds(exportRegion)
    .filterDate(startDate, endDate)
    .select('precipitation');

  var hasData = chirps.size().gt(0);

  // Weekly total (mm) = sum of daily precipitation
  var totalRainMm = ee.Image(ee.Algorithms.If(
    hasData,
    chirps.sum(),
    ee.Image.constant(0).rename('precipitation')
  ));

  // Normalize: 200mm weekly cap.
  // Verified: Aug 2022 monsoon week hits cap (max=1), which is
  // expected for extreme weeks — the cap clips the tail, not the
  // signal. Mean was 0.138, confirming real non-zero values.
  var rainNorm = totalRainMm.divide(200).clamp(0, 1).rename('Rainfall');

  return {
    image: rainNorm.unmask(0),
    qa: ee.Image.constant(ee.Algorithms.If(hasData, 1, 0)).rename('QA_Rain')
  };
}

// ================================================================
// SECTION 7: FLOOD LABEL (unchanged)
// ================================================================
function getFloodLabel(labelStartDate, labelEndDate) {
  var s1Col = ee.ImageCollection('COPERNICUS/S1_GRD')
    .filterBounds(exportRegion)
    .filterDate(labelStartDate, labelEndDate)
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .select('VV');

  var hasS1 = s1Col.size().gt(0);
  var s1Img = ee.Image(ee.Algorithms.If(
    hasS1, s1Col.median(), ee.Image.constant(-999).rename('VV')
  ));
  var sarWater = ee.Image(ee.Algorithms.If(
    hasS1, s1Img.lt(-16), ee.Image.constant(0)
  )).rename('sarWater');

  var jrcCol = ee.ImageCollection('JRC/GSW1_4/MonthlyHistory')
    .filterBounds(exportRegion)
    .filterDate(labelStartDate, labelEndDate)
    .map(function(img) { return img.select('water').eq(2); });

  var hasJRC = jrcCol.size().gt(0);
  var jrcWater = ee.Image(ee.Algorithms.If(
    hasJRC, jrcCol.max(), ee.Image.constant(0)
  )).rename('jrcWater');

  var rawFlood = sarWater.or(jrcWater);
  var anomalous = rawFlood.and(permWaterMask.not());
  var slopeFilter = slopeRaw.lt(15);
  var filtered = anomalous.and(slopeFilter);

  var eroded = filtered.focal_min({radius: 1, kernelType: 'circle', units: 'pixels'});
  var cleaned = eroded.focal_max({radius: 1, kernelType: 'circle', units: 'pixels'});

  var labelQA = ee.Image.constant(
    ee.Algorithms.If(hasS1.or(hasJRC), 1, 0)
  ).rename('QA_Label');

  return {
    image: cleaned.rename('FloodLabel_1w').toByte().unmask(0),
    qa: labelQA
  };
}

// ================================================================
// SECTION 8: BUILD WEEKLY COMPOSITE (6 features, 11 bands total)
// ================================================================
function buildWeeklyComposite(weekStart) {
  var weekEnd = weekStart.advance(CONFIG.weekLengthDays, 'day');

  var sar = getSAR(weekStart, weekEnd);
  var rain = getRainfall(weekStart, weekEnd);

  var labelStart = weekEnd.advance(CONFIG.leadDays, 'day');
  var labelEnd = labelStart.advance(CONFIG.labelWindow, 'day');
  var label = getFloodLabel(labelStart, labelEnd);

  var composite = sar.image
    .addBands(rain.image)
    .addBands(elevNorm)
    .addBands(slopeNorm)
    .addBands(landCoverNorm)
    .addBands(label.image)
    .addBands(sar.qa)
    .addBands(rain.qa)
    .addBands(label.qa)
    .addBands(countryMask)
    .toFloat();

  // Mark ALL bands as -9999 outside Pakistan polygon.
  // Preprocessing MUST respect this: either drop these pixels
  // entirely or keep them as nodata — NEVER fill with mean values.
  composite = composite.where(countryMask.eq(0), -9999);

  return composite;
}

// ================================================================
// SECTION 9: SAMPLE VERIFICATION (quick sanity check before export)
// ================================================================
var sampleWeekStart = ee.Date.fromYMD(2022, 8, 15);
var sample = buildWeeklyComposite(sampleWeekStart);

Map.centerObject(pakistanGeom, 5);
Map.setOptions('HYBRID');
Map.addLayer(sample.select('Rainfall'), {min: 0, max: 1,
  palette: ['white', '#AEE8F5', '#0055FF', 'purple']},
  'CHIRPS Rainfall (Aug 15-22, 2022)');
Map.addLayer(sample.select('FloodLabel_1w'), {min: 0, max: 1,
  palette: ['white', '#1565C0']},
  'FloodLabel +1w (Aug 2022)');

print('=== SAMPLE CHECK ===');
print('Mean rainfall:', sample.select('Rainfall').reduceRegion({
  reducer: ee.Reducer.mean(), geometry: exportRegion,
  scale: 5000, maxPixels: 1e9
}));
print('QA_SAR:', sample.select('QA_SAR').reduceRegion({
  reducer: ee.Reducer.mode(), geometry: exportRegion,
  scale: 5000, maxPixels: 1e9
}));
print('QA_Rain:', sample.select('QA_Rain').reduceRegion({
  reducer: ee.Reducer.mode(), geometry: exportRegion,
  scale: 5000, maxPixels: 1e9
}));
print('Flood pixels:', sample.select('FloodLabel_1w').reduceRegion({
  reducer: ee.Reducer.sum(), geometry: exportRegion,
  scale: 5000, maxPixels: 1e9
}));

// ================================================================
// SECTION 10: BULK EXPORT
// ================================================================
// Drive structure:
//   pak_flood_final_data/
//     pak_flood_final_2016/
//       PK_6band_2016_W01_2016-04-01.tif
//       ...
//     pak_flood_final_2026/
//       PK_6band_2026_W21_2026-08-19.tif

var todayMs = Date.now();
var bufferDays = CONFIG.leadDays + CONFIG.labelWindow + 5;
var cutoffJS = new Date(todayMs - bufferDays * 86400000);

var taskCount = 0;
var skippedCount = 0;

for (var year = CONFIG.startYear; year <= CONFIG.endYear; year++) {
  var seasonStartJS = new Date(year, CONFIG.seasonStartMonth - 1, CONFIG.seasonStartDay);
  var seasonEndJS = new Date(year, CONFIG.seasonEndMonth - 1, CONFIG.seasonEndDay);

  var weekStartJS = new Date(seasonStartJS.getTime());
  var weekIndex = 1;

  while (weekStartJS.getTime() + CONFIG.weekLengthDays * 86400000 <= seasonEndJS.getTime() + 86400000) {
    if (weekStartJS > cutoffJS) {
      skippedCount++;
      weekStartJS = new Date(weekStartJS.getTime() + CONFIG.weekLengthDays * 86400000);
      weekIndex++;
      continue;
    }

    var y = weekStartJS.getFullYear();
    var m = weekStartJS.getMonth() + 1;
    var d = weekStartJS.getDate();
    var weekStartEE = ee.Date.fromYMD(y, m, d);

    var dateStr = y + '-' + ('0' + m).slice(-2) + '-' + ('0' + d).slice(-2);

    // Folder: pak_flood_final_data/pak_flood_final_YYYY
    var yearFolder = CONFIG.driveRootFolder + '/pak_flood_final_' + y;

    // Filename: PK_6band_YYYY_WNN_YYYY-MM-DD
    var filePrefix = 'PK_6band_' + y + '_W' + ('0' + weekIndex).slice(-2) + '_' + dateStr;

    var comp = buildWeeklyComposite(weekStartEE);

    Export.image.toDrive({
      image: comp,
      description: 'PK_' + y + '_W' + ('0' + weekIndex).slice(-2),
      folder: yearFolder,
      fileNamePrefix: filePrefix,
      region: exportRegion,
      scale: CONFIG.scale,
      crs: CONFIG.crs,
      maxPixels: CONFIG.maxPixels,
      fileFormat: 'GeoTIFF',
      formatOptions: { cloudOptimized: true }
    });

    taskCount++;
    weekStartJS = new Date(weekStartJS.getTime() + CONFIG.weekLengthDays * 86400000);
    weekIndex++;
  }
}

print('');
print('=== EXPORT SUMMARY ===');
print('Total export tasks queued: ' + taskCount);
print('Weeks skipped (too recent for label): ' + skippedCount);
print('');
print('Band order in each GeoTIFF (11 bands):');
print('  0: VV');
print('  1: VH');
print('  2: Rainfall (CHIRPS ~5.5km)');
print('  3: Elevation');
print('  4: Slope');
print('  5: LandCover');
print('  6: FloodLabel_1w');
print('  7: QA_SAR');
print('  8: QA_Rain');
print('  9: QA_Label');
print('  10: QA_InPakistan');
print('');
print('Feature bands for model input: 0-5 (6 bands)');
print('Label band: 6');
print('QA bands: 7-9');
print('Country mask: 10');
print('');
print('Pixels outside Pakistan polygon: ALL bands = -9999');
print('');
print('Drive structure:');
print('  ' + CONFIG.driveRootFolder + '/');
print('    pak_flood_final_2016/');
print('      PK_6band_2016_W01_2016-04-01.tif');
print('      ...');
print('    pak_flood_final_2026/');
print('      PK_6band_2026_W21_....tif');
print('');
print('File naming: PK_6band_{year}_W{weekIndex}_{date}.tif');
print('Use Tasks tab -> Run All to start all ' + taskCount + ' exports.');
