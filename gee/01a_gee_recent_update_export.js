// ================================================================
// PAKISTAN FLOOD DATASET v2 — RECENT UPDATE EXPORT SCRIPT
// ================================================================
// Region : Whole Pakistan (real polygon, NOT bounding box)
// Update for late August and September 2026
// ================================================================

// ================================================================
// SECTION 1: CONFIGURATION
// ================================================================
var CONFIG = {
  startYear        : 2026,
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
print('Checking data for recent weeks (late Aug - Sep 2026)...');

var s1Latest = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(exportRegion)
  .sort('system:time_start', false)
  .first();
print('Latest Sentinel-1 date available in GEE:',
  ee.Date(s1Latest.get('system:time_start')).format('YYYY-MM-dd'));

var chirpsLatest = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
  .filterBounds(exportRegion)
  .sort('system:time_start', false)
  .first();
print('Latest CHIRPS date available in GEE:',
  ee.Date(chirpsLatest.get('system:time_start')).format('YYYY-MM-dd'));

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

// ================================================================
// SECTION 5: SAR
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
// SECTION 6: RAINFALL — CHIRPS
// ================================================================
function getRainfall(startDate, endDate) {
  var chirps = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
    .filterBounds(exportRegion)
    .filterDate(startDate, endDate)
    .select('precipitation');

  var hasData = chirps.size().gt(0);

  var totalRainMm = ee.Image(ee.Algorithms.If(
    hasData, chirps.sum(), ee.Image.constant(0).rename('precipitation')
  ));

  var rainNorm = totalRainMm.divide(200).clamp(0, 1).rename('Rainfall');

  return {
    image: rainNorm.unmask(0),
    qa: ee.Image.constant(ee.Algorithms.If(hasData, 1, 0)).rename('QA_Rain')
  };
}

// ================================================================
// SECTION 7: FLOOD LABEL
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
// SECTION 8: BUILD WEEKLY COMPOSITE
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

  composite = composite.where(countryMask.eq(0), -9999);

  return composite;
}

// ================================================================
// SECTION 9: UPDATE BULK EXPORT
// ================================================================
// We only want to export weeks AFTER Week 21 (2026-08-19).
// Week 21 start date: 2026-08-19
var lastDownloadedWeekStart = new Date(2026, 7, 19); // Month is 0-indexed, so 7 is August.

var todayMs = Date.now();
// Calculate cutoff. If you want to force export even without labels, we could reduce buffer.
// But we should stick to the same buffer logic to be safe, or print warnings.
var bufferDays = CONFIG.leadDays + CONFIG.labelWindow + 5;
var cutoffJS = new Date(todayMs - bufferDays * 86400000);

var taskCount = 0;
var skippedTooRecentCount = 0;

var year = 2026;
var seasonStartJS = new Date(year, CONFIG.seasonStartMonth - 1, CONFIG.seasonStartDay);
var seasonEndJS = new Date(year, CONFIG.seasonEndMonth - 1, CONFIG.seasonEndDay);

var weekStartJS = new Date(seasonStartJS.getTime());
var weekIndex = 1;

print('=== TARGETING NEW WEEKS (AFTER W21, 2026-08-19) ===');

while (weekStartJS.getTime() + CONFIG.weekLengthDays * 86400000 <= seasonEndJS.getTime() + 86400000) {
  
  if (weekStartJS.getTime() <= lastDownloadedWeekStart.getTime()) {
    // Skip already downloaded weeks
    weekStartJS = new Date(weekStartJS.getTime() + CONFIG.weekLengthDays * 86400000);
    weekIndex++;
    continue;
  }

  if (weekStartJS > cutoffJS) {
    skippedTooRecentCount++;
    weekStartJS = new Date(weekStartJS.getTime() + CONFIG.weekLengthDays * 86400000);
    weekIndex++;
    continue;
  }

  var y = weekStartJS.getFullYear();
  var m = weekStartJS.getMonth() + 1;
  var d = weekStartJS.getDate();
  var weekStartEE = ee.Date.fromYMD(y, m, d);
  var dateStr = y + '-' + ('0' + m).slice(-2) + '-' + ('0' + d).slice(-2);

  var yearFolder = CONFIG.driveRootFolder + '/pak_flood_final_' + y;
  var filePrefix = 'PK_6band_' + y + '_W' + ('0' + weekIndex).slice(-2) + '_' + dateStr;

  print('Queuing Export for: ' + filePrefix);

  var comp = buildWeeklyComposite(weekStartEE);

  Export.image.toDrive({
    image: comp,
    description: 'PK_' + y + '_W' + ('0' + weekIndex).slice(-2) + '_UPDATE',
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

print('');
print('=== UPDATE EXPORT SUMMARY ===');
print('Total new weeks queued: ' + taskCount);
print('Weeks skipped (too recent for label): ' + skippedTooRecentCount);
print('Go to Tasks tab -> Run to export the missing late Aug/Sep weeks.');
