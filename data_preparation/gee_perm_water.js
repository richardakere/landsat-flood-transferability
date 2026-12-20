// Google Earth Engine (Code Editor): export the GFD permanent-water layer for the four zones.
// GFD band 'jrc_perm_water' = JRC Global Surface Water permanent water (1), as used by the Global Flood Database.
// Run once; four GeoTIFFs go to Google Drive folder 'perm_water'. Copy them to
// /data/workzone/akere/Project/perm_water_src/  (names: Kogi_gfd_perm_water.tif, ...).
var zones = {
  Kogi:    [5.93, 6.44, 8.56, 8.56],
  Anambra: [6.44, 5.44, 7.86, 6.86],
  Sokoto:  [4.44, 11.93, 6.57, 13.57],
  Borno:   [12.43, 10.44, 14.55, 12.56]
};
var gfd = ee.ImageCollection('GLOBAL_FLOOD_DB/MODIS_EVENTS/V1');
var jrc = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('transition').eq(1);  // fallback where no GFD event covers
Object.keys(zones).forEach(function (z) {
  var b = zones[z];
  var geom = ee.Geometry.Rectangle(b);
  var perm = gfd.filterBounds(geom).select('jrc_perm_water').max()
               .unmask(jrc).unmask(0).gt(0).toByte().rename('perm');
  Export.image.toDrive({
    image: perm, description: z + '_gfd_perm_water', folder: 'perm_water',
    fileNamePrefix: z + '_gfd_perm_water', region: geom, scale: 30, crs: 'EPSG:4326', maxPixels: 1e10
  });
});
