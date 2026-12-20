# V4 data preparation and provenance

The original study runs used /data/workzone/akere/Project. Original scripts are included byte-for-byte. The legacy five-frame V1–V3 data/model scripts were excluded from this clean release because the reported main benchmark uses frozen V4 annual inputs. Keep the untouched original source ZIPs in private revision storage.

## Data acquisition and preparation

1. Acquire original DEM, GFD event-union and temporal label exports on the study grids. The original acquisition/export code for these products was not included in the server code export. Landsat_GEE_Code.txt contains the exact annual 12-band Landsat/CHIRPS exporter aligned to the validated terrain grids; it does not export the terrain bands.
2. terrain/prepare_terrain_v4.py assembles the terrain tiles (including the two Kogi tiles); the two audit scripts verify alignment and source pixels. find_dem_candidates.py, inventory_v4_inputs.py and compare_kogi_anchors_v4.py document the terrain checks. Run against an isolated reconstruction workspace with the original directory layout.
3. The original 12-band stack must be combined with four static terrain bands. The exact original 12+4-band assembly script was not included; use the archived validated 16-band V4 rasters for exact training replay. Final reader checks expect data_v4_clean/<zone>/<zone>_<year>_bands16_v4clean*.tif for each of 2000–2024; Kogi has two tiles per year and each other zone one.
4. experiments/align_labels_v4.py aligns source GFD static and temporal labels to the terrain reference raster with nearest-neighbor interpolation and preserves an observation mask. experiments/audit_labels_v4.py checks aligned label outputs.
5. experiments/make_patch_metadata_v4.py constructs the frozen V4 split metadata; experiments/build_temporal_crossfit_index_v4.py builds the temporal cross-fit indices. The original split CSVs remain required for exact replication because changes to raster coverage can affect sampled patches. experiments/audit_selected_patch_missingness_v4.py audits missingness.
6. gee_perm_water.js is the original GFD permanent-water exporter used by the separate permanent-water control implemented in experiments/review2.py.
7. The original sensor pairing/export routine used for Table S2 is not present. experiments/jag_phase3.py implements the follow-up fixed-checkpoint perturbation using the measured offsets embedded in the original code. The recorded sensor audit means are provided in figures/data/S2_sensors.csv.

The public source products are identified in the paper (Landsat Collection 2 Level 2, CHIRPS, Copernicus GLO-30, Global Flood Database, JRC Global Surface Water, WorldPop and the IOM flood assessments). The derived rasters, patch rows, model weights and large caches are preserved by the authors separately. This folder does not grant redistribution rights for third-party data.
