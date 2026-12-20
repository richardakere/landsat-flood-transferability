# Validation of this package

- Replayed the archived numerical summaries and checked the distance-bin, calibration, spatial and paired model contrasts.
- Recomputed all fourteen distance-analysis CSV files from the original 640 prediction exports, test labels, distances, elevations and spatial cells. The parsed output tables match the archived values.
- Rebuilt all 20 PDF figure plates, PNG exports, the captioned gallery and graphical abstract. All 20 rebuilt plates had identical rasterized pixels to the final manuscript figures at 72 dpi. This checks the rendered content, not metadata or every possible renderer.
- Compiled the matching author's XeLaTeX archive (27-page proof, 35-page line-numbered article and 17-page supplement). The paper source archive is separate from this candidate repository.
- Audited both supplied server source archives. The selected inventory contains 60 original/source files, including all ten exact recorded production fingerprints. Every inventoried Python file passes syntax compilation and no unresolved local Python module name was found in static imports. Original GEE label/DEM and sensor-pairing export details and the exact 12+4-band stacking routine remain outside the snapshot. See data_preparation/README.md and experiments/README.md.
- No GPU training or raw-image data acquisition was performed. Map inputs use archived rendered panels. Some earlier tables use recorded summaries. Review redistribution permissions and author approval before public release.
