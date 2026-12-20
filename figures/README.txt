How reference sampling shapes transferability estimates for Landsat-based flood susceptibility models: evidence from four Nigerian landscapes
Python source for Figures 1–20

Extract this ZIP before running. Use a new Python 3.12 environment with Liberation Sans installed for the closest typographic match. The script falls back to DejaVu Sans. It needs no GPU, network downloads of study data or model retraining. Package installation needs access to a Python package index unless the dependencies are already installed.

From this folder on the Linux server

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python make_figures.py

From this folder in Windows Command Prompt

    py -3.12 -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python make_figures.py

For Figure 1 alone, run the following command in this folder.

    python make_figure_01.py

The locator frame in panel (a) reads the actual limits of panel (b) in longitude and latitude. Its northeast and southeast corners connect to the northwest and southwest corners of the enlarged panel. The frame and connectors update when the Nigeria panel limits change. Latitude labels sit on the outer right to keep both lines clear. The script writes the PDF, PNG and lightweight preview for Figure 1. To rebuild the entire gallery, run make_figures.py.

Outputs
    figures/           Twenty publication figures in PDF
    png_300dpi/        Twenty 300 dpi exports
    check/             Lightweight previews
    gallery.pdf        All 20 captioned plates, with a PDF outline

Running again replaces generated output in these locations. Keep the data/ and raw/ directories with the Python scripts. The CSV file names preserve their original study identifiers. Use the mapping below to find the inputs for each revised figure. Captions in captions.json are used for the gallery.

The entry point runs audit.py to check the exported summaries, render.py to draw the figures, then gallery.py to build the gallery. It exports the PNG files from each final figure PDF. To change a particular chart, edit its numbered function in render.py. Font substitutions and library versions can alter text spacing. The scripts were tested with Python 3.12, Matplotlib 3.10, NumPy 2.3, pandas 2.2, Pillow 13, Shapely 2.2 and PyMuPDF 1.26.

Map sources
The national and continental maps in Figures 1 and 6 use Natural Earth country polygons at 1:50 million. Figure 1 uses the graticule of panel B in raw/landsat.png to estimate the study windows. The labels and Figure 6 locations are their approximate midpoints. These coordinates are for orientation and should not be used to recreate the sampling masks. The Landsat details in Figure 1, block relief in Figures 3, 4 and 17, local and transferred maps in Figures 7–9, and LGA outlines and fills in Figure 11 come from the authors' existing cartography. The figures retain the original mapped pixels. The original pixel dimensions limit detail at high magnification. In particular, the crops in Figure 4 share the resolution of Figure 3. No new map was estimated from a zone score. For reclassification or a different map projection, use the original georeferenced rasters, lattice predictions and LGA boundary files. These are not in the supplied results archive. Figures 8 and 9 are benchmark susceptibility maps and do not represent the historical small-model runs.

Inputs
Some CSV filenames preserve earlier figure numbers. Use the mapping below.
1–3   raw/world.geojson, raw/landsat, the matched model definitions and raw/M03 panels
4     raw/M03 panels, F10_sensitivity
5     distance_figure.py with F04_benchmark and data/distance means and intervals
6     F05_transfer, world.geojson
7–9   raw/M06, M07 and key
10    F08_budget, F08_adaptation, F08_target_only
11    Impact_maps, F09_LGA
12    S2_sensors, S3_offsets
13    F11_radar
14    spatial/conditional_ranges
15    factorial/transfer_by_direction
16    F13_radar
17    F10_sensitivity, raw/M03 panels
18    follow/directions
19    follow/*_summary
20    follow/*_draws and follow/*_by_direction

audit.py checks the score keys and selection, paired contrasts, omissions and aggregation of local draws in data/follow. It does not regenerate model predictions or the original cartography. The included data are limited to plot inputs and audit records. The audit checks that both periods report the same launcher identifier. The training launcher and server paths are excluded. No training job is needed to regenerate the plots. The original and historical calibration data share source models and targets, so draws are not independent geographic replicates.

Figure 4 uses blue for positive counts and red for the maximum block share.
Figures 10 and 12 use 0.82-point lines. Symbols identify measured values.
Straight segments connect the observations without smoothing. Figure 10
uses equally spaced doublings of the number of labelled patches. Its
vertical axes have different ranges. Figure 12 shows the same reflectance
scale for both sensors and the same AUC scale for both model panels.
