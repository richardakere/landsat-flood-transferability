# Reference sampling and flood susceptibility transfer

**How reference sampling shapes transferability estimates for Landsat-based flood susceptibility models: evidence from four Nigerian landscapes**

Richard Joshua Akeredolu · Homa Bahmani · Ao Yibin · Ologun Sodiq Babatunde

Replication candidate for ISPRS Journal of Photogrammetry and Remote Sensing. Intended for release after author review and permission checks.

## Reproduce the paper's numerical and graphical evidence on CPU

Python 3.12 is used for replay. Install the dependencies in a fresh environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
python reproduce.py --figures
```

The first command that runs reproduce.py checks the final distance-bin comparisons, elevation balance, interval summaries, paired model contrasts, spatial summaries and calibration. The second also generates all 20 publication figures, the figure gallery, PNG exports and graphical abstract. All use archived study evidence rather than retraining neural networks. For the closest visual layout install Liberation Sans. Font versions can affect text spacing.

| Component | Reproduction entry point | Evidence |
|---|---|---|
| Distance analysis | analysis/distance/verify_tables.py | Figure 5 and Tables S30–S37 |
| Architecture and scaling | analysis/contrasts.py; analysis/sensitivity/recalculate.py | Tables S22–S23 and paired comparisons |
| Spatial diagnostics | analysis/spatial.py | Block deletion, distance decomposition and environmental contrasts |
| Historical and calibration | figures/audit.py | Historical comparisons and local calibration summaries |
| Figures 1–20 | figures/make_figures.py | All final plates |
| Graphical abstract | figures/graphical_abstract.py | Graphical abstract |
| GPU experiments | experiments/ | Recovered original training and control code; see data and environment requirements |

The primary results are Prithvi's 0–1 km to >10 km mean transfer AUC increase (0.704 to 0.936) and the raw versus elevation-balanced beyond/within-2 km gap (0.148 to 0.069). The replay checks run-level scores, 96 model-direction profiles, 800 interval records and the aggregate figure data. It uses archived georeferenced-map renderings for the map panels, and cannot produce new maps at different projections or resolutions without the underlying rasters and predictions. Some earlier benchmark or supplementary tables are archived summaries rather than reconstructed from individual predictions.

## Recompute the headline results from individual test predictions

The authors retain the original compact test exports. They are not bundled into this public-release candidate. The separate author-only ISPRS_Replay_Inputs_PRIVATE.zip unpacks directly to an inputs/ directory; keep it outside the repository. Obtain the three exports from the corresponding author, check the SHA-256 values in analysis/distance/input_archives.sha256, and follow analysis/distance/README.txt. Use the structure below.

```text
inputs/
  bench_cache/
  results_bench/
  elevations/
  ISPRS_Cells.npz
```

Then run

```bash
python reproduce.py --inputs /path/to/inputs
```

This regenerates all fourteen distance analysis outputs, including elevation-balanced estimates and bootstrap intervals, and compares them to the archived tables. It needs no model weights or GPU. Other experiments retain their archived aggregate/run-level outputs here.

## Typeset the manuscript

The matching author-only LaTeX archive is ISPRS_Reference_Sampling_Authors_Sources.zip. It also supplies the original paper-ready figure PDFs. Keep the manuscript source archive separate if the authors have not approved posting the paper publicly. XeLaTeX, the fonts and TeX packages used in the source archive are required.

```bash
python build_manuscript.py /path/to/ISPRS_Reference_Sampling_Authors_Sources.zip manuscript
```

Use a fresh output folder; add --regenerated-figures after the figure replay if desired. This compiles the main and supplementary TeX documents. It does not regenerate the editable Word file or the PDF's additional navigation postprocessing. The archived manuscript includes formatted tables whose source values were checked separately; the tables are not all generated from scratch by this script.

## Original training code and release preparation

The recovered experiments/ modules cover the original classification benchmark, frozen splits, original controls, map inference, adaptation, factorial, capacity-matched and historical experiments. The recovered data_preparation/ modules include the V4 annual Earth Engine exporter, terrain and label preparation, and permanent-water exporter. Run python verify_sources.py with the replay environment to check the source inventory and all ten original production fingerprints without executing any experiment. Run python inspect_training_environment.py on the original R740 to obtain a read-only inventory of the installed training packages and available input files.

See [the training guide](experiments/README.md) and [data preparation](data_preparation/README.md) for exact prerequisites and remaining gaps in original raw-data acquisition and assembly. The Python training environment and portable CPU replay environment are separate. Keep dated training environment metadata, original split data, validated rasters, source scalers, prediction arrays and selected checkpoints in private revision storage.

The GitHub candidate is ready for author review. No public repository, license or DOI has been created. Review redistribution rights for all inputs and original scripts before changing visibility. Keep downloaded datasets, weights, caches, results trees, credentials, unrelated studies and old V1–V3 scripts outside Git. The source archive inventories are in provenance/. The recorded code assumes the original server layout and should not be launched against existing runs without reviewing its output behavior.

Create an empty private repository named landsat-flood-transferability in the corresponding author's GitHub account (or agreed owner account). Extract this archive as a separate project directory. Review files before the initial commit; see GITHUB_SETUP.md for commands. Once an accessible release exists, update the paper's code availability statement with the actual URL.

Natural Earth boundaries are provided for the figure replay. No license for third-party inputs is granted by this package. Confirm the license with the authors before public release.
