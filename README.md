# Reference sampling and flood susceptibility transfer

Replication code for the manuscript *How reference sampling shapes transferability estimates for Landsat-based flood susceptibility models: evidence from four Nigerian landscapes*.

Richard Joshua Akeredolu, Homa Bahmani, Ao Yibin and Ologun Sodiq Babatunde

## 1. Quick start

The CPU workflow verifies the reported distance-bin and elevation-balanced results, recalculates model contrasts and spatial diagnostics, checks calibration summaries, and generates all 20 paper figures. No GPU, Google Earth Engine account or model checkpoint is required for this workflow.

Install [Git](https://git-scm.com/) and [Conda](https://docs.conda.io/) or use an existing Python 3.12 environment. Run the following commands in a terminal (Anaconda Prompt on Windows).

```bash
git clone https://github.com/richardakere/landsat-flood-transferability.git
cd landsat-flood-transferability
conda create -n landsat-replay python=3.12 -y
conda activate landsat-replay
python -m pip install -r requirements.txt
python verify_sources.py
python reproduce.py --figures
```

If only the numerical checks are needed, run `python reproduce.py`.

## 2. Results and output files

| Output | Location |
| --- | --- |
| Recalculated model contrasts and sensitivity tables | `outputs/` |
| Spatial and environmental diagnostics | `outputs/spatial/` |
| Publication figures (PDF) | `figures/figures/` |
| Figure images (300 dpi PNG) | `figures/png_300dpi/` |
| Captioned figure gallery | `figures/gallery.pdf` |
| Graphical abstract | `figures/Graphical_Abstract.pdf` and `figures/Graphical_Abstract.png` |

Successful numerical replay prints `Replay passed`. Figure generation produces 20 PDF plates and 20 PNG exports. Install the Liberation Sans font for the closest visual match.

The checks use the original archived run-level scores and summaries, including distance profiles for 96 model–direction combinations and 800 uncertainty interval records. Existing map panels use archived rendered map inputs. Regenerating spatial predictions or changing the map resolution requires the underlying rasters and model outputs.

## 3. Recompute distance analyses from individual predictions

To regenerate the distance-bin AUCs, elevation-balanced comparisons and spatial bootstrap intervals from individual predictions, obtain the original test exports from the corresponding author. Arrange the files as follows.

```text
inputs/
├── bench_cache/
├── results_bench/
├── elevations/
└── ISPRS_Cells.npz
```

Run from the repository root.

```bash
python reproduce.py --inputs ./inputs
```

This regenerates all 14 distance-analysis CSV tables in `outputs/distance_recomputed/` and compares them with the archived results. To repeat the computation, specify a fresh output directory using `--distance-output`. The input file definitions, array ordering and checksums are documented in [the distance analysis guide](analysis/distance/README.txt).

## 4. Data preparation and model training

The study uses annual Landsat Collection 2 surface reflectance, CHIRPS rainfall, Copernicus DEM terrain and Global Flood Database labels across Anambra, Borno, Kogi and Sokoto, Nigeria. Researchers acquiring new satellite inputs must use their own Earth Engine account and export the study data to the required grid and file layout.

The [data preparation guide](data_preparation/README.md) describes the original Earth Engine export code, terrain preparation, label alignment, patch indices and remaining raw-data acquisition requirements. The [training guide](experiments/README.md) provides entry points for benchmarking, model adaptation, matched-capacity comparisons, pretraining and scaling controls, spatial and temporal diagnostics, and susceptibility mapping.

The original model fits used two NVIDIA Tesla P40 GPUs and a separate Python 3.9 environment (PyTorch 2.1.2 with CUDA 12.1). Training requires the original prepared rasters, split indices, model assets and selected historical outputs. Some original DEM/GFD and sensor-pairing export procedures and the exact 12+4-band assembly routine require the study inputs or additional documentation from the authors. Some training scripts assume the original project path; the CPU replay is portable.

## 5. Repository structure

| Directory | Contents |
| --- | --- |
| `analysis/` | Statistical replay, distance scoring, elevation balancing and uncertainty analysis |
| `data/` | Archived experimental scores and spatial summaries |
| `data_preparation/` | Earth Engine code and original geospatial preparation scripts |
| `experiments/` | Original benchmark, training, inference and sensitivity scripts |
| `figures/` | Plotting scripts and figure inputs |
| `provenance/` | Original source inventory and SHA-256 fingerprints |

## 6. Citation and data access

If you use this repository, please cite the associated study and acknowledge the authors listed in [CITATION.cff](CITATION.cff). For access to the original test predictions, prepared rasters, split metadata and model outputs, contact the corresponding author. Consult the original data and model providers for their applicable terms of use.

