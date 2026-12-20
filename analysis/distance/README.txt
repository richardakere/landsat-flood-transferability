Supplementary Software 1
How reference sampling shapes transferability estimates for Landsat-based flood susceptibility models: evidence from four Nigerian landscapes

This package provides the CPU scoring, elevation balancing and uncertainty analyses for Figure 5 and Tables S30–S37. It includes all 14 aggregate or run-level CSV outputs, the original within-zone benchmarks, independent checks. It does not include model training, individual scores, test labels or site coordinates. No GPU or model weights are needed.

CHECK THE REPORTED RESULTS WITH THE INCLUDED FILES

From this folder in a Python 3.12 environment, run

    python -m pip install -r requirements.txt
    python verify_tables.py
    python distance_figure.py

The first script reconstructs distance-bin means from the 480 transfer runs and checks the main comparisons, counts, reference profiles and interval records. The second writes Figure_05_rebuilt.pdf using the supplied tables. The manuscript plate is in the authors' separate source archive. Font availability can affect spacing. The archived panels A and B use the rounded means in F04_benchmark.csv. Panel C uses the unrounded means and spatial intervals. All three panels refer to the eight original benchmark models.

RECOMPUTE THE ESTIMATES WITH THE ORIGINAL TEST EXPORTS

For access to the study-specific patch inputs, contact the corresponding author. The source data and the patch files are distinct. The test exports use the original order within each target. Unpack ISPRS_Bin_Inputs.zip into inputs, unpack ISPRS_Elevations.zip into inputs/elevations and place ISPRS_Cells.npz inside inputs. Expected layout

    inputs/bench_cache/{target}_test_y.npy
    inputs/bench_cache/{target}_test_dist_km.npy
    inputs/results_bench/{model_folder}/{source}/pred_test_{source}_to_{target}_seed{seed}.npz
    inputs/elevations/{target}.npy
    inputs/ISPRS_Cells.npz

The per-target vectors contain binary labels, projected center distances in kilometres and patch elevations in metres. Each prediction file has arrays y and p. The cells file has one matrix per target, with columns for parent block, row distance and column distance in metres from the upper left raster corner. Each center equals its zero-based pixel index plus 0.5 multiplied by 30 m. The row order must be identical across the arrays. The lists of sources, targets, seeds and eight model folders are in rescore.py. Compact elevation vectors average valid pixel elevations by year, then average the available yearly values within a patch.

Use a fresh output directory. The first command refuses to replace an existing directory.

    python run_analysis.py inputs reproduced
    python verify_tables.py reproduced
    python check_bins.py inputs reproduced
    python check_matched.py inputs reproduced
    python check_intervals.py inputs reproduced

The within-zone check also uses 160 same-source prediction files. The original label and distance checksums, historical group means and available run hashes are in reference.json. spatial_audit.csv provides the audited test row hashes. These checks are specific to the study. Label agreement cannot by itself detect swaps of two patches with the same class. For use with other data, adapt the input layer and its independent validation checks.

HOW TO READ THE FILES

sample_support.csv and positive_centers.csv document the sample counts and the positive centers intersecting mapped inundation. In each target, all positives are retained and negatives are grouped into [0,1], (1,2], (2,5], (5,10] and (10,infinity) km. The first two bins form the nearby subset. A zero center distance is not the positive-label rule.

by_seed.csv, by_direction.csv, by_target.csv and means.csv report the scores at successive levels of aggregation. Each AUC gives ties half credit. We average five seeds per direction and then twelve directions equally. For a target, the three incoming directions have equal weight. Full-test AUC is reconstructed with the negative counts within each transfer. The overall mean is not a pooled pairwise AUC across targets. contrasts.csv and sensitivity.csv give model contrasts and omission results. file_checks.csv records prediction digests and audit outcomes.

elevation_support.csv, elevation_by_direction.csv, elevation_by_target.csv and elevation_means.csv compare the disjoint groups within and beyond 2 km. For each target, both groups receive identical elevation-band masses proportional to the smaller count in each band. The main width is 10 m. The sensitivity widths are 5 and 20 m. Shared support varies by width. This descriptive adjustment leaves potential differences in other environmental variables.

intervals.csv contains 800 interval estimates covering the eight models, five bins, four targets plus their mean, and four resampling methods. uncertainty.py resamples occupied cells within the original test blocks for each target and bin, or patches separately by class. It shares draws across sources, seeds and models. The primary resampling unit is the 5 km cell. Additional checks use 10 km cells, 20 km cells and patches. All intervals are pointwise percentiles from 2,000 draws. They condition on the test landscapes and fitted models. Every draw retained both classes in this dataset. The program suppresses intervals with fewer than five occupied units of either class or fewer than 95% valid draws. Intervals do not quantify uncertainty across new regions.

VERIFICATION

A fresh run from the three test exports reproduced all 14 CSV files exactly. Independent ROC calculations checked 3,840 unweighted and 2,880 weighted AUC values. For fine-tuned Prithvi within 1 km, check_intervals.py also reconstructed all four 5 km spatial intervals and the overall one using explicitly repeated observations. No raw test inputs are redistributed in this archive.
