# Original training and control scripts

All ten production source fingerprints recorded by the original GPU launchers match. The supplied server exports also recover the supporting baseline, preprocessing, adaptation, impact, map-inference and sensitivity scripts. The repo retains original script bytes. Run python verify_sources.py from the root (Python 3.12) to check them.

These scripts assume the original Linux directory /data/workzone/akere/Project, and several generate outputs immediately when run. Do not execute them against existing completed runs merely to validate a repository. For full retraining, restore the recorded data and model assets into an isolated training workspace with the original path layout, or adapt and validate a separate copy of the source. Changing source in place could violate the launchers' recorded source fingerprints. The portable CPU replay works from any location.

| Study stage | Original scripts |
|---|---|
| GFD labels, geographic and temporal splits | align_labels_v4.py, make_patch_metadata_v4.py, build_temporal_crossfit_index_v4.py, audit_labels_v4.py, audit_selected_patch_missingness_v4.py |
| Patch caching and benchmark | bench_cache.py, bench_common.py, bench_train.py, bench_trees.py, bench_prithvi.py, bench_leaderboard.py, bench_tiebreak.py |
| Baseline static and temporal transfer | train_static_transfer_v4.py, train_temporal_crossfit_v4.py, train_annual_ablation_v4.py, prithvi_temporal.py, summarizers and ablation audits |
| Controls and negative sampling | rev_common.py, review2.py, a0_overlap_reeval.py, a3_label_free_controls.py, a4_hard_negatives_and_distance.py, a4b_hard_negatives_a3.py, a7_input_groups.py, a7_make_hand.py, a8_tree_baselines.py, jag_phase2.py, jag_v4_audit.py |
| Scaling and sensor perturbations | scaling_runs.py, prithvi_variants.py, jag_phase3.py |
| Few-shot adaptation | train_fewshot_v4.py, prithvi_fewshot.py, a6_scratch_baseline.py, summarize_fewshot_v4.py |
| Map inference and impact association | build_impact_susceptibility_v4.py, akere_external_impact_v4.py, prithvi_maps_iom.py, fig_maps_gpu.py, export_fig_data.py, audit_vuln_layers.py and original cartographic scripts |
| Factorial and matched-capacity experiments | rse_p40.py, rse_arch.py, rse_followup.py, rse_cpu.py |
| Distance profiles and elevation adjustment | isprs_bins.py; portable CPU scorer and spatial bootstrap in ../analysis/distance |

The commands below identify benchmark entry points and the original options. They are not a one-click retraining pipeline. Ensure the required input data, labels, split rows and historical fits exist. Consult the original scripts' docstrings, main arguments and recorded score tables.

    python bench_cache.py
    python bench_trees.py
    python bench_train.py --model cnnlstm
    python bench_train.py --model cnntae
    python bench_train.py --model resnet
    python bench_prithvi.py --mode probe
    python bench_prithvi.py --mode probe --aux
    python bench_prithvi.py --mode finetune --aux

    python rse_p40.py plan
    python rse_arch.py plan
    python rse_followup.py plan

The launchers' historical-cell dependencies must be restored or generated first. Reference the archived score exports for the actual learning rates, windows and source-validation selection. Use seed identifiers 42, 123, 456, 789 and 2024 for the five-seed experiments; some earlier controls use three paired seeds. The CPU diagnostics follow the factorial and architecture jobs. No GPU experiment was rerun during preparation of this repository.

## Model assets and environment

Original training environment: Python 3.9, PyTorch 2.1.2+cu121, NumPy 1.26.4, scikit-learn 1.6.1, two Tesla P40 GPUs. Additional dependencies are documented in requirements-training.txt. Unpinned packages require the final environment inventory from the original server. Run python inspect_training_environment.py from the repository root on the R740 (read-only) to obtain the package versions and availability counts. The root requirements.txt at the repository root is for portable CPU replay.

Prithvi is obtained from Hugging Face model identifier ibm-nasa-geospatial/Prithvi-EO-2.0-300M. The recorded production run printed these original SHA-256 hashes:

- prithvi_mae.py — 9cee9a8cb17c3859d6365a7e58f723e0f4c08e3e29aa4b8e6523506db70321da
- Prithvi_EO_V2_300M.pt — faab2c8b776f0723f93431747603a7ec586a54fc45473613b4322c29752486e7

Use original cached bytes if possible; check hashes before loading. The original code generates its compatibility module in the cache. This repository does not redistribute that third-party source or weights.

## Reproducibility boundary

This source inventory covers the identified study training and evaluation code from the server exports. End-to-end retrieval from satellite products and reproducing every archived ancillary input still requires original raster exports/assembly and sensor pairing details documented in ../data_preparation/README.md, plus original processed data and selected model assets. The portable CPU replay verifies key figures, summaries and contrasts and the headline patch-level distance analysis independently of those large inputs.
