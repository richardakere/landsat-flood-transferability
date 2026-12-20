#!/usr/bin/env python3
"""
Complete V4 five-year temporal-density ablation audit.

Checks:
  1. All four zones and five seeds completed.
  2. All 20 checkpoints load into the V4 CNN-LSTM.
  3. Five-year protocol and scaler are correct.
  4. Predictions match the original V4 geographic test centers.
  5. Prediction labels, coordinates and probabilities are valid.
  6. AUC, AP and F1 are independently recomputed.
  7. Stored metrics agree with recomputed metrics.
  8. Per-zone mean and sample SD are reported.
  9. If matching frozen 25-year predictions are found,
     calculate paired, seed-matched differences.

No models are trained. Frozen artifacts are never modified.
"""

import csv
import json
import re
from pathlib import Path

import numpy as np
import torch

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
)

from train_static_transfer_v4 import (
    CNNLSTM,
    load_rows,
)


ROOT = Path("/data/workzone/akere/Project")

FIVE = ROOT / "results_annual_ablation_v4_5y"

FROZEN = (
    ROOT
    / "frozen_results_v4"
    / "static_transfer"
)

AUDIT = ROOT / "results_annual_ablation_v4_audit"

ZONES = [
    "Kogi",
    "Anambra",
    "Sokoto",
    "Borno",
]

SEEDS = [
    42,
    123,
    456,
    789,
    2024,
]

YEARS_5 = [
    2000,
    2006,
    2012,
    2018,
    2024,
]

EXPECTED_PARAMETERS = 163873

TOLERANCE = 1e-5


def save_json(path, obj):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open("w") as f:
        json.dump(
            obj,
            f,
            indent=2,
            allow_nan=False,
        )


def calculate_metrics(y, p):
    y = np.asarray(
        y,
        dtype=np.uint8,
    ).reshape(-1)

    p = np.asarray(
        p,
        dtype=np.float64,
    ).reshape(-1)

    if len(y) != len(p):
        raise AssertionError(
            "Prediction and label lengths differ."
        )

    if len(np.unique(y)) != 2:
        raise AssertionError(
            "Both test classes must be present."
        )

    if not np.isfinite(p).all():
        raise AssertionError(
            "Predictions contain NaN or infinity."
        )

    if np.any((p < 0) | (p > 1)):
        raise AssertionError(
            "Predictions outside [0,1]."
        )

    return {
        "auc": float(
            roc_auc_score(y, p)
        ),
        "ap": float(
            average_precision_score(y, p)
        ),
        "f1_at_0p5": float(
            f1_score(
                y,
                p >= 0.5,
                zero_division=0,
            )
        ),
    }


def verify_checkpoint(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    try:
        state = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        state = torch.load(
            path,
            map_location="cpu",
        )

    model = CNNLSTM()

    model.load_state_dict(
        state,
        strict=True,
    )

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    if parameters != EXPECTED_PARAMETERS:
        raise AssertionError(
            f"Unexpected parameter count: {parameters}"
        )

    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all():
            raise AssertionError(
                f"Non-finite parameter: {name}"
            )

    del model, state

    return parameters


def verify_scaler(zone, folder):
    path = folder / "scaler_5year.json"

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open() as f:
        scaler = json.load(f)

    if scaler["source"] != zone:
        raise AssertionError(
            f"{zone}: scaler source mismatch."
        )

    if scaler["years"] != YEARS_5:
        raise AssertionError(
            f"{zone}: scaler year mismatch."
        )

    if scaler["fit_split"] != "static_v4_train_only":
        raise AssertionError(
            f"{zone}: scaler not marked TRAIN-only."
        )

    mean = np.asarray(
        scaler["mean"],
        dtype=np.float64,
    )

    std = np.asarray(
        scaler["std"],
        dtype=np.float64,
    )

    if mean.shape != (16,):
        raise AssertionError(
            f"{zone}: invalid scaler mean."
        )

    if std.shape != (16,):
        raise AssertionError(
            f"{zone}: invalid scaler std."
        )

    if not np.isfinite(mean).all():
        raise AssertionError(
            f"{zone}: non-finite scaler mean."
        )

    if not np.isfinite(std).all():
        raise AssertionError(
            f"{zone}: non-finite scaler std."
        )

    if np.any(std <= 0):
        raise AssertionError(
            f"{zone}: non-positive standard deviation."
        )

    return scaler


def expected_test_arrays(zone):
    rows = load_rows(
        zone,
        "test",
    )

    if not rows:
        raise AssertionError(
            f"{zone}: empty V4 test metadata."
        )

    result = {
        "y": np.asarray(
            [int(r["label"]) for r in rows],
            dtype=np.uint8,
        ),
        "row": np.asarray(
            [int(r["row"]) for r in rows],
            dtype=np.int64,
        ),
        "col": np.asarray(
            [int(r["col"]) for r in rows],
            dtype=np.int64,
        ),
        "block": np.asarray(
            [int(r["block"]) for r in rows],
            dtype=np.int64,
        ),
    }

    if set(np.unique(result["y"])) != {0, 1}:
        raise AssertionError(
            f"{zone}: test labels are not binary."
        )

    coordinates = list(
        zip(
            result["row"].tolist(),
            result["col"].tolist(),
        )
    )

    if len(coordinates) != len(set(coordinates)):
        raise AssertionError(
            f"{zone}: duplicate test centers."
        )

    return result


def load_verified_predictions(path, expected):
    if not path.is_file():
        raise FileNotFoundError(path)

    with np.load(
        path,
        allow_pickle=False,
    ) as data:

        required = {
            "y",
            "p",
            "row",
            "col",
            "block",
        }

        missing = required - set(data.files)

        if missing:
            raise AssertionError(
                f"{path}: missing arrays {sorted(missing)}"
            )

        for field in (
            "y",
            "row",
            "col",
            "block",
        ):
            actual = np.asarray(
                data[field]
            ).reshape(-1)

            if not np.array_equal(
                actual,
                expected[field],
            ):
                raise AssertionError(
                    f"{path}: {field} does not match "
                    "the original V4 test metadata."
                )

        p = np.asarray(
            data["p"],
            dtype=np.float64,
        ).reshape(-1)

    if len(p) != len(expected["y"]):
        raise AssertionError(
            f"{path}: prediction count mismatch."
        )

    metrics = calculate_metrics(
        expected["y"],
        p,
    )

    return p, metrics


def validate_stored_metrics(
    zone,
    seed,
    stored,
    recomputed,
):
    for key, actual in recomputed.items():

        if key not in stored:
            raise AssertionError(
                f"{zone} seed={seed}: "
                f"missing recorded metric {key}"
            )

        recorded = float(
            stored[key]
        )

        if not np.isfinite(recorded):
            raise AssertionError(
                f"{zone} seed={seed}: "
                f"non-finite recorded {key}"
            )

        error = abs(
            recorded - actual
        )

        if error > TOLERANCE:
            raise AssertionError(
                f"{zone} seed={seed}: "
                f"{key} mismatch; "
                f"recorded={recorded:.8f}, "
                f"recomputed={actual:.8f}"
            )


def mean_sd(values):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    return {
        "mean": float(
            values.mean()
        ),
        "sd": float(
            values.std(ddof=1)
        ),
        "n": int(
            values.size
        ),
    }


def write_csv(path, rows, fields):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()

        writer.writerows(rows)


def find_25year_predictions(zone, seed):
    """
    Only accept explicit, unambiguous filenames.

    Do not guess which target-zone predictions
    correspond to the within-zone evaluation.
    """

    folder = FROZEN / zone

    candidates = [
        folder / f"pred_seed{seed}.npz",
        folder / f"test_pred_seed{seed}.npz",
        folder / f"predictions_seed{seed}.npz",
        folder / f"pred_{zone}_seed{seed}.npz",
        folder / f"test_predictions_seed{seed}.npz",
    ]

    found = [
        p for p in candidates
        if p.is_file()
    ]

    if len(found) == 1:
        return found[0]

    return None


def main():
    AUDIT.mkdir(
        parents=True,
        exist_ok=True,
    )

    model = CNNLSTM()

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    del model

    assert parameter_count == EXPECTED_PARAMETERS

    print("=" * 100)
    print("V4 FIVE-YEAR ABLATION: FINAL AUDIT")
    print("=" * 100)

    print("Zones :", ZONES)
    print("Seeds :", SEEDS)
    print("Years :", YEARS_5)
    print("Params:", parameter_count)

    all_records = []
    zone_summaries = {}

    paired_records = []
    missing_baselines = []

    total_checkpoints = 0
    total_predictions = 0

    for zone in ZONES:

        print()
        print("=" * 100)
        print("ZONE:", zone)
        print("=" * 100)

        folder = FIVE / zone

        result_path = (
            folder / "results.json"
        )

        if not result_path.is_file():
            raise FileNotFoundError(
                result_path
            )

        with result_path.open() as f:
            result = json.load(f)

        if result["source"] != zone:
            raise AssertionError(
                f"{zone}: result source mismatch."
            )

        if result["years"] != YEARS_5:
            raise AssertionError(
                f"{zone}: result years mismatch."
            )

        if result["smoke"] is not False:
            raise AssertionError(
                f"{zone}: smoke result in publication folder."
            )

        if set(result["seeds"]) != set(
            map(str, SEEDS)
        ):
            raise AssertionError(
                f"{zone}: incomplete five-seed result."
            )

        verify_scaler(
            zone,
            folder,
        )

        expected = expected_test_arrays(
            zone
        )

        n_test = len(
            expected["y"]
        )

        n_positive = int(
            expected["y"].sum()
        )

        n_negative = (
            n_test - n_positive
        )

        print(
            f"Test: {n_test:,} patches; "
            f"{n_positive:,} positive; "
            f"{n_negative:,} negative"
        )

        zone_records = []

        for seed in SEEDS:

            key = str(seed)

            checkpoint = (
                folder
                / f"model_seed{seed}.pt"
            )

            predictions = (
                folder
                / f"pred_seed{seed}.npz"
            )

            verify_checkpoint(
                checkpoint
            )

            total_checkpoints += 1

            _, metrics = load_verified_predictions(
                predictions,
                expected,
            )

            total_predictions += 1

            stored = result["seeds"][key]

            validate_stored_metrics(
                zone,
                seed,
                stored["test"],
                metrics,
            )

            record = {
                "zone": zone,
                "seed": seed,
                "years": 5,
                "n_test": n_test,
                "n_positive": n_positive,
                "n_negative": n_negative,
                **metrics,
            }

            all_records.append(
                record
            )

            zone_records.append(
                record
            )

            print(
                f"PASS seed={seed:4d}  "
                f"AUC={metrics['auc']:.4f}  "
                f"AP={metrics['ap']:.4f}  "
                f"F1@0.5={metrics['f1_at_0p5']:.4f}"
            )

            # Optional frozen 25-year prediction audit.
            # Only compare if an unambiguous prediction
            # file is present for this exact zone and seed.

            baseline_path = (
                find_25year_predictions(
                    zone,
                    seed,
                )
            )

            if baseline_path is None:
                missing_baselines.append(
                    {
                        "zone": zone,
                        "seed": seed,
                    }
                )

                continue

            _, baseline = load_verified_predictions(
                baseline_path,
                expected,
            )

            paired_records.append(
                {
                    "zone": zone,
                    "seed": seed,
                    "auc_5y": metrics["auc"],
                    "auc_25y": baseline["auc"],
                    "delta_auc_5y_minus_25y": (
                        metrics["auc"]
                        - baseline["auc"]
                    ),
                    "ap_5y": metrics["ap"],
                    "ap_25y": baseline["ap"],
                    "delta_ap_5y_minus_25y": (
                        metrics["ap"]
                        - baseline["ap"]
                    ),
                    "f1_5y": metrics["f1_at_0p5"],
                    "f1_25y": baseline["f1_at_0p5"],
                    "delta_f1_5y_minus_25y": (
                        metrics["f1_at_0p5"]
                        - baseline["f1_at_0p5"]
                    ),
                }
            )

        summary = {
            "zone": zone,
            "seeds": len(zone_records),
            "n_test": n_test,
            "n_positive": n_positive,
            "n_negative": n_negative,
        }

        for metric in (
            "auc",
            "ap",
            "f1_at_0p5",
        ):
            summary[metric] = mean_sd(
                [
                    r[metric]
                    for r in zone_records
                ]
            )

        zone_summaries[zone] = summary

        print()
        print(
            "FIVE-YEAR MEAN ± SD"
        )

        for metric in (
            "auc",
            "ap",
            "f1_at_0p5",
        ):
            s = summary[metric]

            print(
                f"  {metric:12s}: "
                f"{s['mean']:.4f}"
                f" ± {s['sd']:.4f}"
            )

    if total_checkpoints != 20:
        raise AssertionError(
            "Expected 20 complete checkpoints."
        )

    if total_predictions != 20:
        raise AssertionError(
            "Expected 20 prediction archives."
        )

    fields = [
        "zone",
        "seed",
        "years",
        "n_test",
        "n_positive",
        "n_negative",
        "auc",
        "ap",
        "f1_at_0p5",
    ]

    write_csv(
        AUDIT / "five_year_per_seed_v4.csv",
        all_records,
        fields,
    )

    save_json(
        AUDIT / "five_year_summary_v4.json",
        {
            "experiment": (
                "V4 temporal sampling density"
            ),
            "five_year_condition": YEARS_5,
            "baseline_condition": list(
                range(2000, 2025)
            ),
            "zones": ZONES,
            "seeds": SEEDS,
            "checkpoint_count": total_checkpoints,
            "prediction_count": total_predictions,
            "zone_summaries": zone_summaries,
        },
    )

    print()
    print("=" * 100)
    print("25-YEAR BASELINE MATCHING")
    print("=" * 100)

    if len(paired_records) == 20:

        print(
            "All 20 frozen 25-year prediction "
            "archives matched."
        )

        fields = list(
            paired_records[0].keys()
        )

        write_csv(
            AUDIT / "paired_5y_vs_25y_v4.csv",
            paired_records,
            fields,
        )

        comparison = {}

        for zone in ZONES:

            matching = [
                r for r in paired_records
                if r["zone"] == zone
            ]

            comparison[zone] = {}

            for metric in (
                "auc",
                "ap",
                "f1",
            ):
                values = [
                    r[
                        f"delta_{metric}_5y_minus_25y"
                    ]
                    for r in matching
                ]

                comparison[zone][metric] = (
                    mean_sd(values)
                )

                s = comparison[zone][metric]

                print(
                    f"{zone:9s} "
                    f"Δ{metric.upper():3s}: "
                    f"{s['mean']:+.4f}"
                    f" ± {s['sd']:.4f}"
                )

        save_json(
            AUDIT / "paired_5y_vs_25y_summary_v4.json",
            comparison,
        )

    else:

        print(
            f"Found {len(paired_records)}/20 "
            "unambiguous frozen prediction archives."
        )

        print(
            "Five-year audit remains complete. "
            "Paired comparison is deferred until "
            "the 25-year prediction filenames "
            "are confirmed."
        )

        save_json(
            AUDIT / "baseline_files_to_resolve.json",
            missing_baselines,
        )

    print()
    print("=" * 100)
    print("FINAL AUDIT RESULT")
    print("=" * 100)

    print(
        f"Verified checkpoints : {total_checkpoints}/20"
    )

    print(
        f"Verified predictions : {total_predictions}/20"
    )

    print(
        "Five-year results   : PASS"
    )

    print(
        "Paired 25-year files : "
        f"{len(paired_records)}/20"
    )

    print(
        "Audit output        :", AUDIT
    )

    print(
        "\nFINAL RESULT: "
        "ALL 20 FIVE-YEAR MODELS VERIFIED"
    )


if __name__ == "__main__":
    main()
