import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
)

from train_static_transfer_v4 import load_rows

ROOT = Path("/data/workzone/akere/Project")

FIVE = ROOT / "results_annual_ablation_v4_5y"
FROZEN = ROOT / "frozen_results_v4/static_transfer"
OUT = ROOT / "results_annual_ablation_v4_audit"

ZONES = ["Kogi", "Anambra", "Sokoto", "Borno"]
SEEDS = [42, 123, 456, 789, 2024]

OUT.mkdir(parents=True, exist_ok=True)


def metrics(y, p):
    return {
        "auc": roc_auc_score(y, p),
        "ap": average_precision_score(y, p),
        "f1": f1_score(y, p >= 0.5, zero_division=0),
    }


def read_predictions(path, expected_y):
    if not path.is_file():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as data:
        y = np.asarray(data["y"]).reshape(-1)
        p = np.asarray(data["p"]).reshape(-1)

    if not np.array_equal(y, expected_y):
        raise RuntimeError(
            f"TEST LABEL ORDER MISMATCH: {path}"
        )

    if len(p) != len(expected_y):
        raise RuntimeError(
            f"TEST LENGTH MISMATCH: {path}"
        )

    if not np.isfinite(p).all():
        raise RuntimeError(
            f"NON-FINITE PREDICTIONS: {path}"
        )

    if np.any((p < 0) | (p > 1)):
        raise RuntimeError(
            f"INVALID PROBABILITIES: {path}"
        )

    return metrics(y, p)


records = []

print("\nFINAL V4 TEMPORAL-DENSITY COMPARISON")
print("Difference = five-year minus 25-year")
print("=" * 75)

for zone in ZONES:
    test_rows = load_rows(zone, "test")

    expected_y = np.asarray(
        [int(r["label"]) for r in test_rows]
    )

    zone_records = []

    for seed in SEEDS:
        p5 = (
            FIVE / zone /
            f"pred_seed{seed}.npz"
        )

        p25 = (
            FROZEN / zone /
            f"pred_{zone}_to_{zone}_seed{seed}.npz"
        )

        m5 = read_predictions(p5, expected_y)
        m25 = read_predictions(p25, expected_y)

        record = {
            "zone": zone,
            "seed": seed,
            "n_test": len(expected_y),
        }

        for metric in ["auc", "ap", "f1"]:
            record[f"{metric}_5y"] = m5[metric]
            record[f"{metric}_25y"] = m25[metric]
            record[f"delta_{metric}"] = (
                m5[metric] - m25[metric]
            )

        records.append(record)
        zone_records.append(record)

    print(f"\n{zone} — {len(test_rows)} test patches")

    for metric in ["auc", "ap", "f1"]:
        v5 = np.array([
            r[f"{metric}_5y"]
            for r in zone_records
        ])

        v25 = np.array([
            r[f"{metric}_25y"]
            for r in zone_records
        ])

        delta = v5 - v25

        print(
            f"  {metric.upper():3s} "
            f"5y={v5.mean():.4f} "
            f"25y={v25.mean():.4f} "
            f"delta={delta.mean():+.4f}"
            f" ± {delta.std(ddof=1):.4f}"
        )


assert len(records) == 20

output = OUT / "paired_5y_vs_25y_v4.csv"

with output.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(records[0].keys()),
    )
    writer.writeheader()
    writer.writerows(records)

print("\n" + "=" * 75)
print("PASS: 20/20 paired comparisons completed")
print("SAVED:", output)
print("NO RETRAINING REQUIRED")
