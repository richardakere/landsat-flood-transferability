#!/usr/bin/env python3
"""
V4 annual-density ablation.

5 annual observations:
    2000, 2006, 2012, 2018, 2024

Compare against the existing frozen 25-year V4 models.

Identical:
    16 bands
    CNN-LSTM architecture
    geographic train/val/test centers
    five seeds
    optimizer and stopping protocol

Normalization:
    fitted from the five selected years in TRAIN only.
    No validation/test normalization statistics.

Outputs are completely separate from frozen V4 results.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import train_static_transfer_v4 as base


ROOT = Path("/data/workzone/akere/Project")

YEARS_5 = [
    2000,
    2006,
    2012,
    2018,
    2024,
]

SEEDS_5 = [
    42,
    123,
    456,
    789,
    2024,
]

ZONES = [
    "Kogi",
    "Anambra",
    "Sokoto",
    "Borno",
]


def arguments():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--source",
        required=True,
        choices=ZONES,
    )

    p.add_argument(
        "--seeds",
        default="42,123,456,789,2024",
    )

    p.add_argument(
        "--epochs",
        type=int,
        default=150,
    )

    p.add_argument(
        "--patience",
        type=int,
        default=20,
    )

    p.add_argument(
        "--batch",
        type=int,
        default=32,
    )

    p.add_argument(
        "--device",
        default="cuda",
    )

    p.add_argument(
        "--smoke",
        action="store_true",
        help="Small two-class pipeline test, not a paper result",
    )

    return p.parse_args()


def balanced_subset(rows, n_each):
    positive = [
        r for r in rows
        if int(r["label"]) == 1
    ]

    negative = [
        r for r in rows
        if int(r["label"]) == 0
    ]

    if (
        len(positive) < n_each
        or len(negative) < n_each
    ):
        raise RuntimeError(
            "Insufficient examples for smoke subset: "
            f"positive={len(positive)}, "
            f"negative={len(negative)}, "
            f"requested={n_each}"
        )

    return (
        positive[:n_each]
        + negative[:n_each]
    )


def save_json(path, data):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open("w") as f:
        json.dump(
            data,
            f,
            indent=2,
        )


def main():
    args = arguments()

    if (
        args.device.startswith("cuda")
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA requested but unavailable."
        )

    device = torch.device(
        args.device
    )

    seeds = [
        int(s)
        for s in args.seeds.split(",")
        if s.strip()
    ]

    if not seeds:
        raise RuntimeError(
            "No seeds supplied."
        )

    if len(seeds) != len(set(seeds)):
        raise RuntimeError(
            "Duplicate seeds."
        )

    # V4's raster reader and cache functions obtain their
    # year inventory from the training module.
    #
    # Change the year list BEFORE constructing readers.
    # This change is local to this Python process.
    base.YEARS = YEARS_5.copy()

    if hasattr(base, "N_YEARS"):
        base.N_YEARS = len(YEARS_5)

    assert base.N_BANDS == 16
    assert base.PATCH == 32
    assert base.YEARS == YEARS_5

    frozen_dir = (
        ROOT
        / "frozen_results_v4"
        / "static_transfer"
        / args.source
    )

    for seed in seeds:
        frozen_checkpoint = (
            frozen_dir
            / f"model_seed{seed}.pt"
        )

        if not frozen_checkpoint.exists():
            raise FileNotFoundError(
                frozen_checkpoint
            )

    if args.smoke:
        outdir = (
            ROOT
            / "results_annual_ablation_v4_5y_smoke"
            / args.source
        )
    else:
        outdir = (
            ROOT
            / "results_annual_ablation_v4_5y"
            / args.source
        )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 100)
    print("V4 FIVE-YEAR TEMPORAL-DENSITY ABLATION")
    print("=" * 100)

    print("source :", args.source)
    print("years  :", YEARS_5)
    print("seeds  :", seeds)
    print("epochs :", args.epochs)
    print("smoke  :", args.smoke)
    print("output :", outdir)

    n_params = sum(
        p.numel()
        for p in base.CNNLSTM().parameters()
    )

    print("parameters:", n_params)

    if n_params != 163873:
        raise RuntimeError(
            "Unexpected model architecture."
        )

    # Reuse the EXACT static V4 metadata.
    train_rows = base.load_rows(
        args.source,
        "train",
    )

    val_rows = base.load_rows(
        args.source,
        "val",
    )

    test_rows = base.load_rows(
        args.source,
        "test",
    )

    if args.smoke:
        train_rows = balanced_subset(
            train_rows,
            64,
        )

        val_rows = balanced_subset(
            val_rows,
            32,
        )

        # Preserve standardized test prevalence
        # even in the pipeline smoke.
        pos = [
            r for r in test_rows
            if int(r["label"]) == 1
        ][:16]

        neg = [
            r for r in test_rows
            if int(r["label"]) == 0
        ][:144]

        test_rows = pos + neg

    print(
        "train:",
        len(train_rows),
        "positive:",
        sum(int(r["label"]) for r in train_rows),
    )

    print(
        "val  :",
        len(val_rows),
        "positive:",
        sum(int(r["label"]) for r in val_rows),
    )

    print(
        "test :",
        len(test_rows),
        "positive:",
        sum(int(r["label"]) for r in test_rows),
    )

    reader = base.RasterSequenceReader(
        args.source
    )

    try:
        # Fail early if the reader still returns
        # 25 years despite changing base.YEARS.
        probe = base.preload_normalized(
            reader,
            train_rows[:1],
            np.zeros(16, dtype=np.float64),
            np.ones(16, dtype=np.float64),
            "FIVE-YEAR PROBE",
        )

        expected_shape = (
            5,
            16,
            32,
            32,
        )

        if (
            len(probe) != 1
            or probe[0].shape != expected_shape
        ):
            raise RuntimeError(
                "Year-selection incompatibility: "
                f"expected {expected_shape}, "
                f"got {probe[0].shape}"
            )

        del probe

        print(
            "PASS: reader returns "
            "exactly 5 years × 16 bands"
        )

        (
            mean,
            std,
            counts,
            train_arrays,
        ) = base.fit_train_scaler_and_cache(
            reader,
            train_rows,
        )

        val_arrays = base.preload_normalized(
            reader,
            val_rows,
            mean,
            std,
            "FIVE-YEAR VALIDATION",
        )

        test_arrays = base.preload_normalized(
            reader,
            test_rows,
            mean,
            std,
            "FIVE-YEAR TEST",
        )

    finally:
        reader.close()

    for split, arrays in [
        ("train", train_arrays),
        ("val", val_arrays),
        ("test", test_arrays),
    ]:
        if not arrays:
            raise RuntimeError(
                f"Empty {split} cache."
            )

        if arrays[0].shape != (
            5,
            16,
            32,
            32,
        ):
            raise RuntimeError(
                f"{split}: wrong input shape "
                f"{arrays[0].shape}"
            )

    if (
        not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or np.any(std <= 0)
    ):
        raise RuntimeError(
            "Invalid train-only scaler."
        )

    scaler = {
        "source": args.source,
        "years": YEARS_5,
        "fit_split": "static_v4_train_only",
        "mean": np.asarray(mean).tolist(),
        "std": np.asarray(std).tolist(),
        "valid_counts": np.asarray(counts).tolist(),
        "bands": 16,
        "patch": 32,
        "missing_rule": (
            "Ignore nonfinite/-9999 during TRAIN-only "
            "scaler fitting; replace standardized "
            "missing values with zero."
        ),
    }

    save_json(
        outdir / "scaler_5year.json",
        scaler,
    )

    test_dataset = base.CachedDataset(
        test_arrays,
        test_rows,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    results_path = (
        outdir / "results.json"
    )

    if results_path.exists():
        with results_path.open() as f:
            results = json.load(f)

        if (
            results.get("years") != YEARS_5
            or results.get("source") != args.source
            or results.get("smoke") != args.smoke
        ):
            raise RuntimeError(
                "Existing result has incompatible protocol."
            )

    else:
        results = {
            "experiment": (
                "V4_5year_temporal_density_ablation"
            ),
            "source": args.source,
            "years": YEARS_5,
            "baseline_years": list(
                range(2000, 2025)
            ),
            "bands": 16,
            "patch": 32,
            "smoke": args.smoke,
            "normalization": (
                "five selected years, TRAIN only"
            ),
            "test": (
                "identical V4 guarded static centers"
                if not args.smoke
                else "reduced pipeline test subset"
            ),
            "seeds": {},
        }

    for seed in seeds:
        key = str(seed)

        if key in results["seeds"]:
            print(
                f"seed={seed}: already completed; skipping"
            )
            continue

        stale_checkpoint = (
            outdir
            / f"model_seed{seed}.pt"
        )

        if stale_checkpoint.exists():
            raise RuntimeError(
                f"Incomplete prior seed detected: "
                f"{stale_checkpoint}. "
                "Inspect it before retrying."
            )

        print(
            "\n"
            + "=" * 100
        )

        print(
            f"{args.source} FIVE-YEAR SEED {seed}"
        )

        print(
            "=" * 100
        )

        checkpoint, validation = (
            base.train_one(
                seed,
                train_arrays,
                train_rows,
                val_arrays,
                val_rows,
                args.epochs,
                args.patience,
                args.batch,
                1e-4,
                1e-4,
                device,
                outdir,
            )
        )

        state = torch.load(
            checkpoint,
            map_location="cpu",
        )

        model = base.CNNLSTM().to(
            device
        )

        model.load_state_dict(
            state,
            strict=True,
        )

        y, p = base.predict_cached(
            model,
            test_loader,
            device,
        )

        y = np.asarray(
            y,
            dtype=np.uint8,
        )

        p = np.asarray(
            p,
            dtype=np.float32,
        )

        expected_y = np.asarray(
            [
                int(r["label"])
                for r in test_rows
            ],
            dtype=np.uint8,
        )

        if not np.array_equal(
            y,
            expected_y,
        ):
            raise RuntimeError(
                "TEST LABEL / PREDICTION ORDER MISMATCH"
            )

        if not (
            np.isfinite(p).all()
            and np.all(p >= 0)
            and np.all(p <= 1)
        ):
            raise RuntimeError(
                "Invalid predicted probabilities."
            )

        metrics = base.compute_metrics(
            y,
            p,
        )

        pred_path = (
            outdir
            / f"pred_seed{seed}.npz"
        )

        np.savez_compressed(
            pred_path,
            y=y,
            p=p,
            row=np.asarray(
                [r["row"] for r in test_rows]
            ),
            col=np.asarray(
                [r["col"] for r in test_rows]
            ),
            block=np.asarray(
                [r["block"] for r in test_rows]
            ),
        )

        results["seeds"][key] = {
            "checkpoint": str(checkpoint),
            "predictions": str(pred_path),
            "validation": {
                "best_epoch": int(
                    validation["best_epoch"]
                ),
                "best_val_auc": float(
                    validation["best_val_auc"]
                ),
            },
            "test": {
                k: float(v)
                for k, v in metrics.items()
            },
        }

        save_json(
            results_path,
            results,
        )

        print(
            f"SEED {seed}: "
            f"AUC={metrics['auc']:.4f} "
            f"AP={metrics['ap']:.4f} "
            f"F1@0.5={metrics['f1_at_0p5']:.4f}"
        )

        del model, state

        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(
        "\nRESULT:",
        (
            "SMOKE PASS — NOT FOR PUBLICATION"
            if args.smoke
            else "FIVE-YEAR SOURCE COMPLETED"
        ),
    )

    print("Saved:", results_path)


if __name__ == "__main__":
    main()
