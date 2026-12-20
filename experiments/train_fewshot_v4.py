#!/usr/bin/env python3

import argparse
import gc
import json
import random
from pathlib import Path

import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    brier_score_loss,
    precision_recall_curve,
)

from train_static_transfer_v4 import (
    ZONES,
    CNNLSTM,
    RasterSequenceReader,
    CachedDataset,
    load_rows,
    preload_normalized,
    predict_cached,
    ece_score,
    set_seed,
)


BASE = Path("/data/workzone/akere/Project")

FROZEN = (
    BASE
    / "frozen_results_v4"
    / "static_transfer"
)

OUT = (
    BASE
    / "results_fewshot_v4"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

DEFAULT_SEEDS = [
    42,
    123,
    456,
    789,
    2024,
]

DEFAULT_SHOTS = [
    50,
    100,
    200,
    400,
]


# ============================================================
# Arguments
# ============================================================

def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--source",
        required=True,
        choices=ZONES,
    )

    p.add_argument(
        "--targets",
        default="all",
        help="'all' or comma-separated target zones",
    )

    p.add_argument(
        "--seeds",
        default="42,123,456,789,2024",
    )

    p.add_argument(
        "--shots",
        default="50,100,200,400",
    )

    p.add_argument(
        "--ft-epochs",
        type=int,
        default=40,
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

    return p.parse_args()


# ============================================================
# Metrics
# ============================================================

def best_f1_threshold(
    y,
    p,
):
    precision, recall, thresholds = (
        precision_recall_curve(
            y,
            p,
        )
    )

    if len(thresholds) == 0:
        return 0.5

    precision = precision[:-1]
    recall = recall[:-1]

    denom = (
        precision
        + recall
    )

    f1 = np.divide(
        2.0
        * precision
        * recall,
        denom,
        out=np.zeros_like(
            denom,
            dtype=np.float64,
        ),
        where=denom > 0,
    )

    idx = int(
        np.nanargmax(f1)
    )

    return float(
        thresholds[idx]
    )


def metrics_at_threshold(
    y,
    p,
    threshold,
):
    y = np.asarray(y)
    p = np.asarray(p)

    pred = (
        p >= threshold
    ).astype(
        np.uint8
    )

    return {
        "n":
            int(len(y)),

        "n_pos":
            int(y.sum()),

        "prevalence":
            float(y.mean()),

        "auc":
            float(
                roc_auc_score(
                    y,
                    p,
                )
            ),

        "ap":
            float(
                average_precision_score(
                    y,
                    p,
                )
            ),

        "threshold":
            float(threshold),

        "f1":
            float(
                f1_score(
                    y,
                    pred,
                    zero_division=0,
                )
            ),

        "precision":
            float(
                precision_score(
                    y,
                    pred,
                    zero_division=0,
                )
            ),

        "recall":
            float(
                recall_score(
                    y,
                    pred,
                    zero_division=0,
                )
            ),

        "brier":
            float(
                brier_score_loss(
                    y,
                    p,
                )
            ),

        "ece10":
            float(
                ece_score(
                    y,
                    p,
                    10,
                )
            ),
    }


# ============================================================
# Deterministic nested few-shot subsets
# ============================================================

def build_nested_shots(
    rows,
    shots,
    seed,
):
    pos = np.asarray(
        [
            i
            for i, r
            in enumerate(rows)
            if int(r["label"]) == 1
        ],
        dtype=np.int64,
    )

    neg = np.asarray(
        [
            i
            for i, r
            in enumerate(rows)
            if int(r["label"]) == 0
        ],
        dtype=np.int64,
    )

    rng = np.random.default_rng(
        seed
    )

    rng.shuffle(pos)
    rng.shuffle(neg)

    max_half = (
        max(shots)
        // 2
    )

    if (
        len(pos) < max_half
        or len(neg) < max_half
    ):
        raise RuntimeError(
            "Insufficient target-train "
            f"samples for {max(shots)} shots: "
            f"pos={len(pos)}, neg={len(neg)}"
        )

    out = {}

    for n in sorted(shots):

        if n % 2 != 0:
            raise ValueError(
                f"Shot count must be even: {n}"
            )

        k = n // 2

        idx = np.concatenate(
            [
                pos[:k],
                neg[:k],
            ]
        )

        # Same subset membership stays nested,
        # but training order gets a deterministic shuffle.
        rr = np.random.default_rng(
            seed * 10000 + n
        )

        idx = idx[
            rr.permutation(
                len(idx)
            )
        ]

        out[n] = idx

    return out


def shot_metadata(
    rows,
    idx,
):
    return [
        {
            "row":
                int(
                    rows[i]["row"]
                ),

            "col":
                int(
                    rows[i]["col"]
                ),

            "block":
                int(
                    rows[i]["block"]
                ),

            "label":
                int(
                    rows[i]["label"]
                ),
        }
        for i in idx
    ]


# ============================================================
# Model prediction
# ============================================================

def predict_state(
    state,
    arrays,
    rows,
    batch,
    device,
):
    ds = CachedDataset(
        arrays,
        rows,
    )

    loader = DataLoader(
        ds,
        batch_size=batch,
        shuffle=False,
        num_workers=0,
        pin_memory=(
            device.type
            == "cuda"
        ),
    )

    model = CNNLSTM().to(
        device
    )

    model.load_state_dict(
        state
    )

    y, p = predict_cached(
        model,
        loader,
        device,
    )

    del model
    del loader
    del ds

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return y, p


# ============================================================
# Fine-tuning
# ============================================================

def finetune(
    base_state,
    arrays,
    rows,
    idx,
    head_only,
    seed,
    epochs,
    batch,
    device,
):
    set_seed(seed)

    subset_arrays = [
        arrays[int(i)]
        for i in idx
    ]

    subset_rows = [
        rows[int(i)]
        for i in idx
    ]

    ds = CachedDataset(
        subset_arrays,
        subset_rows,
    )

    generator = (
        torch.Generator()
    )

    generator.manual_seed(
        seed
    )

    loader = DataLoader(
        ds,
        batch_size=min(
            batch,
            len(ds),
        ),
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=(
            device.type
            == "cuda"
        ),
    )

    model = CNNLSTM().to(
        device
    )

    model.load_state_dict(
        base_state
    )

    if head_only:

        for p in model.parameters():
            p.requires_grad = False

        for p in model.head.parameters():
            p.requires_grad = True

        params = (
            model.head.parameters()
        )

        lr = 1e-3

    else:

        for p in model.parameters():
            p.requires_grad = True

        params = (
            model.parameters()
        )

        lr = 5e-5

    optimizer = optim.Adam(
        params,
        lr=lr,
        weight_decay=1e-4,
    )

    criterion = nn.BCELoss()

    final_loss = None

    for epoch in range(
        1,
        epochs + 1,
    ):

        # True head-only adaptation:
        # CNN/LSTM and BatchNorm running stats
        # remain frozen.
        if head_only:
            model.eval()
            model.head.train()
        else:
            model.train()

        losses = []

        for xb, yb in loader:

            xb = xb.to(
                device,
                non_blocking=True,
            )

            yb = yb.to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            prob = model(xb)

            loss = criterion(
                prob,
                yb,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                [
                    p
                    for p
                    in model.parameters()
                    if p.requires_grad
                ],
                1.0,
            )

            optimizer.step()

            losses.append(
                float(
                    loss.item()
                )
            )

        final_loss = float(
            np.mean(losses)
        )

    state = {
        k:
        v.detach()
        .cpu()
        .clone()
        for k, v
        in model.state_dict().items()
    }

    del model
    del optimizer
    del loader
    del ds
    del subset_arrays
    del subset_rows

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return (
        state,
        {
            "head_only":
                bool(head_only),

            "learning_rate":
                float(lr),

            "epochs":
                int(epochs),

            "final_train_loss":
                final_loss,
        },
    )


# ============================================================
# Load target data using SOURCE scaler only
# ============================================================

def load_pair_data(
    source,
    target,
):
    scaler_path = (
        FROZEN
        / source
        / "scaler_source_train.json"
    )

    if not scaler_path.exists():
        raise FileNotFoundError(
            scaler_path
        )

    scaler = json.load(
        scaler_path.open()
    )

    mean = np.asarray(
        scaler["mean"],
        dtype=np.float64,
    )

    std = np.asarray(
        scaler["std"],
        dtype=np.float64,
    )

    train_rows = load_rows(
        target,
        "train",
    )

    val_rows = load_rows(
        target,
        "val",
    )

    test_rows = load_rows(
        target,
        "test",
    )

    reader = RasterSequenceReader(
        target
    )

    try:

        train_arrays = preload_normalized(
            reader,
            train_rows,
            mean,
            std,
            f"{source}->{target} TARGET-TRAIN",
        )

        val_arrays = preload_normalized(
            reader,
            val_rows,
            mean,
            std,
            f"{source}->{target} TARGET-VAL",
        )

        test_arrays = preload_normalized(
            reader,
            test_rows,
            mean,
            std,
            f"{source}->{target} TARGET-TEST",
        )

    finally:
        reader.close()

    gb = (
        sum(x.nbytes for x in train_arrays)
        + sum(x.nbytes for x in val_arrays)
        + sum(x.nbytes for x in test_arrays)
    ) / (1024 ** 3)

    print(
        f"Pair cache in RAM: "
        f"{gb:.2f} GiB"
    )

    return (
        scaler_path,
        train_rows,
        val_rows,
        test_rows,
        train_arrays,
        val_arrays,
        test_arrays,
    )


# ============================================================
# One directed source -> target pair
# ============================================================

def run_pair(
    source,
    target,
    seeds,
    shots,
    epochs,
    batch,
    device,
):
    print(
        "\n"
        + "=" * 110
    )

    print(
        f"ADAPTATION "
        f"{source} -> {target}"
    )

    print(
        "=" * 110
    )

    (
        scaler_path,
        train_rows,
        val_rows,
        test_rows,
        train_arrays,
        val_arrays,
        test_arrays,
    ) = load_pair_data(
        source,
        target,
    )

    print(
        "target train:",
        len(train_rows),
        "pos=",
        sum(
            int(r["label"])
            for r in train_rows
        ),
    )

    print(
        "target val  :",
        len(val_rows),
        "pos=",
        sum(
            int(r["label"])
            for r in val_rows
        ),
    )

    print(
        "target test :",
        len(test_rows),
        "pos=",
        sum(
            int(r["label"])
            for r in test_rows
        ),
    )

    pair_result = {
        "version":
            "FEWSHOT_V4_1",

        "source":
            source,

        "target":
            target,

        "base_models":
            "frozen_results_v4/static_transfer",

        "source_scaler":
            str(scaler_path),

        "normalization":
            (
                "SOURCE-TRAIN scaler frozen "
                "for target train/val/test; "
                "no target normalization statistics"
            ),

        "shots":
            shots,

        "shot_definition":
            (
                "total class-balanced target TRAIN patches; "
                "N/2 positive + N/2 negative"
            ),

        "shot_sampling":
            (
                "deterministic nested subsets within seed: "
                "50 subset of 100 subset of 200 subset of 400"
            ),

        "target_validation_use":
            (
                "full target VAL used only to select "
                "F1-optimal decision threshold; "
                "therefore val-threshold F1 is "
                "validation-assisted and is reported "
                "separately from fixed-0.5 F1"
            ),

        "target_test_use":
            "evaluation only",

        "head_only":
            (
                "only MLP head trainable; "
                "CNN/LSTM parameters and BatchNorm "
                "running statistics frozen"
            ),

        "full_finetune":
            "all parameters trainable",

        "head_lr":
            1e-3,

        "full_lr":
            5e-5,

        "weight_decay":
            1e-4,

        "ft_epochs":
            epochs,

        "seeds":
            {},
    }

    pair_json = (
        OUT
        / f"{source}_to_{target}.json"
    )

    for seed in seeds:

        print(
            "\n"
            + "-" * 110
        )

        print(
            f"{source}->{target} "
            f"SEED {seed}"
        )

        print(
            "-" * 110
        )

        checkpoint = (
            FROZEN
            / source
            / f"model_seed{seed}.pt"
        )

        if not checkpoint.exists():
            raise FileNotFoundError(
                checkpoint
            )

        base_state = torch.load(
            checkpoint,
            map_location="cpu",
        )

        # ----------------------------------------------------
        # Matched deterministic few-shot subsets
        # ----------------------------------------------------

        nested = build_nested_shots(
            train_rows,
            shots,
            seed,
        )

        seed_result = {
            "base_checkpoint":
                str(checkpoint),

            "shots":
                {
                    str(n):
                    shot_metadata(
                        train_rows,
                        nested[n],
                    )
                    for n in shots
                },

            "conditions":
                {},
        }

        pred_save = {}

        # ----------------------------------------------------
        # Rung 0 / Rung 1:
        # zero-shot and threshold recalibration
        # ----------------------------------------------------

        y_val, p_val = predict_state(
            base_state,
            val_arrays,
            val_rows,
            batch,
            device,
        )

        y_test, p_test = predict_state(
            base_state,
            test_arrays,
            test_rows,
            batch,
            device,
        )

        val_threshold = (
            best_f1_threshold(
                y_val,
                p_val,
            )
        )

        zero_fixed = (
            metrics_at_threshold(
                y_test,
                p_test,
                0.5,
            )
        )

        zero_recal = (
            metrics_at_threshold(
                y_test,
                p_test,
                val_threshold,
            )
        )

        seed_result[
            "conditions"
        ][
            "zeroshot"
        ] = {
            "test_fixed_0p5":
                zero_fixed,

            "target_val_threshold":
                float(
                    val_threshold
                ),

            "test_val_threshold":
                zero_recal,
        }

        pred_save[
            "y_test"
        ] = y_test.astype(
            np.uint8
        )

        pred_save[
            "zeroshot"
        ] = p_test.astype(
            np.float32
        )

        print(
            f"zero-shot: "
            f"AUC={zero_fixed['auc']:.4f} "
            f"AP={zero_fixed['ap']:.4f} "
            f"F1@.5={zero_fixed['f1']:.4f} "
            f"F1@valT={zero_recal['f1']:.4f} "
            f"T={val_threshold:.4f}"
        )

        # ----------------------------------------------------
        # Fine-tuning ladder
        # ----------------------------------------------------

        for n in shots:

            idx = nested[n]

            for (
                head_only,
                mode,
            ) in [
                (
                    True,
                    "head",
                ),
                (
                    False,
                    "full",
                ),
            ]:

                tag = (
                    f"{mode}_{n}"
                )

                print(
                    f"  training {tag}..."
                )

                adapted_state, train_info = (
                    finetune(
                        base_state,
                        train_arrays,
                        train_rows,
                        idx,
                        head_only,
                        seed,
                        epochs,
                        batch,
                        device,
                    )
                )

                yv, pv = predict_state(
                    adapted_state,
                    val_arrays,
                    val_rows,
                    batch,
                    device,
                )

                yt, pt = predict_state(
                    adapted_state,
                    test_arrays,
                    test_rows,
                    batch,
                    device,
                )

                threshold = (
                    best_f1_threshold(
                        yv,
                        pv,
                    )
                )

                fixed = (
                    metrics_at_threshold(
                        yt,
                        pt,
                        0.5,
                    )
                )

                calibrated = (
                    metrics_at_threshold(
                        yt,
                        pt,
                        threshold,
                    )
                )

                seed_result[
                    "conditions"
                ][tag] = {
                    "training":
                        train_info,

                    "target_val_threshold":
                        float(
                            threshold
                        ),

                    "test_fixed_0p5":
                        fixed,

                    "test_val_threshold":
                        calibrated,
                }

                pred_save[
                    tag
                ] = pt.astype(
                    np.float32
                )

                print(
                    f"  {tag:10s} "
                    f"AUC={fixed['auc']:.4f} "
                    f"AP={fixed['ap']:.4f} "
                    f"F1@.5={fixed['f1']:.4f} "
                    f"F1@valT={calibrated['f1']:.4f} "
                    f"T={threshold:.4f}"
                )

                del adapted_state

                gc.collect()

                if device.type == "cuda":
                    torch.cuda.empty_cache()

        pair_result[
            "seeds"
        ][
            str(seed)
        ] = seed_result

        # Save predictions for later paired statistics.
        np.savez_compressed(
            OUT
            / (
                f"pred_"
                f"{source}_to_{target}"
                f"_seed{seed}.npz"
            ),
            **pred_save,
        )

        # Incremental result save.
        with pair_json.open(
            "w"
        ) as f:
            json.dump(
                pair_result,
                f,
                indent=2,
            )

        del base_state
        del pred_save

        gc.collect()

        if device.type == "cuda":
            torch.cuda.empty_cache()

    # --------------------------------------------------------
    # Pair-level quick summary
    # --------------------------------------------------------

    print(
        "\nPAIR SUMMARY"
    )

    conditions = [
        "zeroshot"
    ] + [
        f"{mode}_{n}"
        for n in shots
        for mode in [
            "head",
            "full",
        ]
    ]

    for condition in conditions:

        aucs = []
        f_fixed = []
        f_val = []

        for seed in seeds:

            c = (
                pair_result[
                    "seeds"
                ][
                    str(seed)
                ][
                    "conditions"
                ][
                    condition
                ]
            )

            aucs.append(
                c[
                    "test_fixed_0p5"
                ][
                    "auc"
                ]
            )

            f_fixed.append(
                c[
                    "test_fixed_0p5"
                ][
                    "f1"
                ]
            )

            f_val.append(
                c[
                    "test_val_threshold"
                ][
                    "f1"
                ]
            )

        aucs = np.asarray(
            aucs
        )

        f_fixed = np.asarray(
            f_fixed
        )

        f_val = np.asarray(
            f_val
        )

        print(
            f"{condition:12s} "
            f"AUC="
            f"{aucs.mean():.4f}"
            f"±{aucs.std(ddof=1):.4f} "
            f"F1@.5="
            f"{f_fixed.mean():.4f}"
            f"±{f_fixed.std(ddof=1):.4f} "
            f"F1@valT="
            f"{f_val.mean():.4f}"
            f"±{f_val.std(ddof=1):.4f}"
        )

    del train_arrays
    del val_arrays
    del test_arrays
    del train_rows
    del val_rows
    del test_rows

    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()


# ============================================================
# Main
# ============================================================

def main():

    args = parse_args()

    if (
        args.device.startswith(
            "cuda"
        )
        and not torch.cuda.is_available()
    ):
        raise SystemExit(
            "CUDA requested but unavailable"
        )

    device = torch.device(
        args.device
    )

    seeds = [
        int(x)
        for x
        in args.seeds.split(",")
        if x.strip()
    ]

    shots = sorted(
        {
            int(x)
            for x
            in args.shots.split(",")
            if x.strip()
        }
    )

    if (
        args.targets.lower()
        == "all"
    ):
        targets = [
            z
            for z in ZONES
            if z != args.source
        ]

    else:
        targets = [
            x.strip()
            for x
            in args.targets.split(",")
            if x.strip()
        ]

    for t in targets:

        if t not in ZONES:
            raise SystemExit(
                f"Unknown target: {t}"
            )

        if t == args.source:
            raise SystemExit(
                "Few-shot adaptation is "
                "cross-zone only; target "
                "must differ from source."
            )

    print(
        "=" * 110
    )

    print(
        "V4 FEW-SHOT ADAPTATION LADDER"
    )

    print(
        "=" * 110
    )

    print(
        "source :",
        args.source,
    )

    print(
        "targets:",
        targets,
    )

    print(
        "seeds  :",
        seeds,
    )

    print(
        "shots  :",
        shots,
    )

    print(
        "epochs :",
        args.ft_epochs,
    )

    print(
        "device :",
        device,
    )

    for target in targets:

        run_pair(
            args.source,
            target,
            seeds,
            shots,
            args.ft_epochs,
            args.batch,
            device,
        )

    print(
        "\n"
        + "=" * 110
    )

    print(
        "DONE"
    )

    print(
        "=" * 110
    )

    print(
        "Output:",
        OUT,
    )


if __name__ == "__main__":
    main()
