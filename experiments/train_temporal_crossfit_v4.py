#!/usr/bin/env python3

import argparse
import csv
import gc
import json
import random
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

import torch
from torch.utils.data import DataLoader

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

from train_static_transfer_v4 import (
    CNNLSTM,
    CachedDataset,
    fit_train_scaler_and_cache,
    preload_normalized,
    train_one,
    predict_cached,
    compute_metrics,
)


BASE = Path("/data/workzone/akere/Project")
DATA = BASE / "data_v4_clean"

INDEX = (
    BASE
    / "temporal_crossfit_index_v4"
)

OUT = (
    BASE
    / "results_temporal_crossfit_v4"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

YEARS = list(
    range(2000, 2012)
)

N_BANDS = 16
PATCH = 32
HALF = 16
NODATA = -9999.0

ZONES = [
    "Kogi",
    "Borno",
    "Sokoto",
]

DEFAULT_SEEDS = [
    42,
    123,
    456,
    789,
    2024,
]

EVAL_SEED = 2026

MAX_POS_PER_STRATUM = 300
NEGATIVE_RATIO = 9


# ============================================================
# Args
# ============================================================

def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--zones",
        default="Kogi,Borno,Sokoto",
    )

    p.add_argument(
        "--folds",
        default="0,1,2,3",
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

    return p.parse_args()


# ============================================================
# Temporal raster reader
# ============================================================

class TemporalRasterReader:

    def __init__(
        self,
        zone,
    ):
        self.zone = zone

        terrain = (
            BASE
            / "terrain_v4"
            / f"{zone}_terrain_v4.tif"
        )

        with rasterio.open(
            terrain
        ) as ref:

            self.ref_transform = (
                ref.transform
            )

            self.H = ref.height
            self.W = ref.width

        self.by_year = {}

        for year in YEARS:

            paths = sorted(
                (
                    DATA
                    / zone
                ).glob(
                    f"{zone}_{year}_bands16_v4clean*.tif"
                )
            )

            expected = (
                2
                if zone == "Kogi"
                else 1
            )

            if (
                len(paths)
                != expected
            ):
                raise RuntimeError(
                    f"{zone} {year}: "
                    f"found {len(paths)} TIFFs, "
                    f"expected {expected}"
                )

            items = []

            for path in paths:

                src = rasterio.open(
                    path
                )

                if src.count != N_BANDS:
                    raise RuntimeError(
                        f"{path}: "
                        "expected 16 bands"
                    )

                coff = int(
                    round(
                        (
                            src.transform.c
                            - self.ref_transform.c
                        )
                        /
                        self.ref_transform.a
                    )
                )

                roff = int(
                    round(
                        (
                            src.transform.f
                            - self.ref_transform.f
                        )
                        /
                        self.ref_transform.e
                    )
                )

                items.append(
                    (
                        src,
                        roff,
                        coff,
                    )
                )

            self.by_year[
                year
            ] = items

    def close(self):

        for items in (
            self.by_year.values()
        ):

            for src, _, _ in items:
                src.close()

    def read_year_patch(
        self,
        year,
        r,
        c,
    ):

        out = np.full(
            (
                N_BANDS,
                PATCH,
                PATCH,
            ),
            NODATA,
            dtype=np.float32,
        )

        R0 = r - HALF
        R1 = r + HALF

        C0 = c - HALF
        C1 = c + HALF

        for (
            src,
            roff,
            coff,
        ) in self.by_year[
            year
        ]:

            sr0 = roff
            sr1 = roff + src.height

            sc0 = coff
            sc1 = coff + src.width

            ir0 = max(
                R0,
                sr0,
            )

            ir1 = min(
                R1,
                sr1,
            )

            ic0 = max(
                C0,
                sc0,
            )

            ic1 = min(
                C1,
                sc1,
            )

            if (
                ir1 <= ir0
                or ic1 <= ic0
            ):
                continue

            win = Window(
                ic0 - sc0,
                ir0 - sr0,
                ic1 - ic0,
                ir1 - ir0,
            )

            arr = src.read(
                window=win,
                out_dtype="float32",
            )

            dr0 = (
                ir0 - R0
            )

            dc0 = (
                ic0 - C0
            )

            out[
                :,
                dr0:
                dr0 + arr.shape[1],
                dc0:
                dc0 + arr.shape[2],
            ] = arr

        return out

    def read_sequence(
        self,
        r,
        c,
    ):

        return np.stack(
            [
                self.read_year_patch(
                    year,
                    r,
                    c,
                )
                for year in YEARS
            ],
            axis=0,
        ).astype(
            np.float32,
            copy=False,
        )


# ============================================================
# Metadata
# ============================================================

def read_csv(path):

    with path.open(
        newline=""
    ) as f:

        return list(
            csv.DictReader(f)
        )


def load_trainval(
    zone,
    fold,
    split,
):

    rows = read_csv(
        INDEX
        / f"{zone}_trainval_centres.csv"
    )

    rows = [
        x
        for x in rows
        if (
            int(x["fold"]) == fold
            and
            x["split"] == split
        )
    ]

    for x in rows:

        for k in [
            "fold",
            "row",
            "col",
            "block",
            "label",
        ]:
            x[k] = int(
                x[k]
            )

    return rows


# ============================================================
# Frozen evaluation selection
# ============================================================

def make_eval_selection(
    zone,
):

    zdir = (
        OUT
        / zone
    )

    zdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    saved = (
        zdir
        / "eval_selection.csv"
    )

    if saved.exists():

        rows = read_csv(
            saved
        )

        for x in rows:

            for k in [
                "fold",
                "row",
                "col",
                "block",
                "label",
            ]:
                x[k] = int(
                    x[k]
                )

        print(
            "Using existing frozen "
            "evaluation selection:",
            saved
        )

        return rows

    rows = read_csv(
        INDEX
        / f"{zone}_test_candidates.csv"
    )

    for x in rows:

        for k in [
            "fold",
            "row",
            "col",
            "block",
        ]:
            x[k] = int(
                x[k]
            )

    rec = [
        x.copy()
        for x in rows
        if (
            x["stratum"]
            == "recurrent"
        )
    ]

    nov = [
        x.copy()
        for x in rows
        if (
            x["stratum"]
            == "novel"
        )
    ]

    neg = [
        x.copy()
        for x in rows
        if (
            x["stratum"]
            == "post_negative"
        )
    ]

    zone_offset = {
        "Kogi": 0,
        "Borno": 100,
        "Sokoto": 200,
    }[
        zone
    ]

    rng = (
        np.random.default_rng(
            EVAL_SEED
            + zone_offset
        )
    )

    rng.shuffle(rec)
    rng.shuffle(nov)
    rng.shuffle(neg)

    rec = rec[
        :min(
            MAX_POS_PER_STRATUM,
            len(rec),
        )
    ]

    nov = nov[
        :min(
            MAX_POS_PER_STRATUM,
            len(nov),
        )
    ]

    n_rec_neg = (
        NEGATIVE_RATIO
        * len(rec)
    )

    n_nov_neg = (
        NEGATIVE_RATIO
        * len(nov)
    )

    if (
        n_rec_neg
        + n_nov_neg
        > len(neg)
    ):
        raise RuntimeError(
            f"{zone}: insufficient "
            "post-negative candidates"
        )

    rec_neg = neg[
        :n_rec_neg
    ]

    nov_neg = neg[
        n_rec_neg:
        n_rec_neg
        + n_nov_neg
    ]

    selected = []

    for x in rec:

        x["eval_group"] = (
            "recurrent"
        )

        x["label"] = 1

        selected.append(x)

    for x in rec_neg:

        x["eval_group"] = (
            "recurrent"
        )

        x["label"] = 0

        selected.append(x)

    for x in nov:

        x["eval_group"] = (
            "novel"
        )

        x["label"] = 1

        selected.append(x)

    for x in nov_neg:

        x["eval_group"] = (
            "novel"
        )

        x["label"] = 0

        selected.append(x)

    # Freeze deterministic order too.
    selected.sort(
        key=lambda x:
        (
            x["eval_group"],
            x["fold"],
            x["row"],
            x["col"],
            -x["label"],
        )
    )

    fields = [
        "zone",
        "fold",
        "row",
        "col",
        "block",
        "stratum",
        "eval_group",
        "label",
    ]

    with saved.open(
        "w",
        newline="",
    ) as f:

        w = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        w.writeheader()

        for x in selected:

            w.writerow(
                {
                    k: x[k]
                    for k in fields
                }
            )

    print(
        "Frozen evaluation selection:",
        saved
    )

    for group in [
        "recurrent",
        "novel",
    ]:

        xx = [
            x
            for x in selected
            if (
                x["eval_group"]
                == group
            )
        ]

        print(
            f"  {group}: "
            f"{sum(x['label'] for x in xx)} "
            f"positive / "
            f"{sum(1-x['label'] for x in xx)} "
            f"negative"
        )

    return selected


# ============================================================
# Threshold
# ============================================================

def best_threshold(
    y,
    p,
):

    # Deterministic exact search over
    # prediction values.
    values = np.unique(
        np.asarray(
            p,
            dtype=np.float64,
        )
    )

    if len(values) > 5000:

        values = np.quantile(
            values,
            np.linspace(
                0,
                1,
                5000,
            ),
        )

    best_t = 0.5
    best_f = -1.0

    for t in values:

        pred = (
            p >= t
        ).astype(
            np.uint8
        )

        f = f1_score(
            y,
            pred,
            zero_division=0,
        )

        if (
            f > best_f
            + 1e-12
        ):
            best_f = f
            best_t = float(t)

    return float(
        best_t
    )


# ============================================================
# Predict one cached set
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

    if (
        device.type
        == "cuda"
    ):
        torch.cuda.empty_cache()

    return y, p


# ============================================================
# Thresholded classification metrics
# ============================================================

def binary_metrics(
    y,
    pred,
):

    return {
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
    }


# ============================================================
# Zone
# ============================================================

def run_zone(
    zone,
    folds,
    seeds,
    epochs,
    patience,
    batch,
    device,
):

    print(
        "\n"
        + "=" * 110
    )

    print(
        "TEMPORAL CROSSFIT V4:",
        zone
    )

    print(
        "=" * 110
    )

    zdir = (
        OUT
        / zone
    )

    zdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    eval_rows = (
        make_eval_selection(
            zone
        )
    )

    # All fold-specific predictions
    # are saved independently.
    fold_metadata = {}

    for fold in folds:

        print(
            "\n"
            + "=" * 110
        )

        print(
            f"{zone} FOLD {fold}"
        )

        print(
            "=" * 110
        )

        train_rows = (
            load_trainval(
                zone,
                fold,
                "train",
            )
        )

        val_rows = (
            load_trainval(
                zone,
                fold,
                "val",
            )
        )

        test_rows = [
            x
            for x in eval_rows
            if (
                int(
                    x["fold"]
                )
                == fold
            )
        ]

        print(
            "train:",
            len(train_rows),
            "pos=",
            sum(
                x["label"]
                for x in train_rows
            ),
        )

        print(
            "val  :",
            len(val_rows),
            "pos=",
            sum(
                x["label"]
                for x in val_rows
            ),
        )

        print(
            "test selected:",
            len(test_rows),
        )

        if (
            not train_rows
            or not val_rows
        ):
            raise RuntimeError(
                f"{zone} fold {fold}: "
                "empty train/val"
            )

        fold_dir = (
            zdir
            / f"fold{fold}"
        )

        fold_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        reader = (
            TemporalRasterReader(
                zone
            )
        )

        try:

            (
                mean,
                std,
                counts,
                train_arrays,
            ) = (
                fit_train_scaler_and_cache(
                    reader,
                    train_rows,
                )
            )

            val_arrays = (
                preload_normalized(
                    reader,
                    val_rows,
                    mean,
                    std,
                    (
                        f"{zone} "
                        f"FOLD{fold} VAL"
                    ),
                )
            )

            test_arrays = (
                preload_normalized(
                    reader,
                    test_rows,
                    mean,
                    std,
                    (
                        f"{zone} "
                        f"FOLD{fold} TEST"
                    ),
                )
            )

        finally:
            reader.close()

        scaler = {
            "zone":
                zone,

            "fold":
                fold,

            "fit_split":
                "pre2012_train_blocks_only",

            "years":
                YEARS,

            "bands":
                N_BANDS,

            "mean":
                mean.tolist(),

            "std":
                std.tolist(),

            "valid_counts":
                counts.astype(
                    np.int64
                ).tolist(),

            "missing_rule":
                (
                    "ignore -9999/nonfinite "
                    "during train-only scaler fit; "
                    "after standardization replace "
                    "missing with zero"
                ),
        }

        with (
            fold_dir
            / "scaler.json"
        ).open(
            "w"
        ) as f:

            json.dump(
                scaler,
                f,
                indent=2,
            )

        fold_metadata[
            str(fold)
        ] = {
            "train_n":
                len(train_rows),

            "train_pos":
                int(
                    sum(
                        x["label"]
                        for x in train_rows
                    )
                ),

            "val_n":
                len(val_rows),

            "val_pos":
                int(
                    sum(
                        x["label"]
                        for x in val_rows
                    )
                ),

            "selected_test_n":
                len(test_rows),

            "seeds":
                {},
        }

        for seed in seeds:

            print(
                "\n"
                + "-" * 100
            )

            print(
                f"{zone} "
                f"fold={fold} "
                f"seed={seed}"
            )

            print(
                "-" * 100
            )

            checkpoint, vm = (
                train_one(
                    seed,
                    train_arrays,
                    train_rows,
                    val_arrays,
                    val_rows,
                    epochs,
                    patience,
                    batch,
                    1e-4,
                    1e-4,
                    device,
                    fold_dir,
                )
            )

            state = torch.load(
                checkpoint,
                map_location="cpu",
            )

            yv, pv = (
                predict_state(
                    state,
                    val_arrays,
                    val_rows,
                    batch,
                    device,
                )
            )

            threshold = (
                best_threshold(
                    yv,
                    pv,
                )
            )

            yt, pt = (
                predict_state(
                    state,
                    test_arrays,
                    test_rows,
                    batch,
                    device,
                )
            )

            pred_valT = np.asarray(
                [
                    int(
                        prob
                        >= threshold
                    )
                    for prob
                    in pt
                ],
                dtype=np.uint8,
            )

            groups = np.asarray(
                [
                    x[
                        "eval_group"
                    ]
                    for x in test_rows
                ]
            )

            np.savez_compressed(
                fold_dir
                / (
                    f"pred_seed"
                    f"{seed}.npz"
                ),
                y=yt.astype(
                    np.uint8
                ),
                p=pt.astype(
                    np.float32
                ),
                pred_valT=pred_valT,
                group=groups,
            )

            fold_metadata[
                str(fold)
            ][
                "seeds"
            ][
                str(seed)
            ] = {
                "best_epoch":
                    int(
                        vm[
                            "best_epoch"
                        ]
                    ),

                "best_val_auc":
                    float(
                        vm[
                            "best_val_auc"
                        ]
                    ),

                "val_threshold":
                    float(
                        threshold
                    ),
            }

            print(
                f"fold={fold} "
                f"seed={seed} "
                f"best_epoch="
                f"{vm['best_epoch']} "
                f"val_auc="
                f"{vm['best_val_auc']:.4f} "
                f"val_threshold="
                f"{threshold:.6f}"
            )

            del state

            gc.collect()

            if (
                device.type
                == "cuda"
            ):
                torch.cuda.empty_cache()

        del train_arrays
        del val_arrays
        del test_arrays

        gc.collect()

        if (
            device.type
            == "cuda"
        ):
            torch.cuda.empty_cache()

        with (
            zdir
            / "fold_metadata_partial.json"
        ).open(
            "w"
        ) as f:

            json.dump(
                fold_metadata,
                f,
                indent=2,
            )

    # ========================================================
    # Pool strictly out-of-fold predictions
    # ========================================================

    zone_results = {
        "zone":
            zone,

        "years":
            YEARS,

        "bands":
            N_BANDS,

        "crossfit_folds":
            folds,

        "seeds":
            {},
    }

    for seed in seeds:

        all_y = []
        all_p = []
        all_pred_valT = []
        all_group = []

        for fold in folds:

            pth = (
                zdir
                / f"fold{fold}"
                / f"pred_seed{seed}.npz"
            )

            d = np.load(
                pth
            )

            all_y.append(
                d["y"]
            )

            all_p.append(
                d["p"]
            )

            all_pred_valT.append(
                d[
                    "pred_valT"
                ]
            )

            all_group.append(
                d[
                    "group"
                ].astype(str)
            )

        y = np.concatenate(
            all_y
        )

        p = np.concatenate(
            all_p
        )

        pred_valT = (
            np.concatenate(
                all_pred_valT
            )
        )

        groups = (
            np.concatenate(
                all_group
            )
        )

        seed_result = {}

        for group in [
            "recurrent",
            "novel",
        ]:

            mask = (
                groups == group
            )

            yg = y[
                mask
            ].astype(
                np.float32
            )

            pg = p[
                mask
            ].astype(
                np.float32
            )

            vg = pred_valT[
                mask
            ].astype(
                np.uint8
            )

            if (
                len(
                    np.unique(
                        yg
                    )
                )
                != 2
            ):
                raise RuntimeError(
                    f"{zone} seed {seed} "
                    f"{group}: not two-class"
                )

            fixed = (
                compute_metrics(
                    yg,
                    pg,
                )
            )

            valT = (
                binary_metrics(
                    yg,
                    vg,
                )
            )

            seed_result[
                group
            ] = {
                "fixed_0p5":
                    fixed,

                "fold_specific_val_threshold":
                    valT,
            }

        zone_results[
            "seeds"
        ][
            str(seed)
        ] = seed_result

    zone_results[
        "fold_metadata"
    ] = fold_metadata

    with (
        zdir
        / "results.json"
    ).open(
        "w"
    ) as f:

        json.dump(
            zone_results,
            f,
            indent=2,
        )

    # ========================================================
    # Console summary
    # ========================================================

    print(
        "\n"
        + "=" * 110
    )

    print(
        f"{zone} "
        "POOLED OUT-OF-FOLD RESULTS"
    )

    print(
        "=" * 110
    )

    for group in [
        "recurrent",
        "novel",
    ]:

        print(
            f"\n{group.upper()}"
        )

        for seed in seeds:

            m = (
                zone_results[
                    "seeds"
                ][
                    str(seed)
                ][group]
            )

            a = (
                m[
                    "fixed_0p5"
                ]
            )

            v = (
                m[
                    "fold_specific_val_threshold"
                ]
            )

            print(
                f"seed={seed:4d} "
                f"AUC={a['auc']:.4f} "
                f"AP={a['ap']:.4f} "
                f"F1@.5="
                f"{a['f1_at_0p5']:.4f} "
                f"F1@valT="
                f"{v['f1']:.4f} "
                f"Brier="
                f"{a['brier']:.4f} "
                f"ECE="
                f"{a['ece10']:.4f}"
            )

    print(
        "\nSaved:",
        zdir
        / "results.json"
    )


# ============================================================
# Main
# ============================================================

def main():

    args = parse_args()

    zones = [
        x.strip()
        for x
        in args.zones.split(",")
        if x.strip()
    ]

    folds = [
        int(x)
        for x
        in args.folds.split(",")
        if x.strip()
    ]

    seeds = [
        int(x)
        for x
        in args.seeds.split(",")
        if x.strip()
    ]

    for z in zones:

        if z not in ZONES:
            raise SystemExit(
                f"Unknown/unsupported zone: {z}"
            )

    for f in folds:

        if f not in [
            0,
            1,
            2,
            3,
        ]:
            raise SystemExit(
                f"Bad fold: {f}"
            )

    if (
        args.device.startswith(
            "cuda"
        )
        and
        not torch.cuda.is_available()
    ):
        raise SystemExit(
            "CUDA requested but unavailable"
        )

    device = torch.device(
        args.device
    )

    print(
        "=" * 110
    )

    print(
        "TEMPORAL CROSSFIT V4"
    )

    print(
        "=" * 110
    )

    print(
        "zones :",
        zones
    )

    print(
        "folds :",
        folds
    )

    print(
        "seeds :",
        seeds
    )

    print(
        "years :",
        YEARS
    )

    print(
        "bands :",
        N_BANDS
    )

    print(
        "device:",
        device
    )

    for zone in zones:

        run_zone(
            zone,
            folds,
            seeds,
            args.epochs,
            args.patience,
            args.batch,
            device,
        )


if __name__ == "__main__":
    main()
