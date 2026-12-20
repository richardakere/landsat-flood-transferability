#!/usr/bin/env python3
import csv
import json
import gc
import random
import argparse
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    brier_score_loss,
)

BASE = Path("/data/workzone/akere/Project")
DATA = BASE / "data_v4_clean"
IDX = BASE / "patch_index_v4"
TERRAIN = BASE / "terrain_v4"
OUT = BASE / "results_static_v4"

YEARS = list(range(2000, 2025))
N_BANDS = 16
PATCH = 32
HALF = 16
NODATA = -9999.0

ZONES = ["Kogi", "Anambra", "Sokoto", "Borno"]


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
        default="42",
        help="comma-separated integer seeds",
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
        "--lr",
        type=float,
        default=1e-4,
    )

    p.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
    )

    p.add_argument(
        "--device",
        default="cuda",
    )

    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_rows(zone, split):
    path = IDX / f"static_centres_{zone}.csv"

    with path.open(newline="") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["split"] == split
        ]

    for r in rows:
        r["row"] = int(r["row"])
        r["col"] = int(r["col"])
        r["block"] = int(r["block"])
        r["label"] = int(r["label"])

    return rows


class RasterSequenceReader:
    def __init__(self, zone):
        self.zone = zone

        terrain_path = TERRAIN / f"{zone}_terrain_v4.tif"

        with rasterio.open(terrain_path) as ref:
            self.ref_transform = ref.transform
            self.H = ref.height
            self.W = ref.width

        self.by_year = {}

        for year in YEARS:
            paths = sorted(
                (DATA / zone).glob(
                    f"{zone}_{year}_bands16_v4clean*.tif"
                )
            )

            expected = 2 if zone == "Kogi" else 1

            if len(paths) != expected:
                raise RuntimeError(
                    f"{zone} {year}: "
                    f"found {len(paths)} TIFFs, "
                    f"expected {expected}"
                )

            items = []

            for path in paths:
                src = rasterio.open(path)

                if src.count != N_BANDS:
                    raise RuntimeError(
                        f"{path}: "
                        f"expected {N_BANDS} bands"
                    )

                coff = int(
                    round(
                        (
                            src.transform.c
                            - self.ref_transform.c
                        )
                        / self.ref_transform.a
                    )
                )

                roff = int(
                    round(
                        (
                            src.transform.f
                            - self.ref_transform.f
                        )
                        / self.ref_transform.e
                    )
                )

                items.append(
                    (
                        src,
                        roff,
                        coff,
                    )
                )

            self.by_year[year] = items

    def close(self):
        for items in self.by_year.values():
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

        for src, roff, coff in self.by_year[year]:

            sr0 = roff
            sr1 = roff + src.height

            sc0 = coff
            sc1 = coff + src.width

            ir0 = max(R0, sr0)
            ir1 = min(R1, sr1)

            ic0 = max(C0, sc0)
            ic1 = min(C1, sc1)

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

            dr0 = ir0 - R0
            dc0 = ic0 - C0

            out[
                :,
                dr0 : dr0 + arr.shape[1],
                dc0 : dc0 + arr.shape[2],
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


def normalize_inplace(
    x,
    mean,
    std,
):
    for b in range(N_BANDS):

        xb = x[:, b, :, :]

        valid = (
            np.isfinite(xb)
            & (xb != NODATA)
        )

        xb[valid] = (
            xb[valid] - mean[b]
        ) / std[b]

        # Missing value becomes SOURCE-TRAIN
        # mean after standardization.
        xb[~valid] = 0.0

    return x


def fit_train_scaler_and_cache(
    reader,
    rows,
):
    sums = np.zeros(
        N_BANDS,
        dtype=np.float64,
    )

    sums2 = np.zeros(
        N_BANDS,
        dtype=np.float64,
    )

    counts = np.zeros(
        N_BANDS,
        dtype=np.int64,
    )

    cache = []

    print(
        f"Fitting scaler on "
        f"{len(rows)} SOURCE-TRAIN "
        f"patches only..."
    )

    for i, row in enumerate(
        rows,
        1,
    ):
        x = reader.read_sequence(
            row["row"],
            row["col"],
        )

        cache.append(x)

        for b in range(N_BANDS):

            xb = x[:, b, :, :]

            valid = (
                np.isfinite(xb)
                & (xb != NODATA)
            )

            if np.any(valid):

                vals = xb[
                    valid
                ].astype(
                    np.float64,
                    copy=False,
                )

                sums[b] += vals.sum(
                    dtype=np.float64
                )

                sums2[b] += np.square(
                    vals
                ).sum(
                    dtype=np.float64
                )

                counts[b] += vals.size

        if (
            i % 100 == 0
            or i == len(rows)
        ):
            print(
                f"  scaler/cache "
                f"{i}/{len(rows)}"
            )

    if np.any(counts == 0):
        raise RuntimeError(
            "Scaler contains empty band(s): "
            + str(
                np.where(
                    counts == 0
                )[0].tolist()
            )
        )

    mean = sums / counts

    var = (
        sums2 / counts
        - mean * mean
    )

    var = np.maximum(
        var,
        1e-12,
    )

    std = np.sqrt(var)

    print(
        "Normalizing cached "
        "SOURCE-TRAIN patches..."
    )

    for i in range(len(cache)):
        normalize_inplace(
            cache[i],
            mean,
            std,
        )

    return (
        mean,
        std,
        counts,
        cache,
    )


def preload_normalized(
    reader,
    rows,
    mean,
    std,
    label,
):
    arrays = []

    print(
        f"Preloading "
        f"{len(rows)} "
        f"{label} patches..."
    )

    for i, row in enumerate(
        rows,
        1,
    ):

        x = reader.read_sequence(
            row["row"],
            row["col"],
        )

        normalize_inplace(
            x,
            mean,
            std,
        )

        arrays.append(x)

        if (
            i % 100 == 0
            or i == len(rows)
        ):
            print(
                f"  {label} "
                f"{i}/{len(rows)}"
            )

    return arrays


class CachedDataset(Dataset):
    def __init__(
        self,
        arrays,
        rows,
    ):
        self.arrays = arrays

        self.y = np.asarray(
            [
                r["label"]
                for r in rows
            ],
            dtype=np.float32,
        )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return (
            torch.from_numpy(
                self.arrays[i]
            ),
            torch.tensor(
                self.y[i],
                dtype=torch.float32,
            ),
        )


class CNNLSTM(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(

            nn.Conv2d(
                N_BANDS,
                32,
                3,
                padding=1,
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                32,
                64,
                3,
                padding=1,
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                64,
                64,
                3,
                padding=1,
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d(1),
        )

        self.lstm = nn.LSTM(
            64,
            128,
            num_layers=1,
            batch_first=True,
        )

        self.head = nn.Sequential(
            nn.Linear(
                128,
                32,
            ),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(
                32,
                1,
            ),
            nn.Sigmoid(),
        )

    def forward(self, x):

        B, T, C, H, W = x.shape

        z = self.cnn(
            x.reshape(
                B * T,
                C,
                H,
                W,
            )
        )

        z = z.reshape(
            B,
            T,
            64,
        )

        z, _ = self.lstm(z)

        return self.head(
            z[:, -1, :]
        ).squeeze(1)


def predict_cached(
    model,
    loader,
    device,
):
    model.eval()

    probs = []
    ys = []

    with torch.no_grad():

        for xb, yb in loader:

            p = model(
                xb.to(
                    device,
                    non_blocking=True,
                )
            )

            probs.append(
                p.cpu().numpy()
            )

            ys.append(
                yb.numpy()
            )

    return (
        np.concatenate(ys),
        np.concatenate(probs),
    )


def ece_score(
    y,
    p,
    n_bins=10,
):
    edges = np.linspace(
        0.0,
        1.0,
        n_bins + 1,
    )

    ece = 0.0
    n = len(y)

    for i in range(n_bins):

        if i == n_bins - 1:
            mask = (
                (p >= edges[i])
                & (p <= edges[i + 1])
            )
        else:
            mask = (
                (p >= edges[i])
                & (p < edges[i + 1])
            )

        if np.any(mask):

            acc = y[mask].mean()
            conf = p[mask].mean()

            ece += (
                mask.sum() / n
            ) * abs(
                acc - conf
            )

    return float(ece)


def compute_metrics(
    y,
    p,
):
    pred = (
        p >= 0.5
    ).astype(
        np.uint8
    )

    return {
        "n": int(len(y)),

        "n_pos": int(
            y.sum()
        ),

        "prevalence": float(
            y.mean()
        ),

        "auc": float(
            roc_auc_score(
                y,
                p,
            )
        ),

        "ap": float(
            average_precision_score(
                y,
                p,
            )
        ),

        "f1_at_0p5": float(
            f1_score(
                y,
                pred,
                zero_division=0,
            )
        ),

        "precision_at_0p5": float(
            precision_score(
                y,
                pred,
                zero_division=0,
            )
        ),

        "recall_at_0p5": float(
            recall_score(
                y,
                pred,
                zero_division=0,
            )
        ),

        "brier": float(
            brier_score_loss(
                y,
                p,
            )
        ),

        "ece10": ece_score(
            y,
            p,
            10,
        ),
    }


def train_one(
    seed,
    train_arrays,
    train_rows,
    val_arrays,
    val_rows,
    epochs,
    patience,
    batch,
    lr,
    weight_decay,
    device,
    outdir,
):
    set_seed(seed)

    train_ds = CachedDataset(
        train_arrays,
        train_rows,
    )

    val_ds = CachedDataset(
        val_arrays,
        val_rows,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch,
        shuffle=False,
        num_workers=0,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    model = CNNLSTM().to(
        device
    )

    opt = optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    scheduler = (
        optim.lr_scheduler
        .ReduceLROnPlateau(
            opt,
            mode="max",
            factor=0.5,
            patience=10,
        )
    )

    criterion = nn.BCELoss()

    best_auc = -np.inf
    best_state = None
    best_epoch = 0
    bad_epochs = 0

    for epoch in range(
        1,
        epochs + 1,
    ):

        model.train()
        losses = []

        for xb, yb in train_loader:

            xb = xb.to(
                device,
                non_blocking=True,
            )

            yb = yb.to(
                device,
                non_blocking=True,
            )

            opt.zero_grad(
                set_to_none=True
            )

            p = model(xb)

            loss = criterion(
                p,
                yb,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
            )

            opt.step()

            losses.append(
                float(
                    loss.item()
                )
            )

        yv, pv = predict_cached(
            model,
            val_loader,
            device,
        )

        val_auc = float(
            roc_auc_score(
                yv,
                pv,
            )
        )

        scheduler.step(
            val_auc
        )

        print(
            f"seed={seed} "
            f"epoch={epoch:03d} "
            f"loss={np.mean(losses):.6f} "
            f"val_auc={val_auc:.6f}"
        )

        if (
            val_auc
            > best_auc + 1e-7
        ):
            best_auc = val_auc
            best_epoch = epoch
            bad_epochs = 0

            best_state = {
                k:
                v.detach()
                .cpu()
                .clone()
                for k, v
                in model
                .state_dict()
                .items()
            }

        else:
            bad_epochs += 1

            if (
                bad_epochs
                >= patience
            ):
                print(
                    f"seed={seed} "
                    f"early stop "
                    f"at epoch {epoch}"
                )
                break

    if best_state is None:
        raise RuntimeError(
            "No best checkpoint produced"
        )

    checkpoint = (
        outdir
        / f"model_seed{seed}.pt"
    )

    torch.save(
        best_state,
        checkpoint,
    )

    model.load_state_dict(
        best_state
    )

    yv, pv = predict_cached(
        model,
        val_loader,
        device,
    )

    val_metrics = compute_metrics(
        yv,
        pv,
    )

    val_metrics[
        "best_epoch"
    ] = int(
        best_epoch
    )

    val_metrics[
        "best_val_auc"
    ] = float(
        best_auc
    )

    del model
    del train_loader
    del val_loader
    del train_ds
    del val_ds

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return (
        checkpoint,
        val_metrics,
    )


def evaluate_models_streaming(
    model_paths,
    target_zone,
    rows,
    mean,
    std,
    batch,
    device,
):
    reader = RasterSequenceReader(
        target_zone
    )

    models = {}

    for seed, path in model_paths.items():

        model = CNNLSTM().to(
            device
        )

        state = torch.load(
            path,
            map_location="cpu",
        )

        model.load_state_dict(
            state
        )

        model.eval()

        models[seed] = model

    predictions = {
        seed: []
        for seed in models
    }

    ys = []

    try:

        for start in range(
            0,
            len(rows),
            batch,
        ):

            chunk = rows[
                start :
                start + batch
            ]

            arrays = []
            labels = []

            for row in chunk:

                x = reader.read_sequence(
                    row["row"],
                    row["col"],
                )

                normalize_inplace(
                    x,
                    mean,
                    std,
                )

                arrays.append(x)
                labels.append(
                    row["label"]
                )

            xb = torch.from_numpy(
                np.stack(
                    arrays,
                    axis=0,
                )
            ).to(
                device,
                non_blocking=True,
            )

            with torch.no_grad():

                for seed, model in models.items():

                    p = model(
                        xb
                    ).cpu().numpy()

                    predictions[
                        seed
                    ].append(p)

            ys.extend(labels)

            done = min(
                start + batch,
                len(rows),
            )

            if (
                done % (
                    batch * 10
                ) == 0
                or done
                == len(rows)
            ):
                print(
                    f"  {target_zone}: "
                    f"{done}/{len(rows)}"
                )

    finally:
        reader.close()

    y = np.asarray(
        ys,
        dtype=np.float32,
    )

    results = {}

    for seed in sorted(models):

        p = np.concatenate(
            predictions[seed]
        ).astype(
            np.float32
        )

        results[seed] = (
            compute_metrics(
                y,
                p,
            ),
            p,
        )

    del models

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return (
        y,
        results,
    )


def main():
    args = parse_args()

    if (
        args.device.startswith("cuda")
        and not torch.cuda.is_available()
    ):
        raise SystemExit(
            "CUDA requested but "
            "torch.cuda.is_available() "
            "is False"
        )

    device = torch.device(
        args.device
    )

    seeds = [
        int(x)
        for x in args.seeds.split(",")
        if x.strip()
    ]

    if (
        args.targets.lower()
        == "all"
    ):
        targets = ZONES.copy()
    else:
        targets = [
            x.strip()
            for x
            in args.targets.split(",")
            if x.strip()
        ]

        bad = (
            set(targets)
            - set(ZONES)
        )

        if bad:
            raise SystemExit(
                "Unknown target zones: "
                + str(
                    sorted(bad)
                )
            )

    outdir = (
        OUT
        / args.source
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 100)
    print(
        "STATIC V4 SOURCE-TRAIN / "
        "ZERO-SHOT TRANSFER"
    )
    print("=" * 100)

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
        "years  :",
        f"{YEARS[0]}-{YEARS[-1]} "
        f"({len(YEARS)})",
    )

    print(
        "bands  :",
        N_BANDS,
    )

    print(
        "device :",
        device,
    )

    probe = CNNLSTM()

    params = sum(
        p.numel()
        for p
        in probe.parameters()
    )

    del probe

    print(
        "model parameters:",
        f"{params:,}",
    )

    if params != 163873:
        raise RuntimeError(
            f"Unexpected parameter count: "
            f"{params}"
        )

    train_rows = load_rows(
        args.source,
        "train",
    )

    val_rows = load_rows(
        args.source,
        "val",
    )

    print(
        "source train:",
        len(train_rows),
        "pos=",
        sum(
            r["label"]
            for r in train_rows
        ),
    )

    print(
        "source val  :",
        len(val_rows),
        "pos=",
        sum(
            r["label"]
            for r in val_rows
        ),
    )

    source_reader = (
        RasterSequenceReader(
            args.source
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
                source_reader,
                train_rows,
            )
        )

        val_arrays = (
            preload_normalized(
                source_reader,
                val_rows,
                mean,
                std,
                "SOURCE-VAL",
            )
        )

    finally:
        source_reader.close()

    scaler = {
        "source": args.source,

        "fit_split":
            "train_only",

        "years":
            YEARS,

        "band_count":
            N_BANDS,

        "mean":
            mean.tolist(),

        "std":
            std.tolist(),

        "valid_counts":
            counts
            .astype(
                np.int64
            )
            .tolist(),

        "missing_rule": (
            "ignore -9999/nonfinite "
            "while fitting SOURCE-TRAIN "
            "mean/std; after "
            "standardization replace "
            "missing with 0; same SOURCE "
            "scaler applied unchanged "
            "to every target"
        ),
    }

    with (
        outdir
        / "scaler_source_train.json"
    ).open(
        "w"
    ) as f:
        json.dump(
            scaler,
            f,
            indent=2,
        )

    model_paths = {}
    val_metrics = {}

    for seed in seeds:

        print(
            "\n"
            + "=" * 100
        )

        print(
            "TRAIN SEED",
            seed,
        )

        print(
            "=" * 100
        )

        path, vm = train_one(
            seed,
            train_arrays,
            train_rows,
            val_arrays,
            val_rows,
            args.epochs,
            args.patience,
            args.batch,
            args.lr,
            args.weight_decay,
            device,
            outdir,
        )

        model_paths[
            seed
        ] = path

        val_metrics[
            seed
        ] = vm

        print(
            "VAL:",
            vm,
        )

    del train_arrays
    del val_arrays

    gc.collect()

    all_results = {
        "source":
            args.source,

        "seeds":
            seeds,

        "years":
            YEARS,

        "bands":
            N_BANDS,

        "model_parameters":
            params,

        "validation": {
            str(k): v
            for k, v
            in val_metrics.items()
        },

        "targets": {},
    }

    for target in targets:

        print(
            "\n"
            + "=" * 100
        )

        print(
            f"EVALUATE "
            f"{args.source} "
            f"-> {target}"
        )

        print(
            "=" * 100
        )

        rows = load_rows(
            target,
            "test",
        )

        print(
            "test:",
            len(rows),
            "pos=",
            sum(
                r["label"]
                for r in rows
            ),
        )

        y, results = (
            evaluate_models_streaming(
                model_paths,
                target,
                rows,
                mean,
                std,
                args.batch,
                device,
            )
        )

        all_results[
            "targets"
        ][target] = {}

        for (
            seed,
            (
                metric,
                probability,
            ),
        ) in results.items():

            all_results[
                "targets"
            ][target][
                str(seed)
            ] = metric

            print(
                f"seed={seed} "
                f"{metric}"
            )

            np.savez_compressed(
                outdir
                / (
                    f"pred_"
                    f"{args.source}"
                    f"_to_"
                    f"{target}"
                    f"_seed{seed}.npz"
                ),
                y=y.astype(
                    np.uint8
                ),
                p=probability.astype(
                    np.float32
                ),
            )

        with (
            outdir
            / "results_partial.json"
        ).open(
            "w"
        ) as f:
            json.dump(
                all_results,
                f,
                indent=2,
            )

    with (
        outdir
        / "results.json"
    ).open(
        "w"
    ) as f:
        json.dump(
            all_results,
            f,
            indent=2,
        )

    print(
        "\n"
        + "=" * 100
    )

    print(
        "DONE"
    )

    print(
        "=" * 100
    )

    print(
        "results:",
        outdir
        / "results.json",
    )

    print(
        "scaler :",
        outdir
        / "scaler_source_train.json",
    )

    print(
        "Zero-shot targets used "
        "SOURCE-TRAIN normalization only."
    )


if __name__ == "__main__":
    main()
