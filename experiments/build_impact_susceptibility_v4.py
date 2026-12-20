#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
import torch

from train_static_transfer_v4 import (
    CNNLSTM,
    RasterSequenceReader,
    preload_normalized,
)

BASE = Path("/data/workzone/akere/Project")
FROZEN = BASE / "frozen_results_v4/static_transfer"
OUT = BASE / "results_external_impact_v4"

SEEDS = [42, 123, 456, 789, 2024]
ZONES = ["Kogi", "Anambra", "Borno", "Sokoto"]
PATCH = 32
HALF = 16
N_BANDS = 16
N_YEARS = 25
NODATA = -9999.0


def load_models(zone, device):
    root = FROZEN / zone

    with (root / "scaler_source_train.json").open() as f:
        scaler = json.load(f)

    mean = np.asarray(scaler["mean"], dtype=np.float64)
    std = np.asarray(scaler["std"], dtype=np.float64)

    assert mean.shape == (N_BANDS,)
    assert std.shape == (N_BANDS,)
    assert np.all(np.isfinite(mean))
    assert np.all(np.isfinite(std))
    assert np.all(std > 0)

    models = {}

    for seed in SEEDS:
        path = root / f"model_seed{seed}.pt"

        if not path.exists():
            raise FileNotFoundError(path)

        state = torch.load(path, map_location="cpu")

        model = CNNLSTM().to(device)
        model.load_state_dict(state, strict=True)
        model.eval()

        models[seed] = model

    return mean, std, models


def valid_patch_grid(zone):
    terrain = (
        BASE / "terrain_v4" /
        f"{zone}_terrain_v4.tif"
    )

    with rasterio.open(terrain) as src:
        height = src.height
        width = src.width
        crs = src.crs
        transform = src.transform

        mask = src.read_masks(1) > 0

    # Match the original inference-grid convention.
    rows = np.arange(HALF, height - HALF, PATCH)
    cols = np.arange(HALF, width - HALF, PATCH)

    nr, nc = len(rows), len(cols)

    # Every selected 32x32 patch must have valid terrain.
    usable = mask[
        :nr * PATCH,
        :nc * PATCH
    ]

    usable = usable.reshape(
        nr, PATCH, nc, PATCH
    ).all(axis=(1, 3))

    rr, cc = np.nonzero(usable)

    centres = [
        (int(r), int(c))
        for r, c in zip(rr, cc)
    ]

    coarse_transform = transform * Affine.scale(
        PATCH, PATCH
    )

    print(
        f"{zone}: raster={height}x{width}, "
        f"map={nr}x{nc}, "
        f"valid patches={len(centres):,}"
    )

    return (
        rows, cols, centres,
        usable, coarse_transform, crs
    )


def run_zone(zone, batch, device, smoke):
    (
        rows, cols, centres,
        usable, transform, crs
    ) = valid_patch_grid(zone)

    if not centres:
        raise RuntimeError(f"{zone}: no valid patches")

    if smoke:
        idx = np.linspace(
            0, len(centres) - 1,
            min(smoke, len(centres)),
            dtype=int
        )
        centres = [centres[i] for i in idx]
        print(f"SMOKE: evaluating {len(centres)} patches")

    mean, std, models = load_models(zone, device)

    maps = {
        seed: np.full(
            usable.shape,
            NODATA,
            dtype=np.float32
        )
        for seed in SEEDS
    }

    reader = RasterSequenceReader(zone)

    try:
        for start in range(0, len(centres), batch):
            current = centres[start:start + batch]

            metadata = [
                {
                    "row": int(rows[i]),
                    "col": int(cols[j]),
                    "block": 0,
                    "label": 0,
                }
                for i, j in current
            ]

            # Use EXACTLY the frozen static pipeline's
            # normalization and missing-data treatment.
            arrays = preload_normalized(
                reader,
                metadata,
                mean,
                std,
                f"{zone} MAP"
            )

            x = torch.from_numpy(
                np.stack(arrays).astype(
                    np.float32,
                    copy=False
                )
            ).to(device)

            if x.ndim != 5 or x.shape[1:] != (
                N_YEARS, N_BANDS, PATCH, PATCH
            ):
                raise RuntimeError(
                    f"Unexpected input shape: {tuple(x.shape)}"
                )

            with torch.inference_mode():
                for seed, model in models.items():
                    p = model(x).reshape(-1)
                    p = p.detach().cpu().numpy()

                    if not np.all(np.isfinite(p)):
                        raise RuntimeError(
                            f"{zone} seed {seed}: "
                            "non-finite predictions"
                        )

                    if np.any((p < 0) | (p > 1)):
                        raise RuntimeError(
                            f"{zone} seed {seed}: "
                            "scores outside [0,1]"
                        )

                    for (i, j), value in zip(current, p):
                        maps[seed][i, j] = float(value)

            del arrays, x

            if (
                start == 0
                or (start // batch + 1) % 25 == 0
                or start + batch >= len(centres)
            ):
                print(
                    f"{zone}: "
                    f"{min(start+batch,len(centres)):,}/"
                    f"{len(centres):,}"
                )

    finally:
        reader.close()

    if smoke:
        for seed in SEEDS:
            p = maps[seed]
            v = p[p != NODATA]
            print(
                f"SMOKE {zone} seed={seed}: "
                f"n={len(v)}, "
                f"min={v.min():.6f}, "
                f"max={v.max():.6f}"
            )

        print("SMOKE PASS — no maps written")
        return

    zdir = OUT / zone
    zdir.mkdir(parents=True, exist_ok=True)

    output_paths = [
        zdir / f"susceptibility_seed{seed}.tif"
        for seed in SEEDS
    ] + [
        zdir / "susceptibility_mean.tif"
    ]

    if any(p.exists() for p in output_paths):
        raise RuntimeError(
            f"{zone}: existing output detected. "
            "Do not overwrite a completed run."
        )

    stack = np.stack(
        [maps[s] for s in SEEDS],
        axis=0
    )

    valid = usable & np.all(stack != NODATA, axis=0)

    if np.count_nonzero(valid) != len(centres):
        raise RuntimeError(
            f"{zone}: incomplete prediction coverage"
        )

    ensemble = np.full(
        usable.shape,
        NODATA,
        dtype=np.float32
    )

    ensemble[valid] = stack[:, valid].mean(axis=0)

    profile = {
        "driver": "GTiff",
        "height": usable.shape[0],
        "width": usable.shape[1],
        "count": 1,
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "nodata": NODATA,
        "compress": "deflate",
        "predictor": 2,
    }

    for seed in SEEDS:
        p = zdir / f"susceptibility_seed{seed}.tif"

        with rasterio.open(p, "w", **profile) as dst:
            dst.write(maps[seed], 1)

    with rasterio.open(
        zdir / "susceptibility_mean.tif",
        "w",
        **profile
    ) as dst:
        dst.write(ensemble, 1)

    summary = {
        "zone": zone,
        "years": list(range(2000, 2025)),
        "bands": 16,
        "patch": PATCH,
        "seeds": SEEDS,
        "normalization": "frozen in-domain source-train",
        "total_grid_cells": int(usable.size),
        "predicted_cells": int(valid.sum()),
        "model_input": "25 annual predictor stacks",
        "interpretation": (
            "Retrospective susceptibility; "
            "not a prospective 2022 forecast"
        ),
    }

    with (zdir / "map_metadata.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"{zone}: SIX MAPS SAVED")


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--zones",
        default="Kogi,Anambra,Borno"
    )
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--smoke", type=int, default=0)
    p.add_argument("--device", default="cuda")

    a = p.parse_args()

    if (
        a.device.startswith("cuda")
        and not torch.cuda.is_available()
    ):
        raise RuntimeError("CUDA unavailable")

    device = torch.device(a.device)

    for zone in a.zones.split(","):
        zone = zone.strip()

        if zone not in ZONES:
            raise ValueError(zone)

        run_zone(
            zone,
            a.batch,
            device,
            a.smoke
        )


if __name__ == "__main__":
    main()
