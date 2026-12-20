"""Shared helpers for the JAG revision experiments (A0, A3, A4, A6, A8).

Place this folder's .py files in /data/workzone/akere/Project (next to
train_static_transfer_v4.py). Nothing here modifies the frozen V4 outputs;
every script writes to results_revision/<experiment>/.
"""
import csv
import json
import os
from pathlib import Path

import numpy as np

BASE = Path("/data/workzone/akere/Project")
IDX = BASE / "patch_index_v4"
TERRAIN = BASE / "terrain_v4"
LABELS = BASE / "labels_v4"
TLABELS = BASE / "labels_temporal_v4" / "GFD_labels"
STATIC = BASE / "frozen_results_v4" / "static_transfer"
STATIC_PRED = BASE / "results_static_v4"          # pred_*.npz and model_seed*.pt live here
TEMPORAL = BASE / "results_temporal_crossfit_v4"
OUT = BASE / "results_revision"

ZONES = ["Kogi", "Anambra", "Sokoto", "Borno"]
SEEDS = [int(x) for x in os.environ.get("REV_SEEDS", "42,123,456,789,2024").split(",")]
PATCH, HALF, BR, BC = 32, 16, 4, 4


def outdir(name):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_rows(zone, split):
    with (IDX / f"static_centres_{zone}.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    for r in rows:
        for k in ("row", "col", "block", "label"):
            r[k] = int(r[k])
    return rows


def split_blocks(zone):
    s = json.load((IDX / "static_summary.json").open())
    return {k: list(v) for k, v in s[zone]["split_blocks"].items()}


def raster_profile(zone):
    import rasterio
    with rasterio.open(TERRAIN / f"{zone}_terrain_v4.tif") as r:
        return dict(H=r.height, W=r.width, transform=r.transform, crs=str(r.crs))


def make_blocks(H, W):
    """Identical to make_patch_metadata_v4.make_blocks."""
    re_ = np.linspace(0, H, BR + 1, dtype=int)
    ce_ = np.linspace(0, W, BC + 1, dtype=int)
    return {br * BC + bc: dict(r0=int(re_[br]), r1=int(re_[br + 1]), c0=int(ce_[bc]), c1=int(ce_[bc + 1]))
            for br in range(BR) for bc in range(BC)}


def load_pred(source, target, seed):
    p = STATIC_PRED / source / f"pred_{source}_to_{target}_seed{seed}.npz"
    d = np.load(p)
    return d["y"].astype(np.int64), d["p"].astype(np.float64)


def check_alignment(rows, y, tag):
    lab = np.array([r["label"] for r in rows])
    if len(lab) != len(y) or not np.array_equal(lab, y):
        raise RuntimeError(f"{tag}: prediction labels do not match patch-index order")


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def ap(y, p):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p))


def summarise(vals):
    a = np.asarray(vals, dtype=float)
    return dict(mean=float(a.mean()), sd=float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                min=float(a.min()), max=float(a.max()), per_seed=[float(x) for x in a])


def dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    print("wrote", path)
