"""Shared machinery for the V4 model benchmark (bench_*.py).

Every model is trained on the same frozen V4 source-TRAIN patches, early-stopped on source-VAL,
and evaluated zero-shot on every zone's VAL and TEST patches with the source-train scaler.
Model selection uses VAL only; TEST is reported once for the selected model.

Patch tensors are cached once as float16 memmaps (NaN = missing):
  bench_cache/{zone}_{split}.npy   shape (N, 25, 16, 32, 32)   (~0.8 MB per patch)
  bench_cache/{zone}_{split}_y.npy, _dist_km.npy (distance of patch centre to nearest GFD flood pixel)
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from rev_common import BASE, ZONES, LABELS, load_rows, outdir, dump

CACHE = BASE / "bench_cache"
RESULTS = BASE / "results_bench"
SPLITS = ("train", "val", "test")
YEARS = list(range(2000, 2025))
NB = 16


# ---------------------------------------------------------------- cache
def cache_path(zone, split, kind=""):
    return CACHE / f"{zone}_{split}{kind}.npy"


def build_cache(zones=ZONES):
    import rasterio
    from scipy.ndimage import distance_transform_edt
    import train_static_transfer_v4 as T
    CACHE.mkdir(parents=True, exist_ok=True)
    for z in zones:
        with rasterio.open(LABELS / f"{z}_GFD_flood_label.tif") as r:
            lab = r.read(1)
            res = abs(r.transform.a)
        dist = distance_transform_edt(lab != 1) * res / 1000.0
        del lab
        reader = T.RasterSequenceReader(z)
        try:
            for s in SPLITS:
                done = cache_path(z, s, "_done")
                rows = load_rows(z, s)
                np.save(cache_path(z, s, "_y"), np.array([r["label"] for r in rows], np.uint8))
                np.save(cache_path(z, s, "_dist_km"), np.array([dist[r["row"], r["col"]] for r in rows], np.float32))
                if done.exists():
                    print(f"cache {z} {s}: exists"); continue
                mm = np.lib.format.open_memmap(cache_path(z, s), mode="w+", dtype=np.float16, shape=(len(rows), len(YEARS), NB, 32, 32))
                t0 = time.time()
                for i, r in enumerate(rows):
                    x = reader.read_sequence(r["row"], r["col"])
                    x[(~np.isfinite(x)) | (x == T.NODATA)] = np.nan
                    mm[i] = x.astype(np.float16)
                    if (i + 1) % 500 == 0:
                        print(f"  cache {z} {s}: {i + 1}/{len(rows)}  {time.time() - t0:.0f}s")
                mm.flush(); del mm
                np.save(done, np.array([1]))
                print(f"cache {z} {s}: {len(rows)} patches")
        finally:
            reader.close()
        del dist


def load_split(zone, split, mmap=True):
    x = np.load(cache_path(zone, split), mmap_mode="r" if mmap else None)
    y = np.load(cache_path(zone, split, "_y")).astype(np.float32)
    d = np.load(cache_path(zone, split, "_dist_km"))
    return x, y, d


def fit_scaler(x_train):
    """Per-band mean/std over all valid pixels of all years (same rule as the V4 scaler)."""
    s = np.zeros(NB); s2 = np.zeros(NB); n = np.zeros(NB)
    for i in range(0, len(x_train), 64):
        a = np.asarray(x_train[i:i + 64], dtype=np.float64)
        for b in range(NB):
            v = a[:, :, b]
            m = np.isfinite(v)
            s[b] += v[m].sum(); s2[b] += (v[m] ** 2).sum(); n[b] += m.sum()
    mean = s / np.maximum(n, 1)
    std = np.sqrt(np.maximum(s2 / np.maximum(n, 1) - mean ** 2, 1e-12))
    return mean.astype(np.float32), std.astype(np.float32)


def normalise(a, mean, std):
    a = (np.asarray(a, dtype=np.float32) - mean[None, None, :, None, None]) / std[None, None, :, None, None]
    a[~np.isfinite(a)] = 0.0
    return a


# ---------------------------------------------------------------- views
def view_seq(a):           # (B, 25, 16, 32, 32)
    return a


def view_stats(a):         # (B, 32, 32, 32): per-band temporal mean and SD
    return np.concatenate([a.mean(1), a.std(1)], axis=1)


VIEWS = {"seq": view_seq, "stats": view_stats}


# ---------------------------------------------------------------- metrics
def metrics(y, p, dist=None):
    import train_static_transfer_v4 as T
    m = T.compute_metrics(y.astype(np.float32), p.astype(np.float32))
    if dist is not None:
        from sklearn.metrics import roc_auc_score
        keep = (y == 1) | (dist <= 2.0)
        if keep.sum() > 0 and (y[keep] == 0).sum() > 0:
            m["auc_hardneg_2km"] = float(roc_auc_score(y[keep], p[keep]))
            m["n_hardneg_2km"] = int((y[keep] == 0).sum())
    return m


def save_eval(od, source, seed, scores):
    """scores: {(target, split): (y, p, dist)} -> writes npz + returns metrics dict."""
    out = {}
    for (t, s), (y, p, d) in scores.items():
        np.savez_compressed(od / f"pred_{s}_{source}_to_{t}_seed{seed}.npz", y=y.astype(np.uint8), p=p.astype(np.float32))
        out.setdefault(t, {})[s] = metrics(y, p, d)
    return out


def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def batches(n, bs, shuffle, rng=None):
    idx = np.arange(n)
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, n, bs):
        yield idx[i:i + bs]
