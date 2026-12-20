#!/usr/bin/env python3
"""A7 - Which predictor groups carry or break transfer? Retrain on band subsets (GPU).

Variants (0-based band indices in the 16-band stack):
  terrain   12,13,14,15         elevation, slope, sin/cos aspect
  optical   0..9                six reflectance bands + NDVI, NDWI, NDBI, BSI
  rainfall  10,11               CHIRPS annual total, P95
  hand      all 16, with band 12 (elevation) replaced by HAND (needs --hand-dir)
  terrain_hand  12..15 with HAND in place of elevation

Same patches, scaler rule (source-train only), optimiser, early stopping and seeds as the
frozen V4 runs; only the first convolution's input channels change. Each variant produces a
full 4x4 matrix of per-seed test metrics.

Usage:
  python a7_input_groups.py --variant terrain --sources Kogi,Anambra,Sokoto,Borno
  python a7_input_groups.py --variant hand --hand-dir /data/workzone/akere/Project/hand_v4
Output: results_revision/A7_{variant}/{source}/results.json
"""
import argparse

import numpy as np
import rasterio
import torch
import torch.nn as nn
from rasterio.windows import Window

import train_static_transfer_v4 as T
from rev_common import ZONES, SEEDS, summarise, outdir, dump

GROUPS = {"terrain": [12, 13, 14, 15], "optical": list(range(10)), "rainfall": [10, 11],
          "hand": list(range(16)), "terrain_hand": [12, 13, 14, 15]}


class SubNet(T.CNNLSTM):
    def __init__(self, c_in):
        super().__init__()
        self.cnn[0] = nn.Conv2d(c_in, 32, 3, padding=1)


class HandReader(T.RasterSequenceReader):
    """Replaces band 13 (index 12, elevation) by HAND from {hand_dir}/{zone}_HAND.tif (same grid)."""
    def __init__(self, zone, hand_dir):
        super().__init__(zone)
        self.hand = rasterio.open(f"{hand_dir}/{zone}_HAND.tif")
        assert (self.hand.height, self.hand.width) == (self.H, self.W), "HAND raster must match terrain_v4 grid"

    def read_sequence(self, r, c):
        x = super().read_sequence(r, c)
        h = self.hand.read(1, window=Window(c - T.HALF, r - T.HALF, T.PATCH, T.PATCH), boundless=True,
                           fill_value=T.NODATA).astype(np.float32)
        h[~np.isfinite(h)] = T.NODATA
        x[:, 12] = h[None]
        return x

    def close(self):
        super().close()
        self.hand.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=list(GROUPS))
    p.add_argument("--sources", default=",".join(ZONES))
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    p.add_argument("--hand-dir", default=None)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if "hand" in a.variant and not a.hand_dir:
        raise SystemExit("--hand-dir is required for HAND variants")
    dev = torch.device(a.device)
    bands = GROUPS[a.variant]
    seeds = [int(s) for s in a.seeds.split(",")]
    make_reader = (lambda z: HandReader(z, a.hand_dir)) if "hand" in a.variant else T.RasterSequenceReader
    T.CNNLSTM_ORIG = T.CNNLSTM
    T.CNNLSTM = lambda: SubNet(len(bands))          # train_one() builds its model through this name
    od_root = outdir(f"A7_{a.variant}")

    for source in a.sources.split(","):
        od = od_root / source
        od.mkdir(exist_ok=True)
        tr_rows, va_rows = T.load_rows(source, "train"), T.load_rows(source, "val")
        rd = make_reader(source)
        try:
            mean, std, counts, tr = T.fit_train_scaler_and_cache(rd, tr_rows)
            va = T.preload_normalized(rd, va_rows, mean, std, "SOURCE-VAL")
        finally:
            rd.close()
        tr = [np.ascontiguousarray(x[:, bands]) for x in tr]
        va = [np.ascontiguousarray(x[:, bands]) for x in va]
        ckpts, val = {}, {}
        for seed in seeds:
            ckpts[seed], val[seed] = T.train_one(seed, tr, tr_rows, va, va_rows, 150, 20, 32, 1e-4, 1e-4, dev, od)
        del tr, va
        res = {"variant": a.variant, "bands": bands, "source": source, "validation": {str(k): v for k, v in val.items()}, "targets": {}}
        for target in ZONES:
            rows = T.load_rows(target, "test")
            models = {}
            for seed, path in ckpts.items():
                m = SubNet(len(bands)).to(dev)
                m.load_state_dict(torch.load(path, map_location="cpu"))
                m.eval()
                models[seed] = m
            preds = {s: [] for s in models}
            rd = make_reader(target)
            try:
                for i in range(0, len(rows), 32):
                    xs = [T.normalize_inplace(rd.read_sequence(r["row"], r["col"]), mean, std)[:, bands] for r in rows[i:i + 32]]
                    xb = torch.from_numpy(np.ascontiguousarray(np.stack(xs))).to(dev)
                    with torch.no_grad():
                        for s, m in models.items():
                            preds[s].append(m(xb).cpu().numpy())
            finally:
                rd.close()
            y = np.array([r["label"] for r in rows], dtype=np.float32)
            res["targets"][target] = {str(s): T.compute_metrics(y, np.concatenate(v)) for s, v in preds.items()}
            aucs = [res["targets"][target][str(s)]["auc"] for s in seeds]
            res["targets"][target]["summary"] = {"auc": summarise(aucs)}
            print(f"[{a.variant}] {source}->{target}: AUC {np.mean(aucs):.4f} +/- {np.std(aucs, ddof=1):.4f}")
            del models
            torch.cuda.empty_cache()
        dump(res, od / "results.json")


if __name__ == "__main__":
    main()
