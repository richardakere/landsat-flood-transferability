#!/usr/bin/env python3
"""A6 - Train the same CNN-LSTM from scratch on the few-shot target patches (GPU).

Uses exactly the nested subsets of train_fewshot_v4.build_nested_shots (they depend only on
target rows, shots and seed, not on the source), so every N-shot scratch model sees the same
patches as the corresponding adapted models.

Protocol (conservative, i.e. favours the scratch model):
  scaler fitted on the N selected target patches only;
  Adam lr 1e-4, wd 1e-4, batch 32, up to 150 epochs, early stopping (patience 20)
  on the full TARGET-VAL split - the same validation split the few-shot study used for thresholds.
Use --no-val-stopping to train a fixed number of epochs (default 150) without validation.

Usage: python a6_scratch_baseline.py --targets Kogi,Anambra,Sokoto,Borno
Output: results_revision/A6_scratch/{target}.json (+ preds)
"""
import argparse

import numpy as np
import torch

import train_static_transfer_v4 as T
from rev_common import ZONES, SEEDS, summarise, outdir, dump

SHOTS = [50, 100, 200, 400]


def build_nested_shots(rows, shots, seed):
    """Verbatim logic of train_fewshot_v4.build_nested_shots (copied to avoid its import-time side effects)."""
    pos = np.asarray([i for i, r in enumerate(rows) if int(r["label"]) == 1], dtype=np.int64)
    neg = np.asarray([i for i, r in enumerate(rows) if int(r["label"]) == 0], dtype=np.int64)
    rng = np.random.default_rng(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)
    out = {}
    for n in sorted(shots):
        k = n // 2
        idx = np.concatenate([pos[:k], neg[:k]])
        rr = np.random.default_rng(seed * 10000 + n)
        out[n] = idx[rr.permutation(len(idx))]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--targets", default=",".join(ZONES))
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    p.add_argument("--shots", default=",".join(map(str, SHOTS)))
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--no-val-stopping", action="store_true")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    dev = torch.device(a.device)
    seeds = [int(s) for s in a.seeds.split(",")]
    shots = [int(s) for s in a.shots.split(",")]
    od = outdir("A6_scratch")

    for target in a.targets.split(","):
        train_rows = T.load_rows(target, "train")
        val_rows = T.load_rows(target, "val")
        test_rows = T.load_rows(target, "test")
        reader = T.RasterSequenceReader(target)
        try:
            raw_train = [reader.read_sequence(r["row"], r["col"]) for r in train_rows]
            raw_val = [reader.read_sequence(r["row"], r["col"]) for r in val_rows]
            raw_test = [reader.read_sequence(r["row"], r["col"]) for r in test_rows]
        finally:
            reader.close()
        y_test = np.array([r["label"] for r in test_rows], dtype=np.float32)
        res = {"target": target, "protocol": "scratch; scaler on N patches; "
               + ("fixed epochs" if a.no_val_stopping else "early stopping on target VAL"), "shots": {}}
        for n in shots:
            res["shots"][str(n)] = {}
        for seed in seeds:
            nested = build_nested_shots(train_rows, shots, seed)
            for n in shots:
                idx = nested[n]
                sub_rows = [train_rows[i] for i in idx]
                sub_raw = [raw_train[i] for i in idx]
                # scaler on the N selected patches only
                s = np.zeros(T.N_BANDS); s2 = np.zeros(T.N_BANDS); c = np.zeros(T.N_BANDS)
                for x in sub_raw:
                    for b in range(T.N_BANDS):
                        v = x[:, b][np.isfinite(x[:, b]) & (x[:, b] != T.NODATA)].astype(np.float64)
                        s[b] += v.sum(); s2[b] += (v * v).sum(); c[b] += v.size
                mean = s / np.maximum(c, 1)
                std = np.sqrt(np.maximum(s2 / np.maximum(c, 1) - mean * mean, 1e-12))
                tr = [T.normalize_inplace(x.copy(), mean, std) for x in sub_raw]
                va = [T.normalize_inplace(x.copy(), mean, std) for x in raw_val]
                sub_od = od / f"{target}_N{n}"
                sub_od.mkdir(exist_ok=True)
                patience = a.epochs + 1 if a.no_val_stopping else a.patience
                ckpt, vm = T.train_one(seed, tr, sub_rows, va, val_rows, a.epochs, patience, 32, 1e-4, 1e-4, dev, sub_od)
                model = T.CNNLSTM().to(dev)
                model.load_state_dict(torch.load(ckpt, map_location="cpu"))
                te = [T.normalize_inplace(x.copy(), mean, std) for x in raw_test]
                loader = torch.utils.data.DataLoader(T.CachedDataset(te, test_rows), batch_size=64, shuffle=False)
                y, prob = T.predict_cached(model, loader, dev)
                met = T.compute_metrics(y, prob)
                met["best_epoch"] = vm["best_epoch"]
                res["shots"][str(n)][str(seed)] = met
                np.savez_compressed(sub_od / f"pred_scratch_{target}_N{n}_seed{seed}.npz", y=y.astype(np.uint8), p=prob.astype(np.float32))
                print(f"{target} N={n} seed={seed}: AUC={met['auc']:.4f} AP={met['ap']:.4f}")
                del tr, va, te, model
                torch.cuda.empty_cache()
        for n in shots:
            d = res["shots"][str(n)]
            res["shots"][str(n)]["summary"] = {"auc": summarise([d[str(s)]["auc"] for s in seeds]),
                                               "ap": summarise([d[str(s)]["ap"] for s in seeds])}
        dump(res, od / f"{target}.json")


if __name__ == "__main__":
    main()
