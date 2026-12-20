#!/usr/bin/env python3
"""Benchmark: random forest and gradient boosting on 48 per-patch summary features (CPU).

Features (per band): mean over all valid pixels and years, SD of the annual patch means,
mean within-year spatial SD. Same patches and seeds as the network models; VAL and TEST scored.
Usage: python bench_trees.py
Output: results_bench/{rf,xgb}/{source}/metrics_seed{seed}.json + preds
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

from bench_common import ZONES, RESULTS, SPLITS, CACHE, load_split, save_eval, dump
from rev_common import SEEDS

try:
    from xgboost import XGBClassifier
    XGB = True
except Exception:
    XGB = False


def feats(x):
    out = []
    for i in range(0, len(x), 128):
        a = np.asarray(x[i:i + 128], dtype=np.float32)            # (B,25,16,32,32), NaN missing
        flat = a.reshape(a.shape[0], a.shape[1], a.shape[2], -1)  # (B,25,16,1024)
        with np.errstate(all="ignore"):
            annual = np.nanmean(flat, axis=3)                     # (B,25,16)
            f = np.concatenate([np.nanmean(annual, 1), np.nanstd(annual, 1), np.nanmean(np.nanstd(flat, axis=3), 1)], 1)
        out.append(f)
    return np.concatenate(out).astype(np.float32)


def main():
    F = {}
    for z in ZONES:
        for s in SPLITS:
            p = CACHE / f"feat48_{z}_{s}.npy"
            if not p.exists():
                np.save(p, feats(load_split(z, s)[0]))
            F[(z, s)] = np.load(p)
    names = ["rf", "xgb" if XGB else "hgb"]
    for src in ZONES:
        _, ytr, _ = load_split(src, "train", mmap=True)
        Xtr = F[(src, "train")]
        med = np.nanmedian(Xtr, axis=0)
        fill = lambda X: np.where(np.isnan(X), med, X)
        for seed in SEEDS:
            for name in names:
                od = RESULTS / name / src
                od.mkdir(parents=True, exist_ok=True)
                if name == "rf":
                    m = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, max_features="sqrt", n_jobs=-1, random_state=seed)
                    m.fit(fill(Xtr), ytr); prep = fill
                elif name == "xgb":
                    m = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                      eval_metric="logloss", random_state=seed, n_jobs=8)
                    m.fit(Xtr, ytr); prep = lambda X: X
                else:
                    m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=seed)
                    m.fit(Xtr, ytr); prep = lambda X: X
                scores = {}
                for t in ZONES:
                    for s in ("val", "test"):
                        _, y, d = load_split(t, s)
                        scores[(t, s)] = (y, m.predict_proba(prep(F[(t, s)]))[:, 1], d)
                res = save_eval(od, src, seed, scores)
                dump(res, od / f"metrics_seed{seed}.json")
                print(f"[{name}] {src} seed {seed}: test " + "  ".join(f"{t}={res[t]['test']['auc']:.4f}" for t in ZONES))


if __name__ == "__main__":
    main()
