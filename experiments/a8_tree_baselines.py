#!/usr/bin/env python3
"""A8 - Random-forest and gradient-boosting reference models on per-patch summary features (CPU).

Features per patch (48): for each of the 16 bands, over valid pixels of all 25 years:
  mean, temporal SD of the annual patch means, mean within-year spatial SD.
Missing values (-9999 / non-finite) are ignored; a band with no valid pixels gives NaN,
which is then imputed with the SOURCE-TRAIN median (RF) or handled natively (XGBoost).

Same source TRAIN patches, same target TEST patches, five seeds, full 4x4 matrix.
Usage: python a8_tree_baselines.py            (features are cached after the first run)
Output: results_revision/A8_trees/summary.json, features_{zone}.npz
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

import train_static_transfer_v4 as T
from rev_common import ZONES, SEEDS, load_rows, auc, ap, summarise, outdir, dump

try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except Exception:
    HAVE_XGB = False


def features(x):
    f = []
    for b in range(T.N_BANDS):
        xb = x[:, b].astype(np.float64)
        xb[~np.isfinite(xb) | (xb == T.NODATA)] = np.nan
        with np.errstate(all="ignore"):
            annual = np.nanmean(xb.reshape(xb.shape[0], -1), axis=1)
            f += [np.nanmean(xb), np.nanstd(annual), np.nanmean(np.nanstd(xb.reshape(xb.shape[0], -1), axis=1))]
    return np.array(f, dtype=np.float32)


def zone_features(zone, od):
    p = od / f"features_{zone}.npz"
    if p.exists():
        d = np.load(p)
        return {k: (d[f"X_{k}"], d[f"y_{k}"]) for k in ("train", "test")}
    out = {}
    reader = T.RasterSequenceReader(zone)
    try:
        for split in ("train", "test"):
            rows = load_rows(zone, split)
            X = np.stack([features(reader.read_sequence(r["row"], r["col"])) for r in rows])
            y = np.array([r["label"] for r in rows])
            out[split] = (X, y)
            print(f"  features {zone} {split}: {X.shape}")
    finally:
        reader.close()
    np.savez_compressed(p, X_train=out["train"][0], y_train=out["train"][1], X_test=out["test"][0], y_test=out["test"][1])
    return out


def models(seed):
    m = {"rf": RandomForestClassifier(n_estimators=500, min_samples_leaf=2, max_features="sqrt", n_jobs=-1, random_state=seed)}
    if HAVE_XGB:
        m["xgb"] = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                 eval_metric="logloss", random_state=seed, n_jobs=8)
    else:
        m["hgb"] = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=seed)
    return m


def main():
    od = outdir("A8_trees")
    F = {z: zone_features(z, od) for z in ZONES}
    res = {}
    for s in ZONES:
        Xtr, ytr = F[s]["train"]
        med = np.nanmedian(Xtr, axis=0)
        for seed in SEEDS:
            for name, m in models(seed).items():
                fill = (lambda X: np.where(np.isnan(X), med, X)) if name == "rf" else (lambda X: X)
                m.fit(fill(Xtr), ytr)
                for t in ZONES:
                    Xte, yte = F[t]["test"]
                    p = m.predict_proba(fill(Xte))[:, 1]
                    res.setdefault(name, {}).setdefault(f"{s}->{t}", {"auc": [], "ap": []})
                    res[name][f"{s}->{t}"]["auc"].append(auc(yte, p))
                    res[name][f"{s}->{t}"]["ap"].append(ap(yte, p))
        print(s, "done")
    out = {"have_xgboost": HAVE_XGB, "models": {}}
    for name, d in res.items():
        out["models"][name] = {k: {"auc": summarise(v["auc"]), "ap": summarise(v["ap"])} for k, v in d.items()}
        print(f"\n{name} AUC matrix (rows = source)")
        for s in ZONES:
            print(f"{s:8s}", "  ".join(f"{out['models'][name][f'{s}->{t}']['auc']['mean']:.4f}" for t in ZONES))
    dump(out, od / "summary.json")


if __name__ == "__main__":
    main()
