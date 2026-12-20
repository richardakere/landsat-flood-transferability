#!/usr/bin/env python3
"""A4 - (a) AUC against near-floodplain negatives; (b) distance-to-earlier-extent baseline (CPU).

(a) For every source->target cell (saved zero-shot predictions), AUC is recomputed using all
    test positives but only those test negatives whose patch centre lies within D km of a
    mapped flood pixel of the target's static GFD union (D = 1, 2, 5 km). Shows whether the
    high within-zone AUC and the transfer pattern survive when easy upland negatives are removed.
(b) Temporal: rank the frozen recurrent/novel evaluation patches by distance from the patch centre
    to the nearest PRE-2012 flood pixel (closer = higher score). This is what the earlier map
    alone tells you; compare with the network's novel-location AUC.

Also reports how the GFD permanent-water question can be checked (see README).
Usage: python a4_hard_negatives_and_distance.py
Output: results_revision/A4_hard_negatives/summary.json
"""
import csv

import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt

from rev_common import (ZONES, SEEDS, LABELS, TLABELS, TEMPORAL, load_rows, load_pred, check_alignment,
                        auc, ap, summarise, outdir, dump)

DISTS_KM = [1, 2, 5]


def dist_to_flood(path):
    with rasterio.open(path) as r:
        a = r.read(1)
        res = abs(r.transform.a)
    flood = a == 1
    return distance_transform_edt(~flood) * res / 1000.0  # km


def main():
    od = outdir("A4_hard_negatives")
    out = {"hard_negative_auc": {}, "temporal_distance_baseline": {}}

    # (a) near-floodplain negatives
    for t in ZONES:
        D = dist_to_flood(LABELS / f"{t}_GFD_flood_label.tif")
        rows = load_rows(t, "test")
        d = np.array([D[r["row"], r["col"]] for r in rows])
        lab = np.array([r["label"] for r in rows])
        for s in ZONES:
            cell = {}
            for km in DISTS_KM:
                keep = (lab == 1) | (d <= km)
                vals, aps = [], []
                for seed in SEEDS:
                    y, p = load_pred(s, t, seed)
                    check_alignment(rows, y, f"{s}->{t}")
                    vals.append(auc(y[keep], p[keep])); aps.append(ap(y[keep], p[keep]))
                cell[f"within_{km}km"] = {"n_neg": int(((lab == 0) & keep).sum()), "auc": summarise(vals), "ap": summarise(aps)}
            out["hard_negative_auc"][f"{s}->{t}"] = cell
            print(f"{s}->{t}: " + "  ".join(f"<= {km} km: n_neg={cell[f'within_{km}km']['n_neg']} AUC={cell[f'within_{km}km']['auc']['mean']:.4f}" for km in DISTS_KM))
        del D

    # (b) temporal distance baseline
    for z in ["Kogi", "Borno", "Sokoto"]:
        D = dist_to_flood(TLABELS / f"{z}_GFD_pre2012.tif")
        with (TEMPORAL / z / "eval_selection.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        res = {}
        for g in ("recurrent", "novel"):
            sel = [r for r in rows if r["eval_group"] == g]
            y = np.array([int(r["label"]) for r in sel])
            score = -np.array([D[int(r["row"]), int(r["col"])] for r in sel])
            res[g] = {"n_pos": int(y.sum()), "n_neg": int((y == 0).sum()), "auc": auc(y, score), "ap": ap(y, score),
                      "neg_with_pre_flood_at_centre": int(sum(1 for r, yy in zip(sel, y) if yy == 0 and D[int(r["row"]), int(r["col"])] == 0))}
        out["temporal_distance_baseline"][z] = res
        print(f"{z} distance baseline: recurrent AUC={res['recurrent']['auc']:.4f}  novel AUC={res['novel']['auc']:.4f}")
        del D
    dump(out, od / "summary.json")


if __name__ == "__main__":
    main()
