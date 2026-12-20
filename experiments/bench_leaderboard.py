#!/usr/bin/env python3
"""Benchmark leaderboard. Selection uses VALIDATION blocks only; TEST is reported alongside.

For each model in results_bench/:
  val_within    mean within-zone AUC on source VAL blocks
  val_transfer  mean of the 12 cross-zone AUCs on target VAL blocks
  val_score     (val_within + val_transfer) / 2   <- selection criterion
  test_*        same on TEST blocks, plus near-floodplain AUC (negatives within 2 km of a mapped flood pixel)
  worst_test    weakest of the 12 test transfers; seed_sd = SD over seeds of the 12-transfer test mean
Usage: python bench_leaderboard.py
Output: results_bench/leaderboard.csv, leaderboard.json
"""
import csv
import json

import numpy as np

from bench_common import RESULTS, ZONES, dump


def collect(model_dir):
    per_seed = {}
    for src in ZONES:
        for f in sorted((model_dir / src).glob("metrics_seed*.json")):
            seed = f.stem.replace("metrics_seed", "")
            per_seed.setdefault(seed, {})[src] = json.load(f.open())
    return {s: v for s, v in per_seed.items() if len(v) == len(ZONES)}


def summarise(per_seed):
    def cell(m, s, t, split, key="auc"):
        return m[s][t][split].get(key, np.nan)
    rows = {k: [] for k in ["val_within", "val_transfer", "test_within", "test_transfer",
                            "test_within_hard2km", "test_transfer_hard2km", "worst_test"]}
    for m in per_seed.values():
        rows["val_within"].append(np.mean([cell(m, z, z, "val") for z in ZONES]))
        rows["val_transfer"].append(np.mean([cell(m, s, t, "val") for s in ZONES for t in ZONES if s != t]))
        rows["test_within"].append(np.mean([cell(m, z, z, "test") for z in ZONES]))
        tt = [cell(m, s, t, "test") for s in ZONES for t in ZONES if s != t]
        rows["test_transfer"].append(np.mean(tt)); rows["worst_test"].append(np.min(tt))
        rows["test_within_hard2km"].append(np.nanmean([cell(m, z, z, "test", "auc_hardneg_2km") for z in ZONES]))
        rows["test_transfer_hard2km"].append(np.nanmean([cell(m, s, t, "test", "auc_hardneg_2km") for s in ZONES for t in ZONES if s != t]))
    out = {k: float(np.mean(v)) for k, v in rows.items()}
    out["val_score"] = (out["val_within"] + out["val_transfer"]) / 2
    out["seed_sd_test_transfer"] = float(np.std(rows["test_transfer"], ddof=1)) if len(per_seed) > 1 else 0.0
    out["n_seeds"] = len(per_seed)
    # mean 4x4 test matrix
    out["test_matrix"] = {f"{s}->{t}": float(np.mean([m[s][t]["test"]["auc"] for m in per_seed.values()])) for s in ZONES for t in ZONES}
    return out


def main():
    board = {}
    for d in sorted(p for p in RESULTS.iterdir() if p.is_dir()):
        ps = collect(d)
        if ps:
            board[d.name] = summarise(ps)
    order = sorted(board, key=lambda k: -board[k]["val_score"])
    cols = ["val_score", "val_within", "val_transfer", "test_within", "test_transfer", "test_within_hard2km",
            "test_transfer_hard2km", "worst_test", "seed_sd_test_transfer", "n_seeds"]
    with (RESULTS / "leaderboard.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["rank", "model"] + cols)
        for i, k in enumerate(order, 1):
            w.writerow([i, k] + [round(board[k][c], 4) if isinstance(board[k][c], float) else board[k][c] for c in cols])
    dump({k: board[k] for k in order}, RESULTS / "leaderboard.json")
    print(f"{'rank':4s} {'model':22s} " + " ".join(f"{c[:14]:>14s}" for c in cols))
    for i, k in enumerate(order, 1):
        print(f"{i:<4d} {k:22s} " + " ".join(f"{board[k][c]:14.4f}" if isinstance(board[k][c], float) else f"{board[k][c]:14d}" for c in cols))
    print("\nSelection = highest val_score (validation blocks only). Report its TEST row once.")


if __name__ == "__main__":
    main()
