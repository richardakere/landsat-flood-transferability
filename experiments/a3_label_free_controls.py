#!/usr/bin/env python3
"""A3 - Label-free normalisation controls for zero-shot transfer (GPU, inference only).

For each frozen source checkpoint and each other target zone, four conditions are scored
on the unchanged target TEST patches:
  zeroshot      source scaler, source BN statistics       (must reproduce the frozen matrix)
  target_scale  scaler re-fitted on UNLABELLED target-train patches
  adabn         source scaler, BN running statistics re-estimated on unlabelled target patches
  both          target scaler + AdaBN

Unlabelled patches are drawn uniformly at random inside the target zone's TRAINING blocks
(16-pixel guard), without looking at labels, so the class mix is whatever the landscape has.

Usage:
  python a3_label_free_controls.py --sources Kogi,Anambra,Sokoto,Borno --n-unlabelled 1000
Output: results_revision/A3_label_free/{source}_to_{target}.json, preds npz, summary.json
"""
import argparse
import copy
import json

import numpy as np
import torch
import torch.nn as nn

import train_static_transfer_v4 as T
from rev_common import (ZONES, SEEDS, HALF, STATIC, STATIC_PRED, load_rows, split_blocks, raster_profile,
                        make_blocks, summarise, outdir, dump)


def args_():
    p = argparse.ArgumentParser()
    p.add_argument("--sources", default=",".join(ZONES))
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    p.add_argument("--n-unlabelled", type=int, default=1000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="cuda")
    p.add_argument("--sample-seed", type=int, default=2026)
    return p.parse_args()


def random_unlabelled_centres(zone, n, seed):
    prof = raster_profile(zone)
    blocks = make_blocks(prof["H"], prof["W"])
    ids = split_blocks(zone)["train"]
    rng = np.random.default_rng(seed)
    areas = np.array([(blocks[b]["r1"] - blocks[b]["r0"] - 2 * HALF) * (blocks[b]["c1"] - blocks[b]["c0"] - 2 * HALF) for b in ids], float)
    pick = rng.choice(len(ids), size=n, p=areas / areas.sum())
    out = []
    for k in pick:
        g = blocks[ids[k]]
        out.append((int(rng.integers(g["r0"] + HALF, g["r1"] - HALF)), int(rng.integers(g["c0"] + HALF, g["c1"] - HALF))))
    return out


def read_raw(zone, centres):
    reader = T.RasterSequenceReader(zone)
    try:
        return [reader.read_sequence(r, c) for r, c in centres]
    finally:
        reader.close()


def fit_scaler(raw):
    s = np.zeros(T.N_BANDS); s2 = np.zeros(T.N_BANDS); n = np.zeros(T.N_BANDS)
    for x in raw:
        for b in range(T.N_BANDS):
            v = x[:, b][np.isfinite(x[:, b]) & (x[:, b] != T.NODATA)].astype(np.float64)
            s[b] += v.sum(); s2[b] += (v * v).sum(); n[b] += v.size
    if np.any(n == 0):
        raise RuntimeError("empty band in unlabelled target sample")
    m = s / n
    return m, np.sqrt(np.maximum(s2 / n - m * m, 1e-12))


def norm_batch(raw_list, mean, std):
    return torch.from_numpy(np.stack([T.normalize_inplace(x.copy(), mean, std) for x in raw_list]))


def adabn(model, raw_unl, mean, std, batch, device):
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.reset_running_stats()
            mod.momentum = None          # cumulative average over all batches
    m.eval()
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.train()
    with torch.no_grad():
        for i in range(0, len(raw_unl), batch):
            m(norm_batch(raw_unl[i:i + batch], mean, std).to(device))
    m.eval()
    return m


def score(models, target, rows, scalers, batch, device):
    """models: {cond: {seed: model}}, scalers: {cond: (mean,std)} -> {cond: {seed: probs}}"""
    reader = T.RasterSequenceReader(target)
    preds = {c: {s: [] for s in ms} for c, ms in models.items()}
    try:
        for i in range(0, len(rows), batch):
            raw = [reader.read_sequence(r["row"], r["col"]) for r in rows[i:i + batch]]
            for cond, ms in models.items():
                xb = norm_batch(raw, *scalers[cond]).to(device)
                with torch.no_grad():
                    for seed, m in ms.items():
                        preds[cond][seed].append(m(xb).cpu().numpy())
            if (i // batch) % 20 == 0:
                print(f"    {target}: {min(i + batch, len(rows))}/{len(rows)}")
    finally:
        reader.close()
    return {c: {s: np.concatenate(v) for s, v in d.items()} for c, d in preds.items()}


def main():
    a = args_()
    dev = torch.device(a.device)
    seeds = [int(s) for s in a.seeds.split(",")]
    od = outdir("A3_label_free")
    summary = {}
    unl_cache = {}
    for source in a.sources.split(","):
        sc = json.load((STATIC / source / "scaler_source_train.json").open())
        s_mean, s_std = np.asarray(sc["mean"]), np.asarray(sc["std"])
        base = {}
        for seed in seeds:
            m = T.CNNLSTM().to(dev)
            m.load_state_dict(torch.load(STATIC_PRED / source / f"model_seed{seed}.pt", map_location="cpu"))
            m.eval()
            base[seed] = m
        for target in ZONES:
            if target == source:
                continue
            print(f"\n=== {source} -> {target}")
            if target not in unl_cache:
                cen = random_unlabelled_centres(target, a.n_unlabelled, a.sample_seed)
                raw = read_raw(target, cen)
                unl_cache[target] = (raw, fit_scaler(raw), cen)
            raw_unl, (t_mean, t_std), cen = unl_cache[target]
            models = {
                "zeroshot": base,
                "target_scale": base,
                "adabn": {s: adabn(m, raw_unl, s_mean, s_std, a.batch, dev) for s, m in base.items()},
                "both": {s: adabn(m, raw_unl, t_mean, t_std, a.batch, dev) for s, m in base.items()},
            }
            scalers = {"zeroshot": (s_mean, s_std), "target_scale": (t_mean, t_std),
                       "adabn": (s_mean, s_std), "both": (t_mean, t_std)}
            rows = load_rows(target, "test")
            y = np.array([r["label"] for r in rows], dtype=np.uint8)
            preds = score(models, target, rows, scalers, a.batch, dev)
            entry = {"n_unlabelled": len(cen), "target_scaler_mean": t_mean.tolist(), "target_scaler_std": t_std.tolist()}
            for cond, d in preds.items():
                mets = {s: T.compute_metrics(y.astype(np.float32), p.astype(np.float32)) for s, p in d.items()}
                entry[cond] = {"per_seed": {str(s): v for s, v in mets.items()},
                               "auc": summarise([mets[s]["auc"] for s in seeds]),
                               "ap": summarise([mets[s]["ap"] for s in seeds])}
                for s, p in d.items():
                    np.savez_compressed(od / f"pred_{cond}_{source}_to_{target}_seed{s}.npz", y=y, p=p.astype(np.float32))
            frozen = json.load((STATIC / source / "results.json").open())["targets"][target]
            entry["zeroshot_check_max_abs_diff"] = max(abs(entry["zeroshot"]["per_seed"][str(s)]["auc"] - frozen[str(s)]["auc"]) for s in seeds)
            dump(entry, od / f"{source}_to_{target}.json")
            summary[f"{source}->{target}"] = {c: entry[c]["auc"]["mean"] for c in preds} | {"check": entry["zeroshot_check_max_abs_diff"]}
            print("   ", {k: round(v, 4) for k, v in summary[f"{source}->{target}"].items()})
    dump(summary, od / "summary.json")


if __name__ == "__main__":
    main()
