#!/usr/bin/env python3
"""Recurrent vs novel post-2012 flooding with the selected instrument (Prithvi-EO-2.0 + aux), GPU.

Same protocol and files as the frozen V4 temporal experiment:
  training/validation centres  temporal_crossfit_index_v4/{zone}_trainval_centres.csv (per fold)
  evaluation patches           results_temporal_crossfit_v4/{zone}/eval_selection.csv (frozen, out-of-fold)
Inputs use only 2000-2011: Prithvi frames 2000, 2004, 2008, 2011; aux features from the 12 pre-2012 years.
Training: encoder lr 1e-5, head lr 1e-3, batch 8, early stopping on the fold's VAL split (patience 3, max 15).
Usage: CUDA_VISIBLE_DEVICES=0 python prithvi_temporal.py --zones Kogi,Borno,Sokoto
Output: results_prithvi_temporal/{zone}/fold{k}_seed{seed}.npz + summary.json
"""
import argparse
import csv
import json

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

import bench_prithvi as BP
import train_static_transfer_v4 as T
from bench_common import BASE, fit_scaler, set_seed, batches, dump

INDEX = BASE / "temporal_crossfit_index_v4"
EVAL = BASE / "results_temporal_crossfit_v4"
OUT = BASE / "results_prithvi_temporal"
PRE = list(range(2000, 2012))
FRAMES = [2000, 2004, 2008, 2011]


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_raw(zone, rows):
    reader = T.RasterSequenceReader(zone)
    try:
        out = np.empty((len(rows), len(PRE), 16, 32, 32), np.float16)
        for i, r in enumerate(rows):
            x = reader.read_sequence(int(r["row"]), int(r["col"]))[:len(PRE)]
            x[(~np.isfinite(x)) | (x == T.NODATA)] = np.nan
            out[i] = x
    finally:
        reader.close()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zones", default="Kogi,Borno,Sokoto")
    p.add_argument("--folds", default="0,1,2,3")
    p.add_argument("--seeds", default="42,123,456")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-epochs", type=int, default=15)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--code-path", default=None)
    p.add_argument("--ckpt-path", default=None)
    p.add_argument("--small", action="store_true", help="testing only")
    a = p.parse_args()
    dev = torch.device(a.device)
    mod = BP.load_prithvi_module(a.code_path)
    yi = [PRE.index(y) for y in FRAMES]
    seeds = [int(s) for s in a.seeds.split(",")]
    for zone in a.zones.split(","):
        od = OUT / zone; od.mkdir(parents=True, exist_ok=True)
        tv = read(INDEX / f"{zone}_trainval_centres.csv")
        ev = read(EVAL / zone / "eval_selection.csv")
        for fold in [int(k) for k in a.folds.split(",")]:
            todo = [s for s in seeds if not (od / f"fold{fold}_seed{s}.npz").exists()]
            if not todo:
                continue
            tr = [r for r in tv if int(r["fold"]) == fold and r["split"] == "train"]
            va = [r for r in tv if int(r["fold"]) == fold and r["split"] == "val"]
            te = [r for r in ev if int(r["fold"]) == fold]
            print(f"{zone} fold {fold}: train {len(tr)} val {len(va)} eval {len(te)}; reading rasters...")
            xtr, xva, xte = load_raw(zone, tr), load_raw(zone, va), load_raw(zone, te)
            ytr = np.array([int(r["label"]) for r in tr], np.float32)
            yva = np.array([int(r["label"]) for r in va], np.float32)
            sc = BP.detect_scale(xtr)
            view = BP.Optical(yi, sc[0], sc[1], 2)
            mean, std = fit_scaler(xtr)
            atr, ava, ate = (BP.aux_feats(x, mean, std) for x in (xtr, xva, xte))
            for seed in todo:
                set_seed(seed)
                enc = BP.build_encoder(mod, len(yi), 64, a.ckpt_path, False, a.small).to(dev)
                head = BP.Head(2 * enc.cls_token.shape[-1] + 20).to(dev)
                opt = torch.optim.AdamW([{"params": enc.parameters(), "lr": 1e-5}, {"params": head.parameters(), "lr": 1e-3}], weight_decay=0.05)
                rng = np.random.default_rng(seed)

                def score(x, ax):
                    enc.eval(); head.eval(); out = []
                    with torch.no_grad():
                        for i in range(0, len(x), 32):
                            z = BP.embed(enc, view(x[i:i + 32]).to(dev))
                            out.append(torch.sigmoid(head(torch.cat([z, torch.from_numpy(ax[i:i + 32]).to(dev)], 1))).cpu().numpy())
                    return np.concatenate(out)

                best, bad, state = -1, 0, None
                for ep in range(a.max_epochs):
                    enc.train(); head.train()
                    for idx in batches(len(xtr), a.batch, True, rng):
                        z = BP.embed(enc, view(xtr[idx]).to(dev))
                        loss = F.binary_cross_entropy_with_logits(head(torch.cat([z, torch.from_numpy(atr[idx]).to(dev)], 1)), torch.from_numpy(ytr[idx]).to(dev))
                        opt.zero_grad(set_to_none=True); loss.backward()
                        torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(head.parameters()), 1.0); opt.step()
                    auc = roc_auc_score(yva, score(xva, ava))
                    print(f"  {zone} fold {fold} seed {seed} epoch {ep + 1}: val AUC {auc:.4f}")
                    if auc > best + 1e-7:
                        best, bad = auc, 0
                        state = ({k: v.detach().cpu().clone() for k, v in enc.state_dict().items()},
                                 {k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
                    else:
                        bad += 1
                        if bad >= a.patience:
                            break
                enc.load_state_dict(state[0]); head.load_state_dict(state[1])
                pe = score(xte, ate)
                np.savez_compressed(od / f"fold{fold}_seed{seed}.npz", p=pe.astype(np.float32),
                                    row=np.array([int(r["row"]) for r in te]), col=np.array([int(r["col"]) for r in te]),
                                    label=np.array([int(r["label"]) for r in te]), group=np.array([r["eval_group"] for r in te]),
                                    best_val=best)
                del enc, head, opt; torch.cuda.empty_cache()
    summarise(a.zones.split(","), seeds)


def summarise(zones, seeds):
    S = {}
    for zone in zones:
        od = OUT / zone
        per = {g: {"auc": [], "ap": []} for g in ("recurrent", "novel")}
        for seed in seeds:
            parts = [np.load(f) for f in sorted(od.glob(f"fold*_seed{seed}.npz"))]
            if len(parts) != 4:
                continue
            p = np.concatenate([d["p"] for d in parts]); y = np.concatenate([d["label"] for d in parts]); g = np.concatenate([d["group"] for d in parts])
            for grp in per:
                m = g == grp
                per[grp]["auc"].append(roc_auc_score(y[m], p[m])); per[grp]["ap"].append(average_precision_score(y[m], p[m]))
        S[zone] = {grp: {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "n_seeds": len(v)}
                         for k, v in d.items()} for grp, d in per.items() if d["auc"]}
        if S[zone]:
            print(f"{zone}: recurrent AUC {S[zone]['recurrent']['auc']['mean']:.4f}  novel AUC {S[zone]['novel']['auc']['mean']:.4f}  "
                  f"(AP {S[zone]['recurrent']['ap']['mean']:.4f} / {S[zone]['novel']['ap']['mean']:.4f})")
    dump(S, OUT / "summary.json")


if __name__ == "__main__":
    main()
