#!/usr/bin/env python3
"""Few-shot target adaptation with the selected instrument (fine-tuned Prithvi-EO-2.0 + aux), GPU.

Starting points: the benchmark's source-trained checkpoints results_bench/prithvi_finetune_aux/{src}/model_seed{seed}.pt
Target supervision: the same deterministic nested N-shot subsets as the original few-shot study
(N = 50, 100, 200, 400; N/2 flood + N/2 non-flood, from target TRAIN blocks only).
Conditions
  full         source model, all parameters updated (encoder lr 1e-5, head lr 1e-3)
  head         source model, encoder frozen, head updated (lr 1e-3)
  target_only  pretrained Prithvi (no source training) + fresh head, trained on the N target patches only
               (does not depend on the source, so it is run once per target)
Fixed 20 epochs, batch 8, no early stopping; target TEST used only for the final score.
Aux features use the source-train scaler for full/head and the N-patch scaler for target_only.
Usage:
  CUDA_VISIBLE_DEVICES=0 python prithvi_fewshot.py --targets Kogi,Anambra
  CUDA_VISIBLE_DEVICES=1 python prithvi_fewshot.py --targets Sokoto,Borno
Output: results_prithvi_fewshot/{cond}/{src}_to_{tgt}_N{n}_seed{seed}.json (target_only: target_only/{tgt}_N{n}_seed{seed}.json)
"""
import argparse
import copy

import numpy as np
import torch
import torch.nn.functional as F

import bench_prithvi as BP
from bench_common import ZONES, RESULTS, BASE, YEARS, load_split, fit_scaler, set_seed, batches, metrics, dump
from a6_scratch_baseline import build_nested_shots
from rev_common import load_rows

OUT = BASE / "results_prithvi_fewshot"
SHOTS = [50, 100, 200, 400]
YEARS5 = [2000, 2006, 2012, 2018, 2024]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--targets", default=",".join(ZONES))
    p.add_argument("--seeds", default="42,123,456")
    p.add_argument("--shots", default=",".join(map(str, SHOTS)))
    p.add_argument("--conditions", default="full,head,target_only")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--code-path", default=None)
    p.add_argument("--ckpt-path", default=None, help="pretrained Prithvi weights (target_only); default HF download")
    p.add_argument("--small", action="store_true", help="testing only")
    a = p.parse_args()
    dev = torch.device(a.device)
    seeds = [int(s) for s in a.seeds.split(",")]
    shots = [int(s) for s in a.shots.split(",")]
    conds = a.conditions.split(",")
    yi = [YEARS.index(y) for y in YEARS5]
    mod = BP.load_prithvi_module(a.code_path)
    sc = BP.detect_scale(load_split(ZONES[0], "train")[0])
    view = BP.Optical(yi, sc[0], sc[1], 2)
    print(f"optical scale: NIR median {sc[2]:.4f} -> x{sc[0]:g} {sc[1]:+g}")

    def train_eval(enc, head, xtr, ytr, atr, xte, yte, dte, ate, train_encoder, seed):
        set_seed(seed)
        params = ([{"params": enc.parameters(), "lr": 1e-5}] if train_encoder else []) + [{"params": head.parameters(), "lr": 1e-3}]
        for prm in enc.parameters():
            prm.requires_grad_(train_encoder)
        opt = torch.optim.AdamW(params, weight_decay=0.05)
        rng = np.random.default_rng(seed)
        for ep in range(a.epochs):
            enc.train(train_encoder); head.train()
            for idx in batches(len(xtr), a.batch, True, rng):
                z = BP.embed(enc, view(xtr[idx]).to(dev))
                logit = head(torch.cat([z, torch.from_numpy(atr[idx]).to(dev)], 1))
                opt.zero_grad(set_to_none=True)
                F.binary_cross_entropy_with_logits(logit, torch.from_numpy(ytr[idx]).to(dev)).backward()
                opt.step()
        enc.eval(); head.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(xte), 32):
                z = BP.embed(enc, view(xte[i:i + 32]).to(dev))
                out.append(torch.sigmoid(head(torch.cat([z, torch.from_numpy(ate[i:i + 32]).to(dev)], 1))).cpu().numpy())
        return metrics(yte, np.concatenate(out), dte)

    for tgt in a.targets.split(","):
        xtr_all, ytr_all, _ = load_split(tgt, "train")
        xtr_all = np.asarray(xtr_all)
        xte, yte, dte = load_split(tgt, "test")
        xte = np.asarray(xte)
        rows = load_rows(tgt, "train")
        for seed in seeds:
            nested = build_nested_shots(rows, shots, seed)
            # ---------- target_only (no source)
            if "target_only" in conds:
                od = OUT / "target_only"; od.mkdir(parents=True, exist_ok=True)
                for n in shots:
                    f = od / f"{tgt}_N{n}_seed{seed}.json"
                    if f.exists():
                        continue
                    idx = nested[n]
                    mean, std = fit_scaler(xtr_all[idx])
                    enc = BP.build_encoder(mod, len(yi), 64, a.ckpt_path, False, a.small).to(dev)
                    head = BP.Head(2 * enc.cls_token.shape[-1] + 20).to(dev)
                    m = train_eval(enc, head, xtr_all[idx], ytr_all[idx], BP.aux_feats(xtr_all[idx], mean, std),
                                   xte, yte, dte, BP.aux_feats(xte, mean, std), True, seed)
                    dump({"condition": "target_only", "target": tgt, "N": n, "seed": seed, "test": m}, f)
                    print(f"[target_only] {tgt} N={n} seed={seed}: AUC {m['auc']:.4f}")
                    del enc, head; torch.cuda.empty_cache()
            # ---------- adaptation from each source
            for src in ZONES:
                if src == tgt:
                    continue
                ck = torch.load(RESULTS / "prithvi_finetune_aux" / src / f"model_seed{seed}.pt", map_location="cpu")
                smean, sstd = fit_scaler(load_split(src, "train")[0])
                ate = BP.aux_feats(xte, smean, sstd)
                for n in shots:
                    idx = nested[n]
                    atr = BP.aux_feats(xtr_all[idx], smean, sstd)
                    for cond in [c for c in conds if c in ("full", "head")]:
                        od = OUT / cond; od.mkdir(parents=True, exist_ok=True)
                        f = od / f"{src}_to_{tgt}_N{n}_seed{seed}.json"
                        if f.exists():
                            continue
                        enc = BP.build_encoder(mod, len(yi), 64, None, True, a.small)
                        enc.load_state_dict(ck["encoder"]); enc.to(dev)
                        head = BP.Head(2 * enc.cls_token.shape[-1] + 20)
                        head.load_state_dict(ck["head"]); head.to(dev)
                        m = train_eval(enc, head, xtr_all[idx], ytr_all[idx], atr, xte, yte, dte, ate, cond == "full", seed)
                        dump({"condition": cond, "source": src, "target": tgt, "N": n, "seed": seed, "test": m}, f)
                        print(f"[{cond}] {src}->{tgt} N={n} seed={seed}: AUC {m['auc']:.4f}")
                        del enc, head; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
