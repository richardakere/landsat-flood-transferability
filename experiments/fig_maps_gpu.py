#!/usr/bin/env python3
"""Full-zone maps needed for the new map figures (GPU).

Jobs (name = model:source:target):
  prithvi:Sokoto:Sokoto      home-zone Prithvi map for Sokoto (the other three already exist)
  prithvi:Kogi:Sokoto  prithvi:Anambra:Sokoto  prithvi:Kogi:Borno  prithvi:Anambra:Borno
                             transferred Prithvi maps (source models, source scaler, unchanged)
  cnnlstm:<src>:{Sokoto,Borno} for src in {home, Kogi, Anambra}
                             the same maps from the benchmark CNN-LSTM checkpoints
Every map averages the five benchmark seeds on Richard's 32-px inference lattice (valid_patch_grid).
Output: results_fig_maps/{model}/{src}_to_{tgt}/susceptibility_seed*.tif + susceptibility_mean.tif
Usage:
  CUDA_VISIBLE_DEVICES=0 python -u fig_maps_gpu.py --jobs prithvi:Sokoto:Sokoto,prithvi:Kogi:Sokoto,prithvi:Anambra:Sokoto
  CUDA_VISIBLE_DEVICES=1 python -u fig_maps_gpu.py --jobs prithvi:Kogi:Borno,prithvi:Anambra:Borno,cnnlstm
  (the word 'cnnlstm' alone expands to all six CNN-LSTM jobs). Finished jobs are skipped.
"""
import argparse

import numpy as np
import torch

import train_static_transfer_v4 as T
from build_impact_susceptibility_v4 import valid_patch_grid
from bench_common import BASE, RESULTS, YEARS, load_split, fit_scaler, normalise
from prithvi_maps_iom import SEEDS, NODATA, YEARS5, write_maps

OUT = BASE / "results_fig_maps"
CNN_JOBS = [f"cnnlstm:{s}:{t}" for t in ("Sokoto", "Borno") for s in (t, "Kogi", "Anambra")]


def parse(jobs):
    out = []
    for j in jobs.split(","):
        out += CNN_JOBS if j == "cnnlstm" else [j]
    return [tuple(j.split(":")) for j in out]


def run_job(model, src, tgt, a, dev, mod):
    od = OUT / model / f"{src}_to_{tgt}"
    if (od / "susceptibility_mean.tif").exists():
        print("done, skipping", od); return
    rows, cols, centres, usable, transform, crs = valid_patch_grid(tgt)
    xs = load_split(src, "train")[0]
    mean, std = fit_scaler(xs)                       # source scaler, as in zero-shot transfer
    nets = {}
    if model == "prithvi":
        import bench_prithvi as BP
        yi = [YEARS.index(y) for y in YEARS5]
        sc = BP.detect_scale(xs)
        view = BP.Optical(yi, sc[0], sc[1], 2)
        for s in SEEDS:
            ck = torch.load(RESULTS / "prithvi_finetune_aux" / src / f"model_seed{s}.pt", map_location="cpu")
            enc = BP.build_encoder(mod, len(yi), 64, None, True, a.small); enc.load_state_dict(ck["encoder"])
            head = BP.Head(2 * enc.cls_token.shape[-1] + 20); head.load_state_dict(ck["head"])
            nets[s] = (enc.to(dev).eval(), head.to(dev).eval())

        def score(x):
            xo = view(x).to(dev); ax = torch.from_numpy(BP.aux_feats(x, mean, std)).to(dev)
            return {s: torch.sigmoid(h(torch.cat([BP.embed(e, xo), ax], 1))).cpu().numpy() for s, (e, h) in nets.items()}
    else:
        from bench_train import CNNLSTMWrap
        for s in SEEDS:
            m = CNNLSTMWrap(); m.load_state_dict(torch.load(RESULTS / "cnnlstm" / src / f"model_seed{s}.pt", map_location="cpu"))
            nets[s] = m.to(dev).eval()

        def score(x):
            xb = torch.from_numpy(normalise(x, mean, std)).to(dev)
            return {s: m(xb).cpu().numpy().reshape(-1) for s, m in nets.items()}

    maps = {s: np.full(usable.shape, NODATA, np.float32) for s in SEEDS}
    reader = T.RasterSequenceReader(tgt)
    try:
        for st in range(0, len(centres), a.batch):
            cur = centres[st:st + a.batch]
            x = np.stack([reader.read_sequence(int(rows[i]), int(cols[j])) for i, j in cur])
            x[(~np.isfinite(x)) | (x == T.NODATA)] = np.nan
            with torch.no_grad():
                ps = score(x)
            for s, p in ps.items():
                for (i, j), v in zip(cur, p.reshape(-1)):
                    maps[s][i, j] = float(v)
            if (st // a.batch) % 100 == 0:
                print(f"  {model} {src}->{tgt}: {min(st + a.batch, len(centres)):,}/{len(centres):,}", flush=True)
    finally:
        reader.close()
    write_maps(od, maps, usable, transform, crs, len(centres))
    del nets; torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="cuda")
    p.add_argument("--code-path", default=None)
    p.add_argument("--small", action="store_true", help="testing only")
    a = p.parse_args()
    dev = torch.device(a.device)
    jobs = parse(a.jobs)
    mod = None
    if any(m == "prithvi" for m, _, _ in jobs):
        import bench_prithvi as BP
        mod = BP.load_prithvi_module(a.code_path)
    for model, src, tgt in jobs:
        print(f"===== {model}: {src} -> {tgt}", flush=True)
        run_job(model, src, tgt, a, dev, mod)


if __name__ == "__main__":
    main()
