#!/usr/bin/env python3
"""Full-zone susceptibility maps + 2022 IOM association, with Bama recoded and an observed-extent baseline.

Steps (each can be run separately):
  maps     Prithvi-EO-2.0 + aux (the 5 benchmark within-zone models) applied on Richard's exact
           inference grid (32-px lattice, valid_patch_grid from build_impact_susceptibility_v4.py)
           -> results_external_impact_prithvi/{zone}/susceptibility_seed{s}.tif + susceptibility_mean.tif   [GPU]
  gfd      observed-extent baseline: fraction of GFD event-union flood pixels in each 32-px cell, written in the
           same format -> results_external_impact_gfd/{zone}/...   [CPU, minutes]
  iom      Richard's association script (akere_external_impact_v4.py) rerun for {cnnlstm, prithvi, gfd} maps,
           with Bama recoded to its own published count (7,932) in a copy of the IOM tables
           -> results_iom_revision/{name}/association_summary_v4.json (+ pooled scaled-rank summary)   [CPU]
Usage:
  CUDA_VISIBLE_DEVICES=0 python prithvi_maps_iom.py maps
  python prithvi_maps_iom.py gfd
  python prithvi_maps_iom.py iom
"""
import argparse
import json
import shutil
import sys

import numpy as np
import pandas as pd
import rasterio
import torch

from bench_common import BASE, RESULTS, YEARS, load_split, fit_scaler, dump

ZONES = ["Kogi", "Anambra", "Borno"]
SEEDS = [42, 123, 456, 789, 2024]
NODATA = -9999.0
YEARS5 = [2000, 2006, 2012, 2018, 2024]
MAPDIRS = {"cnnlstm": BASE / "results_external_impact_v4",
           "prithvi": BASE / "results_external_impact_prithvi",
           "gfd": BASE / "results_external_impact_gfd"}


def profile_for(usable, transform, crs):
    return {"driver": "GTiff", "height": usable.shape[0], "width": usable.shape[1], "count": 1, "dtype": "float32",
            "crs": crs, "transform": transform, "nodata": NODATA, "compress": "deflate", "predictor": 2}


def write_maps(zdir, maps, usable, transform, crs, n_expected):
    zdir.mkdir(parents=True, exist_ok=True)
    stack = np.stack([maps[s] for s in SEEDS])
    valid = usable & np.all(stack != NODATA, axis=0)
    if valid.sum() != n_expected:
        raise RuntimeError(f"incomplete coverage: {valid.sum()} vs {n_expected}")
    ens = np.full(usable.shape, NODATA, np.float32); ens[valid] = stack[:, valid].mean(0)
    prof = profile_for(usable, transform, crs)
    for s in SEEDS:
        with rasterio.open(zdir / f"susceptibility_seed{s}.tif", "w", **prof) as d:
            d.write(maps[s], 1)
    with rasterio.open(zdir / "susceptibility_mean.tif", "w", **prof) as d:
        d.write(ens, 1)
    print("wrote", zdir)


def cmd_maps(a):
    import bench_prithvi as BP
    import train_static_transfer_v4 as T
    from build_impact_susceptibility_v4 import valid_patch_grid
    dev = torch.device(a.device)
    mod = BP.load_prithvi_module(a.code_path)
    yi = [YEARS.index(y) for y in YEARS5]
    for zone in a.zones.split(","):
        rows, cols, centres, usable, transform, crs = valid_patch_grid(zone)
        xtr = load_split(zone, "train")[0]
        mean, std = fit_scaler(xtr)
        sc = BP.detect_scale(xtr)
        view = BP.Optical(yi, sc[0], sc[1], 2)
        models = {}
        for s in SEEDS:
            ck = torch.load(RESULTS / "prithvi_finetune_aux" / zone / f"model_seed{s}.pt", map_location="cpu")
            enc = BP.build_encoder(mod, len(yi), 64, None, True, a.small); enc.load_state_dict(ck["encoder"])
            head = BP.Head(2 * enc.cls_token.shape[-1] + 20); head.load_state_dict(ck["head"])
            models[s] = (enc.to(dev).eval(), head.to(dev).eval())
        maps = {s: np.full(usable.shape, NODATA, np.float32) for s in SEEDS}
        reader = T.RasterSequenceReader(zone)
        try:
            for st in range(0, len(centres), a.batch):
                cur = centres[st:st + a.batch]
                x = np.stack([reader.read_sequence(int(rows[i]), int(cols[j])) for i, j in cur])
                x[(~np.isfinite(x)) | (x == T.NODATA)] = np.nan
                xo = view(x).to(dev); ax = torch.from_numpy(BP.aux_feats(x, mean, std)).to(dev)
                with torch.no_grad():
                    for s, (enc, head) in models.items():
                        p = torch.sigmoid(head(torch.cat([BP.embed(enc, xo), ax], 1))).cpu().numpy()
                        for (i, j), v in zip(cur, p):
                            maps[s][i, j] = float(v)
                if (st // a.batch) % 100 == 0:
                    print(f"  {zone}: {min(st + a.batch, len(centres)):,}/{len(centres):,}", flush=True)
                if a.limit and st + a.batch >= a.limit:
                    print("limit reached (testing): no maps written"); break
        finally:
            reader.close()
        if not a.limit:
            write_maps(MAPDIRS["prithvi"] / zone, maps, usable, transform, crs, len(centres))
        del models; torch.cuda.empty_cache()


def cmd_gfd(a):
    from build_impact_susceptibility_v4 import valid_patch_grid
    for zone in a.zones.split(","):
        rows, cols, centres, usable, transform, crs = valid_patch_grid(zone)
        with rasterio.open(BASE / "labels_v4" / f"{zone}_GFD_flood_label.tif") as r:
            lab = r.read(1)
        nr, nc = usable.shape
        frac = (lab[:nr * 32, :nc * 32] == 1).reshape(nr, 32, nc, 32).mean(axis=(1, 3)).astype(np.float32)
        frac[~usable] = NODATA
        write_maps(MAPDIRS["gfd"] / zone, {s: frac for s in SEEDS}, usable, transform, crs, len(centres))


def recode_iom():
    src = BASE / "iom_validation"; dst = BASE / "iom_validation_recoded"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    f = dst / "iom_borno_2022.csv"
    df = pd.read_csv(f)
    key = df["lga"].astype(str).str.replace(r"[^A-Za-z]", "", regex=True).str.lower()
    if (key == "bayo").any():
        df = df[key != "bayo"]; key = key[key != "bayo"]
        print("Bayo row dropped (outside Borno extent)")
    old = float(df.loc[key == "bama", "affected"].iloc[0])
    df.loc[key == "bama", "affected"] = 7932
    df.to_csv(f, index=False)
    print(f"Bama affected recoded: {old:,.0f} -> 7,932")
    return dst


def scaled_pooled(csv_path, permutations=10000, seed=2026):
    """Pooled correlation of within-zone ranks scaled by n (rank/n), with within-zone permutation p."""
    from scipy.stats import spearmanr, rankdata
    d = pd.read_csv(csv_path)
    d = d[d["include_primary"].astype(str).str.lower().isin(["true", "1"])]
    rng = np.random.default_rng(seed)
    cols = [c for c in ("pop_model_covered", "exp_ensemble", "exp_gt05_ensemble") if c in d.columns]
    out = {}
    for c in cols:
        def stat(df):
            X, Y = [], []
            for _, g in df.groupby("zone"):
                X += list(rankdata(g[c]) / len(g)); Y += list(rankdata(g["affected"]) / len(g))
            return spearmanr(X, Y).statistic
        obs = stat(d); cnt = 0
        for _ in range(permutations):
            dd = d.copy()
            dd["affected"] = dd.groupby("zone")["affected"].transform(lambda s: rng.permutation(s.values))
            cnt += abs(stat(dd)) >= abs(obs) - 1e-12
        out[c] = {"rho": float(obs), "p": (cnt + 1) / (permutations + 1)}
    return out


def cmd_iom(a):
    import akere_external_impact_v4 as E
    E.IOM = recode_iom()
    for name in a.maps.split(","):
        E.MAPS = MAPDIRS[name]
        E.OUT = BASE / "results_iom_revision" / name
        sys.argv = ["akere_external_impact_v4.py", "--zones", "Kogi,Anambra,Borno", "--permutations", str(a.permutations)]
        print(f"\n===== IOM association: {name} maps ({E.MAPS})")
        E.main()
        csvp = E.OUT / "lga_exposure_all_matched_v4.csv"
        pooled = scaled_pooled(csvp, a.permutations)
        dump(pooled, E.OUT / "pooled_scaled_rank.json")
        print("pooled scaled-rank:", {k: (round(v['rho'], 3), round(v['p'], 4)) for k, v in pooled.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["maps", "gfd", "iom"])
    p.add_argument("--zones", default=",".join(ZONES))
    p.add_argument("--maps", default="cnnlstm,prithvi,gfd")
    p.add_argument("--permutations", type=int, default=10000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="cuda")
    p.add_argument("--code-path", default=None)
    p.add_argument("--small", action="store_true", help="testing only")
    p.add_argument("--limit", type=int, default=0, help="testing only: stop after N patches, write nothing")
    a = p.parse_args()
    {"maps": cmd_maps, "gfd": cmd_gfd, "iom": cmd_iom}[a.step](a)
