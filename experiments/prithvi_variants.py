#!/usr/bin/env python3
"""Review controls: pre2019 (no imagery after 2018) and scratch (random-weight Prithvi). See --summarise."""
import argparse, json, sys
import numpy as np
import torch
import bench_prithvi as BP
from bench_common import BASE, ZONES

OUT = BASE / "results_bench_variants"
SEEDS = [42, 123, 456, 789, 2024]
PRE_YEARS = "2000,2004,2009,2014,2018"
N_PRE = 19


def run(variant, extra):
    BP.RESULTS = OUT / variant
    argv = ["bench_prithvi.py", "--mode", "finetune", "--aux"] + extra
    if variant == "pre2019":
        orig = BP.aux_feats
        BP.aux_feats = lambda a, mean, std: orig(a[:, :N_PRE], mean, std)
        argv += ["--years", PRE_YEARS]
    elif variant == "scratch":
        argv += ["--random-init"]
        orig_adamw = torch.optim.AdamW
        def adamw(params, **kw):
            if isinstance(params, list) and params and isinstance(params[0], dict):
                params[0]["lr"] = 1e-4
            return orig_adamw(params, **kw)
        torch.optim.AdamW = adamw
    sys.argv = argv
    BP.main()


def summarise():
    def stats(root):
        rows = []
        for s in SEEDS:
            auc, hard = {}, {}
            for src in ZONES:
                f = root / src / f"metrics_seed{s}.json"
                if not f.exists():
                    return None
                d = json.load(open(f))
                for t in ZONES:
                    auc[(src, t)] = d[t]["test"]["auc"]; hard[(src, t)] = d[t]["test"]["auc_hardneg_2km"]
            tr = [auc[(a, b)] for a in ZONES for b in ZONES if a != b]
            rows.append(dict(within=np.mean([auc[(z, z)] for z in ZONES]), transfer=np.mean(tr),
                             within_hard2km=np.mean([hard[(z, z)] for z in ZONES]),
                             transfer_hard2km=np.mean([hard[(a, b)] for a in ZONES for b in ZONES if a != b]),
                             worst=min(tr), below_chance=int(sum(v < 0.5 for v in tr)),
                             matrix={f"{a}->{b}": auc[(a, b)] for a in ZONES for b in ZONES}))
        out = {k: float(np.mean([r[k] for r in rows])) for k in ("within", "transfer", "within_hard2km", "transfer_hard2km", "worst")}
        out["transfer_sd"] = float(np.std([r["transfer"] for r in rows], ddof=1))
        out["below_chance_runs"] = int(sum(r["below_chance"] for r in rows))
        out["matrix_mean"] = {k: float(np.mean([r["matrix"][k] for r in rows])) for k in rows[0]["matrix"]}
        return out
    S = {"reference_prithvi_finetune_aux": stats(BASE / "results_bench" / "prithvi_finetune_aux")}
    for v in ("pre2019", "scratch"):
        S[v] = stats(OUT / v / "prithvi_finetune_aux")
    OUT.mkdir(exist_ok=True)
    json.dump(S, open(OUT / "summary.json", "w"), indent=1)
    for k, v in S.items():
        if v is None:
            print(f"{k}: incomplete"); continue
        print(f"{k:32s} within {v['within']:.4f}  transfer {v['transfer']:.4f} (sd {v['transfer_sd']:.4f})  "
              f"hard {v['within_hard2km']:.4f}/{v['transfer_hard2km']:.4f}  worst {v['worst']:.4f}  below0.5 {v['below_chance_runs']}/60")
    for v in ("pre2019", "scratch"):
        if S[v]:
            print(v, {k: round(x, 3) for k, x in S[v]["matrix_mean"].items()})
    print("wrote", OUT / "summary.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["pre2019", "scratch"])
    p.add_argument("--summarise", action="store_true")
    a, extra = p.parse_known_args()
    summarise() if a.summarise else run(a.variant, extra)
