#!/usr/bin/env python3
"""Scaling factorial: cnnlstm_hls (CNN-LSTM + fixed HLS optical scaling) and scratch_srcscale (random-weight Prithvi + source-zone optical scaling)."""
import argparse, json, sys
import numpy as np
import torch
import bench_prithvi as BP
import bench_common as BC
from bench_common import BASE, ZONES

OUT = BASE / "results_bench_variants"
SEEDS = [42, 123, 456, 789, 2024]


def run_scratch_srcscale(extra):
    BP.RESULTS = OUT / "scratch_srcscale"
    orig_adamw = torch.optim.AdamW
    def adamw(params, **kw):
        if isinstance(params, list) and params and isinstance(params[0], dict):
            params[0]["lr"] = 1e-4
        return orig_adamw(params, **kw)
    torch.optim.AdamW = adamw
    holder = {}
    orig_fit = BP.fit_scaler
    def fit(x):
        m, sd = orig_fit(x)
        holder["m"], holder["sd"] = m[:6].copy(), sd[:6].copy()
        return m, sd
    BP.fit_scaler = fit
    class SourceScaledOptical(BP.Optical):
        def __call__(self, a):
            x = np.asarray(a[:, self.yi, :6], dtype=np.float32)
            x = (x - holder["m"][None, None, :, None, None]) / holder["sd"][None, None, :, None, None]
            x[~np.isfinite(x)] = 0.0
            t = torch.from_numpy(x).permute(0, 2, 1, 3, 4)
            if self.up > 1:
                B, C, Tn, H, W = t.shape
                t = torch.nn.functional.interpolate(t.reshape(B, C * Tn, H, W), scale_factor=self.up, mode="bilinear",
                                                    align_corners=False).reshape(B, C, Tn, H * self.up, W * self.up)
            return t
    BP.Optical = SourceScaledOptical
    sys.argv = ["bench_prithvi.py", "--mode", "finetune", "--aux", "--random-init"] + extra
    BP.main()


def run_cnnlstm_hls(extra):
    import bench_train as BT
    BT.RESULTS = OUT / "cnnlstm_hls"
    orig_fit = BT.fit_scaler
    sc, off, _ = BP.detect_scale(BC.load_split(ZONES[0], "train")[0])
    def fit(x):
        m, sd = orig_fit(x)
        m, sd = m.copy(), sd.copy()
        m[:6] = (BP.HLS_MEAN - off) / sc
        sd[:6] = BP.HLS_STD / sc
        return m, sd
    BT.fit_scaler = fit
    sys.argv = ["bench_train.py", "--model", "cnnlstm"] + extra
    BT.main()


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
                         wh=np.mean([hard[(z, z)] for z in ZONES]), th=np.mean([hard[(a, b)] for a in ZONES for b in ZONES if a != b]),
                         worst=min(tr), below=int(sum(v < 0.5 for v in tr)),
                         m={f"{a}->{b}": auc[(a, b)] for a in ZONES for b in ZONES}))
    o = {k: float(np.mean([r[k] for r in rows])) for k in ("within", "transfer", "wh", "th", "worst")}
    o["transfer_sd"] = float(np.std([r["transfer"] for r in rows], ddof=1))
    o["below"] = int(sum(r["below"] for r in rows))
    o["matrix"] = {k: round(float(np.mean([r["m"][k] for r in rows])), 3) for k in rows[0]["m"]}
    return o


def summarise():
    runs = {"prithvi_pretrained_hls (reference)": BASE / "results_bench/prithvi_finetune_aux",
            "prithvi_scratch_hls": OUT / "scratch/prithvi_finetune_aux",
            "prithvi_scratch_srcscale": OUT / "scratch_srcscale/prithvi_finetune_aux",
            "cnnlstm_srcscale (reference)": BASE / "results_bench/cnnlstm",
            "cnnlstm_hls": OUT / "cnnlstm_hls/cnnlstm",
            "prithvi_pre2019": OUT / "pre2019/prithvi_finetune_aux"}
    S = {k: stats(v) for k, v in runs.items()}
    json.dump(S, open(OUT / "summary_factorial.json", "w"), indent=1)
    for k, v in S.items():
        print(f"{k:36s} " + ("incomplete" if v is None else
              f"within {v['within']:.4f}  transfer {v['transfer']:.4f} (sd {v['transfer_sd']:.4f})  hard {v['wh']:.4f}/{v['th']:.4f}  worst {v['worst']:.4f}  below0.5 {v['below']}/60"))
    for k in ("prithvi_scratch_srcscale", "cnnlstm_hls"):
        if S[k]:
            print(k, S[k]["matrix"])
    print("wrote", OUT / "summary_factorial.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["cnnlstm_hls", "scratch_srcscale"])
    p.add_argument("--summarise", action="store_true")
    a, extra = p.parse_known_args()
    if a.summarise:
        summarise()
    elif a.variant == "cnnlstm_hls":
        run_cnnlstm_hls(extra)
    else:
        run_scratch_srcscale(extra)
