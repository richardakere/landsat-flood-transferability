#!/usr/bin/env python3
"""Experiments for the second (supervisor) review. Run from /data/workzone/akere/Project.

Permanent water (comment 1)
  perm-prep      align the GFD permanent-water layer (perm_water_src/{zone}_gfd_perm_water.tif, exported from GEE)
                 to each zone's label grid; relabel every existing patch with permanent-water pixels removed:
                   positive  = at least 6 flood pixels OUTSIDE permanent water
                   excluded  = patches whose area is >= 50% permanent water (open water, neither class)
                 -> perm_water_v4/{zone}_{split}_relabel.npz + perm_water_v4/summary.json            [CPU]
  perm-rescore   re-score the EXISTING test predictions of every model against the new labels (no retraining) [CPU]
  perm-train     retrain on the new labels and evaluate on the new labels, same splits and seeds:
                   --model prithvi  (selected model, GPU)  | cnnlstm (GPU) | trees (random forest + XGBoost, CPU)
Matched-input comparison (comment 3)
  matched        --variant cnnlstm_5f          CNN-LSTM, the same 5 frames as Prithvi, all 16 bands, zone scaling
                 --variant cnnlstm_matched_hls CNN-LSTM with exactly Prithvi's inputs: 5 frames x 6 reflectance bands
                                               (fixed HLS scaling) + the same 20 terrain/rain/index summaries
                 --variant cnnlstm_matched_zone as above with zone scaling of the reflectance bands       [GPU]
                 --variant cnnlstm_pre2019     CNN-LSTM with only the 2000-2018 frames (no imagery after the label period) [GPU]
Strictly historical maps (comment 2)
  iom-pre2019    maps from the five <=2018 Prithvi models (results_bench_variants/pre2019) for Kogi, Anambra, Borno,
                 then the same 2022 IOM association -> results_iom_revision/prithvi_pre2019/            [GPU, then CPU]
Discrimination / calibration / classification (comment 4)
  calib          from existing predictions: AUC, Brier, calibration error, mean score shift, F1 at 0.5,
                 F1 at the source-validation threshold and at the best possible threshold, within vs transfer, and
                 after local recalibration (threshold + Platt scaling) with 50 labelled target patches        [CPU]
  summarise      print every table and write results_review2/summary.json                                [CPU]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import bench_common as BC
from bench_common import BASE, ZONES, YEARS
from rev_common import load_rows

PW_SRC = BASE / "perm_water_src"
PW = BASE / "perm_water_v4"
OUT = BASE / "results_review2"
SEEDS = [int(x) for x in os.environ.get("REV2_SEEDS", "42,123,456,789,2024").split(",")]
HALF, MIN_POS, EXCL = 16, 6, 0.5
YI5 = [YEARS.index(y) for y in (2000, 2006, 2012, 2018, 2024)]


# ============================================================ permanent water
def perm_prep(_):
    import rasterio
    from rasterio.warp import reproject, Resampling
    from scipy.ndimage import distance_transform_edt
    PW.mkdir(exist_ok=True)
    S = {}
    for z in ZONES:
        src_f = PW_SRC / f"{z}_gfd_perm_water.tif"
        if not src_f.exists():
            sys.exit(f"missing {src_f}: export it from Earth Engine first (see README)")
        with rasterio.open(BASE / "labels_v4" / f"{z}_GFD_flood_label.tif") as r:
            lab = r.read(1); prof = r.profile; tr, crs = r.transform, r.crs; res = abs(tr.a)
        perm = np.zeros(lab.shape, np.uint8)
        with rasterio.open(src_f) as s:
            reproject(s.read(1), perm, src_transform=s.transform, src_crs=s.crs, dst_transform=tr, dst_crs=crs,
                      resampling=Resampling.nearest, src_nodata=None)
        perm = perm == 1
        prof.update(dtype="uint8", nodata=None, count=1, compress="deflate")
        with rasterio.open(PW / f"{z}_perm_water_aligned.tif", "w", **prof) as d:
            d.write(perm.astype(np.uint8), 1)
        flood = lab == 1
        nonperm = flood & ~perm
        ii_f = np.pad(nonperm.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        ii_p = np.pad(perm.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

        def win(ii, r, c):
            r0, r1, c0, c1 = r - HALF, r + HALF, c - HALF, c + HALF
            return int(ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0])
        dist = distance_transform_edt(~nonperm) * res / 1000.0
        zs = {"flood_pixels": int(flood.sum()), "flood_pixels_in_permanent_water": int((flood & perm).sum()),
              "share_of_flood_label_that_is_permanent_water": float((flood & perm).sum() / max(flood.sum(), 1))}
        for split in ("train", "val", "test"):
            rows = load_rows(z, split)
            y_old = np.array([r["label"] for r in rows], np.uint8)
            nf = np.array([win(ii_f, r["row"], r["col"]) for r in rows])
            pf = np.array([win(ii_p, r["row"], r["col"]) for r in rows]) / (4 * HALF * HALF)
            y_new = (nf >= MIN_POS).astype(np.uint8)
            keep = pf < EXCL
            d_new = np.array([dist[r["row"], r["col"]] for r in rows], np.float32)
            np.savez_compressed(PW / f"{z}_{split}_relabel.npz", y_old=y_old, y_new=y_new, keep=keep, dist_new=d_new, perm_frac=pf)
            zs[split] = {"patches": len(rows), "pos_old": int(y_old.sum()), "pos_new_kept": int((y_new & keep).sum()),
                         "neg_new_kept": int(((1 - y_new) & keep).sum()), "excluded_open_water": int((~keep).sum()),
                         "pos_to_neg": int(((y_old == 1) & (y_new == 0) & keep).sum())}
        S[z] = zs
        print(z, json.dumps(zs))
        del lab, perm, flood, nonperm, ii_f, ii_p, dist
    json.dump(S, open(PW / "summary.json", "w"), indent=1)
    print("wrote", PW / "summary.json")


def relabel(z, split):
    R = np.load(PW / f"{z}_{split}_relabel.npz")
    return R["y_old"], R["y_new"], R["keep"], R["dist_new"]


_ORIG_LOAD = BC.load_split
_LCACHE = {}


def load_split_nopw(zone, split, mmap=True):
    if (zone, split) not in _LCACHE:
        x, _, _ = _ORIG_LOAD(zone, split, mmap=True)
        _, y_new, keep, d_new = relabel(zone, split)
        k = np.where(keep)[0]
        _LCACHE[(zone, split)] = (np.asarray(x[k]), y_new[k].astype(np.float32), d_new[k])
    return _LCACHE[(zone, split)]


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


MODEL_DIRS = {
    "Prithvi-EO-2.0 fine-tuned": BASE / "results_bench/prithvi_finetune_aux",
    "Prithvi-EO-2.0 frozen + phys.": BASE / "results_bench/prithvi_probe_aux",
    "Prithvi-EO-2.0 frozen": BASE / "results_bench/prithvi_probe",
    "CNN-LSTM": BASE / "results_bench/cnnlstm", "Random forest": BASE / "results_bench/rf",
    "CNN-TAE": BASE / "results_bench/cnntae", "XGBoost": BASE / "results_bench/xgb", "ResNet": BASE / "results_bench/resnet",
    "Transformer, random weights": BASE / "results_bench_variants/scratch/prithvi_finetune_aux",
}


def perm_rescore(_):
    OUT.mkdir(exist_ok=True)
    S = {}
    for name, root in MODEL_DIRS.items():
        per = {"old_within": [], "old_transfer": [], "new_within": [], "new_transfer": [], "new_within_hard": [], "new_transfer_hard": []}
        ok = True
        for s in SEEDS:
            acc = {k: [] for k in per}
            for src in ZONES:
                for t in ZONES:
                    f = root / src / f"pred_test_{src}_to_{t}_seed{s}.npz"
                    if not f.exists():
                        ok = False; break
                    d = np.load(f); y, p = d["y"].astype(int), d["p"].astype(float)
                    y_old, y_new, keep, dn = relabel(t, "test")
                    assert len(y) == len(y_old) and (y == y_old).all(), f"row order mismatch {f}"
                    w = "within" if src == t else "transfer"
                    acc[f"old_{w}"].append(_auc(y, p))
                    yk, pk, dk = y_new[keep], p[keep], dn[keep]
                    acc[f"new_{w}"].append(_auc(yk, pk))
                    m = (yk == 1) | (dk <= 2.0)
                    acc[f"new_{w}_hard"].append(_auc(yk[m], pk[m]))
                if not ok:
                    break
            if not ok:
                break
            for k in per:
                per[k].append(np.nanmean(acc[k]))
        S[name] = {k: float(np.mean(v)) for k, v in per.items()} if ok else None
        print(f"{name:32s}", "incomplete" if not ok else
              "within {old_within:.3f} -> {new_within:.3f} | transfer {old_transfer:.3f} -> {new_transfer:.3f} | near-floodplain (new) {new_within_hard:.3f}/{new_transfer_hard:.3f}".format(**S[name]))
    json.dump(S, open(OUT / "perm_rescore.json", "w"), indent=1)


def perm_train(a, extra):
    out = OUT / "nopw"
    if a.model == "prithvi":
        import bench_prithvi as BP
        BP.load_split = load_split_nopw; BP.RESULTS = out
        sys.argv = ["bench_prithvi.py", "--mode", "finetune", "--aux"] + extra
        BP.main()
    elif a.model == "cnnlstm":
        import bench_train as BT
        BT.load_split = load_split_nopw; BT.RESULTS = out
        sys.argv = ["bench_train.py", "--model", "cnnlstm"] + extra
        BT.main()
    else:
        import bench_trees as BTr
        BTr.load_split = load_split_nopw; BTr.RESULTS = out
        BTr.CACHE = OUT / "trees_cache"; BTr.CACHE.mkdir(parents=True, exist_ok=True)
        BTr.main()


# ============================================================ matched inputs
class _Enc(nn.Module):
    def __init__(self, cin):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1))

    def forward(self, x):
        return self.net(x).flatten(1)


class CNNLSTMMatched(nn.Module):
    """Prithvi's inputs exactly: 5 frames x 6 reflectance bands + 20 summaries (packed in channel 7 of frame 0)."""
    logits = True

    def __init__(self):
        super().__init__()
        self.enc = _Enc(6)
        self.lstm = nn.LSTM(64, 128, batch_first=True)
        self.head = nn.Sequential(nn.Linear(148, 32), nn.ReLU(), nn.Dropout(0.4), nn.Linear(32, 1))

    def forward(self, x):
        B, T = x.shape[:2]
        aux = x[:, 0, 6].reshape(B, -1)[:, :20]
        z = self.enc(x[:, :, :6].reshape(B * T, 6, x.shape[-2], x.shape[-1])).reshape(B, T, 64)
        _, (h, _) = self.lstm(z)
        return self.head(torch.cat([h[-1], aux], 1)).squeeze(1)


def view_seq5(a):
    return np.ascontiguousarray(a[:, YI5])


def view_pre2019(a):
    return np.ascontiguousarray(a[:, :19])


def view_matched(a):
    B = a.shape[0]
    out = np.zeros((B, 5, 7, a.shape[-2], a.shape[-1]), np.float32)
    out[:, :, :6] = a[:, YI5, :6]
    pm = a[:, :, 6:].mean(axis=(3, 4))                       # (B, 25, 10) patch means of the normalised bands 7-16
    aux = np.concatenate([pm.mean(1), pm.std(1)], 1)         # identical to the 20 summaries given to Prithvi
    flat = out[:, 0, 6].reshape(B, -1)
    flat[:, :20] = aux
    out[:, 0, 6] = flat.reshape(B, a.shape[-2], a.shape[-1])
    return out


def matched(a, extra):
    import bench_train as BT
    import bench_prithvi as BP
    BT.RESULTS = OUT / "matched"
    BC.VIEWS["seq5"] = view_seq5
    BC.VIEWS["matched"] = view_matched
    BC.VIEWS["pre2019"] = view_pre2019
    BT.MODELS["cnnlstm_pre2019"] = (BT.CNNLSTMWrap, "pre2019")
    BT.MODELS["cnnlstm_5f"] = (BT.CNNLSTMWrap, "seq5")
    BT.MODELS["cnnlstm_matched_hls"] = (CNNLSTMMatched, "matched")
    BT.MODELS["cnnlstm_matched_zone"] = (CNNLSTMMatched, "matched")
    if a.variant == "cnnlstm_matched_hls":
        orig_fit = BT.fit_scaler
        sc, off, _ = BP.detect_scale(BC.load_split(ZONES[0], "train")[0])

        def fit(x):
            m, sd = orig_fit(x); m, sd = m.copy(), sd.copy()
            m[:6] = (BP.HLS_MEAN - off) / sc; sd[:6] = BP.HLS_STD / sc
            return m, sd
        BT.fit_scaler = fit
    sys.argv = ["bench_train.py", "--model", a.variant] + extra
    BT.main()


# ============================================================ calibration
class _Multi:
    """append the same value to several metric dictionaries"""
    def __init__(self, ds):
        self.ds = ds

    def __getitem__(self, k):
        ds = self.ds

        class L:
            def append(self, v):
                for d in ds:
                    d[k].append(v)
        return L()

def calib(_):
    from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve
    from sklearn.linear_model import LogisticRegression
    OUT.mkdir(exist_ok=True)

    def ece(y, p, n=10):
        b = np.minimum((p * n).astype(int), n - 1)
        return float(sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(n) if (b == i).any()))

    def best_f1(y, p):
        pr, rc, _ = precision_recall_curve(y, p)
        return float(np.nanmax(2 * pr * rc / np.maximum(pr + rc, 1e-12)))

    def f1_at(y, p, t):
        return float(f1_score(y, (p >= t).astype(int), zero_division=0))

    S = {}
    for name in ("Prithvi-EO-2.0 fine-tuned", "CNN-LSTM", "Random forest"):
        root = MODEL_DIRS[name]
        acc = {w: {k: [] for k in ("auc", "brier", "ece", "mean_score_shift", "flagged_share", "prevalence", "f1_05", "f1_srcval", "f1_best",
                                    "f1_local50", "brier_local50", "ece_local50", "flagged_local50")}
               for w in ("within", "transfer", "humid_to_dry")}
        HD = {(a, b) for a in ("Kogi", "Anambra") for b in ("Sokoto", "Borno")}
        for s in SEEDS:
            for src in ZONES:
                v = np.load(root / src / f"pred_val_{src}_to_{src}_seed{s}.npz")
                yv, pv = v["y"].astype(int), v["p"].astype(float)
                pr, rc, th = precision_recall_curve(yv, pv)
                f = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
                t_src = float(th[np.nanargmax(f)])
                for t in ZONES:
                    d = np.load(root / src / f"pred_test_{src}_to_{t}_seed{s}.npz")
                    y, p = d["y"].astype(int), d["p"].astype(float)
                    w = "within" if src == t else "transfer"
                    A = _Multi([acc[w]] + ([acc["humid_to_dry"]] if (src, t) in HD else []))
                    A["auc"].append(roc_auc_score(y, p)); A["brier"].append(float(np.mean((p - y) ** 2)))
                    A["ece"].append(ece(y, p)); A["mean_score_shift"].append(float(p.mean() - y.mean()))
                    A["flagged_share"].append(float((p >= 0.5).mean())); A["prevalence"].append(float(y.mean()))
                    A["f1_05"].append(f1_at(y, p, 0.5)); A["f1_srcval"].append(f1_at(y, p, t_src)); A["f1_best"].append(best_f1(y, p))
                    # local recalibration with 50 labelled TARGET patches: a random sample from the target validation
                    # blocks (never used for this source model) with the target test prevalence; threshold = F1-optimal
                    # on the sample, Platt scaling fitted on the sample; both applied to the target test blocks
                    vt = np.load(root / src / f"pred_val_{src}_to_{t}_seed{s}.npz")
                    yt, ptv = vt["y"].astype(int), vt["p"].astype(float)
                    rng = np.random.default_rng(1000 * s + 10 * ZONES.index(src) + ZONES.index(t))
                    npos = max(3, int(round(50 * y.mean())))
                    pos_i, neg_i = np.where(yt == 1)[0], np.where(yt == 0)[0]
                    r = {k: [] for k in ("f1", "brier", "ece", "flag")}
                    for _ in range(20):
                        idx = np.r_[rng.choice(pos_i, min(npos, len(pos_i)), replace=False), rng.choice(neg_i, 50 - min(npos, len(pos_i)), replace=False)]
                        ys, ps = yt[idx], ptv[idx]
                        pr_, rc_, th_ = precision_recall_curve(ys, ps)
                        ff = 2 * pr_[:-1] * rc_[:-1] / np.maximum(pr_[:-1] + rc_[:-1], 1e-12)
                        thr = float(th_[np.nanargmax(ff)])
                        lg = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6)))
                        lr = LogisticRegression(C=1.0).fit(lg(ps)[:, None], ys)
                        pc = lr.predict_proba(lg(p)[:, None])[:, 1]
                        r["f1"].append(f1_at(y, p, thr)); r["flag"].append(float((p >= thr).mean()))
                        r["brier"].append(float(np.mean((pc - y) ** 2))); r["ece"].append(ece(y, pc))
                    A["f1_local50"].append(np.mean(r["f1"])); A["flagged_local50"].append(np.mean(r["flag"]))
                    A["brier_local50"].append(np.mean(r["brier"])); A["ece_local50"].append(np.mean(r["ece"]))
        S[name] = {w: {k: float(np.mean(v)) for k, v in d.items()} for w, d in acc.items()}
        for w in ("within", "transfer", "humid_to_dry"):
            r = S[name][w]
            print(f"{name:28s} {w:8s} AUC {r['auc']:.3f} | Brier {r['brier']:.3f} ECE {r['ece']:.3f} score-shift {r['mean_score_shift']:+.3f} "
                  f"flagged@0.5 {r['flagged_share']:.3f} (prev {r['prevalence']:.3f}) | F1@0.5 {r['f1_05']:.3f} F1@src-val-thr {r['f1_srcval']:.3f} F1@best {r['f1_best']:.3f}"
                  f" | 50 local labels: F1 {r['f1_local50']:.3f} flagged {r['flagged_local50']:.3f} Brier {r['brier_local50']:.3f} ECE {r['ece_local50']:.3f}")
    json.dump(S, open(OUT / "calib.json", "w"), indent=1)


# ============================================================ strictly historical maps + IOM
def iom_pre2019(a, extra=()):
    extra = list(extra)
    device = extra[extra.index("--device") + 1] if "--device" in extra else "cuda"
    import prithvi_maps_iom as PM
    import bench_prithvi as BP
    PM.YEARS5 = [2000, 2004, 2009, 2014, 2018]
    PM.RESULTS = BASE / "results_bench_variants" / "pre2019"
    newdir = BASE / "results_external_impact_prithvi_pre2019"
    orig = BP.aux_feats
    BP.aux_feats = lambda x, m, sd: orig(x[:, :19], m, sd)
    ns = argparse.Namespace(zones=",".join(PM.ZONES), batch=a.batch, device=device, code_path=a.code_path,
                            small=a.small, limit=a.limit, permutations=a.permutations, maps="prithvi_pre2019")
    if not (newdir / PM.ZONES[-1] / "susceptibility_mean.tif").exists():
        keep = PM.MAPDIRS["prithvi"]
        PM.MAPDIRS["prithvi"] = newdir
        try:
            PM.cmd_maps(ns)
        finally:
            PM.MAPDIRS["prithvi"] = keep
    if a.limit:
        return
    PM.MAPDIRS["prithvi_pre2019"] = newdir
    PM.cmd_iom(ns)


# ============================================================ summary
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
                         wh=np.nanmean([hard[(z, z)] for z in ZONES]), th=np.nanmean([hard[(a, b)] for a in ZONES for b in ZONES if a != b]),
                         worst=min(tr), below=int(sum(v < 0.5 for v in tr)), m={f"{a}->{b}": auc[(a, b)] for a in ZONES for b in ZONES}))
    o = {k: float(np.mean([r[k] for r in rows])) for k in ("within", "transfer", "wh", "th", "worst")}
    o["transfer_sd"] = float(np.std([r["transfer"] for r in rows], ddof=1)); o["below"] = int(sum(r["below"] for r in rows))
    o["matrix"] = {k: round(float(np.mean([r["m"][k] for r in rows])), 3) for k in rows[0]["m"]}
    return o


def summarise(_):
    out = {}
    for f in ("perm_rescore.json", "calib.json"):
        if (OUT / f).exists():
            out[f] = json.load(open(OUT / f))
    f = BASE / "results_iom_revision" / "prithvi_pre2019" / "pooled_scaled_rank.json"
    if f.exists():
        out["iom_pre2019_pooled"] = json.load(open(f))
        print("== IOM association, <=2018 Prithvi maps (pooled scaled-rank):", out["iom_pre2019_pooled"])
        g = BASE / "results_iom_revision" / "prithvi_pre2019" / "association_summary_v4.json"
        if g.exists():
            out["iom_pre2019_by_zone"] = json.load(open(g))
    if (PW / "summary.json").exists():
        out["perm_summary"] = json.load(open(PW / "summary.json"))
        print("== permanent water share of flood labels and relabelled patches")
        for z, v in out["perm_summary"].items():
            print(f"  {z:8s} share {v['share_of_flood_label_that_is_permanent_water']:.3f} | test pos {v['test']['pos_old']}->{v['test']['pos_new_kept']} "
                  f"excluded {v['test']['excluded_open_water']} | train pos {v['train']['pos_old']}->{v['train']['pos_new_kept']} excluded {v['train']['excluded_open_water']}")
    runs = {"nopw prithvi": OUT / "nopw/prithvi_finetune_aux", "nopw cnnlstm": OUT / "nopw/cnnlstm", "nopw rf": OUT / "nopw/rf",
            "nopw xgb": OUT / "nopw/xgb", "matched cnnlstm_5f": OUT / "matched/cnnlstm_5f",
            "matched cnnlstm_matched_hls": OUT / "matched/cnnlstm_matched_hls", "matched cnnlstm_matched_zone": OUT / "matched/cnnlstm_matched_zone",
            "cnnlstm_pre2019": OUT / "matched/cnnlstm_pre2019"}
    print("== retrained runs")
    for k, root in runs.items():
        v = stats(root); out[k] = v
        print(f"  {k:30s} " + ("incomplete" if v is None else
              f"within {v['within']:.4f}  transfer {v['transfer']:.4f} (sd {v['transfer_sd']:.4f})  hard {v['wh']:.4f}/{v['th']:.4f}  worst {v['worst']:.4f}  below0.5 {v['below']}/60"))
    for k in runs:
        if out.get(k):
            print(k, out[k]["matrix"])
    json.dump(out, open(OUT / "summary.json", "w"), indent=1)
    print("wrote", OUT / "summary.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["perm-prep", "perm-rescore", "perm-train", "matched", "calib", "iom-pre2019", "summarise"])
    p.add_argument("--model", choices=["prithvi", "cnnlstm", "trees"])
    p.add_argument("--variant", choices=["cnnlstm_5f", "cnnlstm_matched_hls", "cnnlstm_matched_zone", "cnnlstm_pre2019"])
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--permutations", type=int, default=10000)
    p.add_argument("--code-path", default=None)
    p.add_argument("--small", action="store_true", help="testing only")
    p.add_argument("--limit", type=int, default=0, help="testing only")
    a, extra = p.parse_known_args()
    OUT.mkdir(exist_ok=True)
    {"perm-prep": perm_prep, "perm-rescore": perm_rescore, "calib": calib, "summarise": summarise}.get(a.step, lambda _: None)(a)
    if a.step == "perm-train":
        perm_train(a, extra)
    elif a.step == "iom-pre2019":
        iom_pre2019(a, extra)
    elif a.step == "matched":
        matched(a, extra)
