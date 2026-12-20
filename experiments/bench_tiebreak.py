#!/usr/bin/env python3
"""Tie-break between the leading models WITHOUT touching the TEST blocks.

Within each zone, the 13 non-test blocks (V4 train + val blocks) are split into 3 block folds
(snake order by positive patch count, so folds are balanced). For fold k a model is trained on
the other two folds and scores:
  within    : out-of-fold AUC on its own zone, pooled over the 3 folds (every non-test block once)
  transfer  : AUC on ALL non-test patches of each other zone (~2,400 per zone; the source model
              never sees target labels, so the whole target non-test pool is a valid test bed)
  *_hard2km : same with negatives restricted to <= 2 km from a mapped flood pixel
No early stopping on the scored fold: networks train for a fixed number of epochs = median
best epoch of that model/source in the main benchmark (results_bench/.../_train.best_epoch).

Models: rf, prithvi_finetune_aux, cnnlstm (paper reference). Seeds 42,123,456 by default.
Usage:
  python bench_tiebreak.py --model rf
  CUDA_VISIBLE_DEVICES=0 python bench_tiebreak.py --model prithvi_finetune_aux --sources Kogi,Anambra
  CUDA_VISIBLE_DEVICES=1 python bench_tiebreak.py --model prithvi_finetune_aux --sources Sokoto,Borno
  CUDA_VISIBLE_DEVICES=1 python bench_tiebreak.py --model cnnlstm
  python bench_tiebreak.py --summarise
Output: results_tiebreak/{model}/{source}/fold{k}_seed{seed}.json, results_tiebreak/summary.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from bench_common import ZONES, RESULTS, CACHE, BASE, YEARS, load_split, fit_scaler, normalise, set_seed, batches, dump
from rev_common import load_rows

OUT = BASE / "results_tiebreak"
NFOLD = 3


# ---------------------------------------------------------------- pooled non-test data
class Pool:
    """train+val rows of a zone, in cache order, with block ids, labels, distances."""
    def __init__(self, zone, need_x=True):
        rows = load_rows(zone, "train") + load_rows(zone, "val")
        self.block = np.array([r["block"] for r in rows])
        xs, ys, ds = [], [], []
        for s in ("train", "val"):
            x, y, d = load_split(zone, s)
            xs.append(x); ys.append(y); ds.append(d)
        self.y = np.concatenate(ys); self.d = np.concatenate(ds)
        self.x = np.concatenate([np.asarray(x) for x in xs]) if need_x else None
        assert len(self.y) == len(self.block)
        self.fold = fold_of_blocks(self.block, self.y)

    def idx(self, k, held_out):
        return np.where((self.fold == k) == held_out)[0]


def fold_of_blocks(block, y):
    ids = sorted(set(block.tolist()), key=lambda b: (-y[block == b].sum(), b))
    order = []
    while len(order) < len(ids):
        order += list(range(NFOLD)) + list(range(NFOLD - 1, -1, -1))
    fmap = {b: order[i] for i, b in enumerate(ids)}
    return np.array([fmap[b] for b in block])


def auc_pair(y, p, d):
    out = {"auc": float(roc_auc_score(y, p))}
    keep = (y == 1) | (d <= 2.0)
    if (y[keep] == 0).sum() > 0:
        out["auc_hard2km"] = float(roc_auc_score(y[keep], p[keep]))
    return out


def fixed_epochs(model, source, default):
    eps = []
    for f in (RESULTS / model / source).glob("metrics_seed*.json"):
        e = json.load(f.open()).get("_train", {}).get("best_epoch")
        if e:
            eps.append(e)
    return int(np.median(eps)) if eps else default


# ---------------------------------------------------------------- models
def run_rf(src_pool_feat, ysrc, tr, te, tgt_feats, seed):
    from sklearn.ensemble import RandomForestClassifier
    med = np.nanmedian(src_pool_feat[tr], axis=0)
    fill = lambda X: np.where(np.isnan(X), med, X)
    m = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, max_features="sqrt", n_jobs=-1, random_state=seed)
    m.fit(fill(src_pool_feat[tr]), ysrc[tr])
    return m.predict_proba(fill(src_pool_feat[te]))[:, 1], {t: m.predict_proba(fill(X))[:, 1] for t, X in tgt_feats.items()}


def run_cnnlstm(P, tr, te, targets, seed, epochs, dev):
    import bench_train as BT
    set_seed(seed)
    mean, std = fit_scaler(P.x[tr])
    Xtr = normalise(P.x[tr], mean, std); ytr = P.y[tr]
    model = BT.CNNLSTMWrap().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        model.train()
        for idx in batches(len(Xtr), 32, True, rng):
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy(model(torch.from_numpy(Xtr[idx]).to(dev)), torch.from_numpy(ytr[idx]).to(dev))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    del Xtr
    pred = lambda x: BT.predict(model, x, mean, std, BT.VIEWS["seq"], dev)
    return pred(P.x[te]), {t: pred(T.x) for t, T in targets()}


def run_prithvi(P, tr, te, targets, seed, epochs, dev, batch, mod_cache):
    import bench_prithvi as BP
    years = [2000, 2006, 2012, 2018, 2024]
    yi = [YEARS.index(y) for y in years]
    if "mod" not in mod_cache:
        mod_cache["mod"] = BP.load_prithvi_module(mod_cache.get("code_path"))
        sc = BP.detect_scale(P.x)
        mod_cache["view"] = BP.Optical(yi, sc[0], sc[1], 2)
        print(f"optical scale: NIR median {sc[2]:.4f} -> x{sc[0]:g} {sc[1]:+g}")
    view = mod_cache["view"]
    set_seed(seed)
    mean, std = fit_scaler(P.x[tr])
    aux_tr = BP.aux_feats(P.x[tr], mean, std)
    enc = BP.build_encoder(mod_cache["mod"], len(yi), 64, mod_cache.get("ckpt_path"), mod_cache.get("random_init", False), mod_cache.get("small", False)).to(dev)
    head = BP.Head(2 * enc.cls_token.shape[-1] + 20).to(dev)
    opt = torch.optim.AdamW([{"params": enc.parameters(), "lr": 1e-5}, {"params": head.parameters(), "lr": 1e-3}], weight_decay=0.05)
    rng = np.random.default_rng(seed)
    xtr, ytr = P.x[tr], P.y[tr]

    def fwd(xraw, aux):
        return head(torch.cat([BP.embed(enc, view(xraw).to(dev)), torch.from_numpy(aux).to(dev)], 1))

    for ep in range(epochs):
        enc.train(); head.train()
        for idx in batches(len(xtr), batch, True, rng):
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(fwd(xtr[idx], aux_tr[idx]), torch.from_numpy(ytr[idx]).to(dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(head.parameters()), 1.0)
            opt.step()
        print(f"    epoch {ep + 1}/{epochs} done")

    def score(xraw):
        aux = BP.aux_feats(xraw, mean, std)
        enc.eval(); head.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(xraw), batch * 2):
                out.append(torch.sigmoid(fwd(xraw[i:i + batch * 2], aux[i:i + batch * 2])).cpu().numpy())
        return np.concatenate(out)

    res = score(P.x[te]), {t: score(T.x) for t, T in targets()}
    del enc, head, opt; torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------- main
def run(args):
    dev = torch.device(args.device)
    seeds = [int(s) for s in args.seeds.split(",")]
    mod_cache = {"code_path": args.code_path, "ckpt_path": args.ckpt_path, "random_init": args.random_init, "small": args.small}
    for src in args.sources.split(","):
        od = OUT / args.model / src; od.mkdir(parents=True, exist_ok=True)
        need_x = args.model != "rf"
        P = Pool(src, need_x)
        tgts = [t for t in ZONES if t != src]
        if args.model == "rf":
            fe = lambda z: np.concatenate([np.load(CACHE / f"feat48_{z}_train.npy"), np.load(CACHE / f"feat48_{z}_val.npy")])
            Fsrc = fe(src); Ft = {t: fe(t) for t in tgts}
        epochs = fixed_epochs(args.model, src, args.default_epochs) if args.model != "rf" else 0
        meta = {t: Pool(t, False) for t in tgts}
        print(f"[{args.model}] {src}: fold sizes {[int((P.fold == k).sum()) for k in range(NFOLD)]}, epochs {epochs}")

        def targets():
            for t in tgts:
                T = Pool(t, True)
                yield t, T
                del T

        for seed in seeds:
            for k in range(NFOLD):
                f = od / f"fold{k}_seed{seed}.json"
                if f.exists():
                    print(f"  fold {k} seed {seed}: done"); continue
                tr, te = P.idx(k, False), P.idx(k, True)
                if args.model == "rf":
                    pin, pt = run_rf(Fsrc, P.y, tr, te, Ft, seed)
                elif args.model == "cnnlstm":
                    pin, pt = run_cnnlstm(P, tr, te, targets, seed, epochs, dev)
                else:
                    pin, pt = run_prithvi(P, tr, te, targets, seed, epochs, dev, args.batch, mod_cache)
                res = {"fold": k, "seed": seed, "epochs": epochs, "within_idx": te.tolist(), "within_p": pin.astype(float).round(6).tolist(),
                       "within": auc_pair(P.y[te], pin, P.d[te]),
                       "transfer": {t: auc_pair(meta[t].y, pt[t], meta[t].d) for t in tgts}}
                dump(res, f)
                print(f"  [{args.model}] {src} fold {k} seed {seed}: within {res['within']['auc']:.4f} | " +
                      "  ".join(f"{t}={res['transfer'][t]['auc']:.4f}" for t in tgts))


def summarise():
    models = sorted(p.name for p in OUT.iterdir() if p.is_dir())
    S = {}
    for m in models:
        per_seed = {}
        for src in ZONES:
            meta = Pool(src, False)
            for f in sorted((OUT / m / src).glob("fold*_seed*.json")):
                r = json.load(f.open())
                per_seed.setdefault(r["seed"], {}).setdefault(src, []).append(r)
        rows = []
        for seed, bysrc in per_seed.items():
            if len(bysrc) != len(ZONES) or any(len(v) != NFOLD for v in bysrc.values()):
                continue
            w, wh, t, th = [], [], [], []
            for src, folds in bysrc.items():
                meta = Pool(src, False)
                p = np.full(len(meta.y), np.nan)
                for r in folds:
                    p[np.array(r["within_idx"])] = r["within_p"]
                a = auc_pair(meta.y, p, meta.d); w.append(a["auc"]); wh.append(a.get("auc_hard2km", np.nan))
                for tt in ZONES:
                    if tt != src:
                        t.append(np.mean([r["transfer"][tt]["auc"] for r in folds]))
                        th.append(np.mean([r["transfer"][tt].get("auc_hard2km", np.nan) for r in folds]))
            rows.append(dict(seed=seed, within=np.mean(w), transfer=np.mean(t), within_hard2km=np.nanmean(wh),
                             transfer_hard2km=np.nanmean(th), worst_transfer=np.min(t)))
        if rows:
            S[m] = {"n_seeds": len(rows), "per_seed": rows,
                    **{k: float(np.mean([r[k] for r in rows])) for k in ["within", "transfer", "within_hard2km", "transfer_hard2km", "worst_transfer"]}}
            S[m]["score"] = (S[m]["within"] + S[m]["transfer"]) / 2
    dump(S, OUT / "summary.json")
    print(f"{'model':24s} {'score':>8s} {'within':>8s} {'transfer':>9s} {'within_h':>9s} {'transf_h':>9s} {'worst':>7s} seeds")
    for m in sorted(S, key=lambda k: -S[k]["score"]):
        s = S[m]
        print(f"{m:24s} {s['score']:8.4f} {s['within']:8.4f} {s['transfer']:9.4f} {s['within_hard2km']:9.4f} {s['transfer_hard2km']:9.4f} {s['worst_transfer']:7.4f} {s['n_seeds']}")
    ms = list(S)
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            a = {r["seed"]: (r["within"] + r["transfer"]) / 2 for r in S[ms[i]]["per_seed"]}
            b = {r["seed"]: (r["within"] + r["transfer"]) / 2 for r in S[ms[j]]["per_seed"]}
            common = sorted(set(a) & set(b))
            if len(common) >= 2:
                d = np.array([a[s] - b[s] for s in common])
                print(f"  {ms[i]} - {ms[j]}: {d.mean():+.4f} +/- {d.std(ddof=1):.4f} over {len(common)} paired seeds; wins {int((d > 0).sum())}/{len(common)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["rf", "prithvi_finetune_aux", "cnnlstm"])
    p.add_argument("--sources", default=",".join(ZONES))
    p.add_argument("--seeds", default="42,123,456")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--default-epochs", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--summarise", action="store_true")
    p.add_argument("--code-path", default=None)
    p.add_argument("--ckpt-path", default=None)
    p.add_argument("--random-init", action="store_true", help="testing only")
    p.add_argument("--small", action="store_true", help="testing only")
    a = p.parse_args()
    if a.summarise:
        summarise()
    else:
        if not a.model:
            raise SystemExit("--model is required unless --summarise")
        run(a)
