#!/usr/bin/env python3
"""Benchmark: train models from scratch on the frozen V4 splits (GPU).

Models
  cnnlstm   the paper's CNN-LSTM (unchanged class from train_static_transfer_v4)        view: seq (25 years)
  cnntae    same per-year CNN encoder + temporal self-attention (transformer, CLS token)  view: seq
  resnet    static residual CNN on per-band temporal mean+SD (32 channels, no recurrence) view: stats

Protocol (identical for all models): source-train scaler; AdamW lr 1e-4, wd 1e-4; batch 32;
grad clip 1.0; ReduceLROnPlateau; up to 150 epochs; early stopping on source-VAL AUC (patience 20).
Evaluation: every zone's VAL and TEST split, zero-shot, source scaler.

Usage: python bench_train.py --model cnntae --sources Kogi,Anambra,Sokoto,Borno
Output: results_bench/{model}/{source}/metrics_seed{seed}.json + pred_{split}_{s}_to_{t}_seed{seed}.npz
"""
import argparse
import json

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

import train_static_transfer_v4 as T
from bench_common import (ZONES, RESULTS, VIEWS, load_split, fit_scaler, normalise, save_eval, set_seed, batches, dump)
from rev_common import SEEDS


# ---------------------------------------------------------------- models
class YearEncoder(nn.Module):
    """The CNN-LSTM's per-year encoder (16 -> 64-d embedding)."""
    def __init__(self, c_in=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1))

    def forward(self, x):
        B, Tn, C, H, W = x.shape
        return self.net(x.reshape(B * Tn, C, H, W)).reshape(B, Tn, 64)


class CNNTAE(nn.Module):
    """Per-year CNN + temporal transformer encoder (lightweight temporal attention)."""
    logits = True

    def __init__(self, n_years=25, d=64, layers=2, heads=4):
        super().__init__()
        self.enc = YearEncoder()
        self.year_emb = nn.Parameter(torch.zeros(1, n_years, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.year_emb, std=0.02); nn.init.normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.1, batch_first=True)
        self.tf = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Dropout(0.4), nn.Linear(32, 1))

    def forward(self, x):
        z = self.enc(x) + self.year_emb[:, :x.shape[1]]
        z = torch.cat([self.cls.expand(len(z), -1, -1), z], 1)
        return self.head(self.norm(self.tf(z)[:, 0])).squeeze(1)


class Basic(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(cout)
        self.sc = nn.Sequential() if stride == 1 and cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return torch.relu(self.b2(self.c2(torch.relu(self.b1(self.c1(x))))) + self.sc(x))


class ResNetStatic(nn.Module):
    logits = True

    def __init__(self, c_in=32):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(c_in, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU())
        self.body = nn.Sequential(Basic(64, 64, 1), Basic(64, 64, 1), Basic(64, 128, 2), Basic(128, 128, 1), Basic(128, 256, 2), Basic(256, 256, 1))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, 1))

    def forward(self, x):
        return self.head(self.body(self.stem(x))).squeeze(1)


class CNNLSTMWrap(nn.Module):
    logits = False      # original model ends in a sigmoid

    def __init__(self):
        super().__init__()
        self.m = T.CNNLSTM()

    def forward(self, x):
        return self.m(x)


MODELS = {"cnnlstm": (CNNLSTMWrap, "seq"), "cnntae": (CNNTAE, "seq"), "resnet": (ResNetStatic, "stats")}


# ---------------------------------------------------------------- train / eval
def predict(model, x_raw, mean, std, view, dev, bs=64):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(x_raw), bs):
            xb = torch.from_numpy(view(normalise(x_raw[i:i + bs], mean, std))).to(dev)
            o = model(xb)
            out.append((torch.sigmoid(o) if model.logits else o).cpu().numpy())
    return np.concatenate(out)


def train_one(name, source, seed, args, dev, od):
    cls, vname = MODELS[name]
    view = VIEWS[vname]
    xtr, ytr, _ = load_split(source, "train")
    xva, yva, _ = load_split(source, "val")
    mean, std = fit_scaler(xtr)
    Xtr = view(normalise(xtr, mean, std)); Xva = view(normalise(xva, mean, std))
    set_seed(seed)
    model = cls().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=10)
    lossf = nn.BCEWithLogitsLoss() if model.logits else nn.BCELoss()
    rng = np.random.default_rng(seed)
    best, best_state, best_ep, bad = -1, None, 0, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        for idx in batches(len(Xtr), 32, True, rng):
            xb = torch.from_numpy(Xtr[idx]).to(dev); yb = torch.from_numpy(ytr[idx]).to(dev)
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = []
            for i in range(0, len(Xva), 64):
                o = model(torch.from_numpy(Xva[i:i + 64]).to(dev))
                pv.append((torch.sigmoid(o) if model.logits else o).cpu().numpy())
        auc = roc_auc_score(yva, np.concatenate(pv))
        sched.step(auc)
        if auc > best + 1e-7:
            best, best_ep, bad = auc, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    torch.save(best_state, od / f"model_seed{seed}.pt")
    del Xtr, Xva
    scores = {}
    for t in ZONES:
        for s in ("val", "test"):
            x, y, d = load_split(t, s)
            scores[(t, s)] = (y, predict(model, x, mean, std, view, dev), d)
    res = save_eval(od, source, seed, scores)
    res["_train"] = {"best_epoch": best_ep, "best_val_auc": float(best), "params": int(sum(p.numel() for p in model.parameters()))}
    dump(res, od / f"metrics_seed{seed}.json")
    print(f"[{name}] {source} seed {seed}: val {best:.4f} (ep {best_ep}) | test " +
          "  ".join(f"{t}={res[t]['test']['auc']:.4f}" for t in ZONES))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--sources", default=",".join(ZONES))
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    dev = torch.device(a.device)
    for source in a.sources.split(","):
        od = RESULTS / a.model / source
        od.mkdir(parents=True, exist_ok=True)
        for seed in [int(s) for s in a.seeds.split(",")]:
            if (od / f"metrics_seed{seed}.json").exists():
                print(f"[{a.model}] {source} seed {seed}: done, skipping"); continue
            train_one(a.model, source, seed, a, dev, od)


if __name__ == "__main__":
    main()
