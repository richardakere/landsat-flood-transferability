#!/usr/bin/env python3
"""Benchmark: Prithvi-EO-2.0-300M (NASA/IBM geospatial foundation model) on the V4 patches (GPU).

Input: the six Landsat reflectance bands (blue, green, red, NIR, SWIR1, SWIR2 = HLS B02-B07) for
five annual composites (2000, 2006, 2012, 2018, 2024 by default), converted to the HLS x10000 scale
and normalised with Prithvi's fixed pretraining mean/std (so no source-zone scaler for optical bands).
Each 32x32 patch is bilinearly upsampled x2 to 64x64 (4x4 tokens of 16 px per frame); no pixels
outside the patch are used, so the geographic guard of the V4 splits is preserved.

Modes
  probe     frozen encoder; embeddings cached once; small MLP head trained per source/seed (cheap)
  finetune  full fine-tuning (encoder lr 1e-5, head lr 1e-3), early stopping on source VAL
Options
  --aux     concatenate 20 summary features of the 10 non-optical bands (indices, CHIRPS, terrain;
            per-band temporal mean and SD of patch means, source-train scaler) to the embedding

Setup on the server (once):
  export HF_ENDPOINT=https://hf-mirror.com
  pip install timm einops huggingface_hub
Usage:
  python bench_prithvi.py --mode probe --aux
  python bench_prithvi.py --mode finetune --aux --sources Kogi,Anambra
Output: results_bench/prithvi_{mode}[_aux]/{source}/...
"""
import argparse
import importlib.util
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from bench_common import ZONES, RESULTS, CACHE, SPLITS, YEARS, load_split, fit_scaler, normalise, save_eval, set_seed, batches, dump
from rev_common import SEEDS

REPO = "ibm-nasa-geospatial/Prithvi-EO-2.0-300M"
HLS_MEAN = np.array([1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0], np.float32)
HLS_STD = np.array([2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0], np.float32)


def load_prithvi_module(code_path=None):
    if code_path is None:
        from huggingface_hub import hf_hub_download
        code_path = hf_hub_download(REPO, "prithvi_mae.py")
    src = open(code_path).read()
    if "from __future__ import annotations" not in src:   # makes the 3.10-style type hints work on 3.8/3.9
        src = "from __future__ import annotations\n" + src
    patched = CACHE / "prithvi_mae_compat.py"
    patched.write_text(src)
    spec = importlib.util.spec_from_file_location("prithvi_mae_compat", patched)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_encoder(mod, n_frames, img, ckpt=None, random_init=False, small=False):
    kw = dict(embed_dim=64, depth=2, num_heads=4) if small else dict(embed_dim=1024, depth=24, num_heads=16)
    enc = mod.PrithviViT(img_size=img, patch_size=(1, 16, 16), num_frames=n_frames, in_chans=6, mlp_ratio=4.0, **kw)
    if random_init:
        return enc
    if ckpt is None:
        from huggingface_hub import hf_hub_download
        ckpt = hf_hub_download(REPO, "Prithvi_EO_V2_300M.pt")
    sd = torch.load(ckpt, map_location="cpu")
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")} or sd
    sd = {k: v for k, v in sd.items() if k != "pos_embed"}            # recomputed for our grid (sin-cos, not learned)
    missing, unexpected = enc.load_state_dict(sd, strict=False)
    missing = [m for m in missing if m != "pos_embed"]
    print(f"Prithvi weights loaded: {len(sd)} tensors; missing={missing[:5]} unexpected={unexpected[:5]}")
    if missing:
        raise RuntimeError(f"encoder weights missing: {missing[:10]}")
    return enc


def detect_scale(x_train):
    nir = np.asarray(x_train[:200, :, 3], dtype=np.float32)
    med = float(np.nanmedian(nir))
    if med < 2.0:
        return 10000.0, 0.0, med      # reflectance fraction -> HLS x10000
    if med > 5000:
        return 10000 * 0.0000275, -2000.0, med   # Collection-2 DN -> reflectance x10000
    return 1.0, 0.0, med              # already x10000


class Optical:
    """Raw cache -> Prithvi input (B, 6, T, 64, 64)."""
    def __init__(self, year_idx, scale, offset, up):
        self.yi, self.scale, self.offset, self.up = year_idx, scale, offset, up

    def __call__(self, a):
        a = np.asarray(a[:, self.yi, :6], dtype=np.float32) * self.scale + self.offset     # (B,T,6,32,32)
        a = (a - HLS_MEAN[None, None, :, None, None]) / HLS_STD[None, None, :, None, None]
        a[~np.isfinite(a)] = 0.0
        t = torch.from_numpy(a).permute(0, 2, 1, 3, 4)                                      # (B,6,T,32,32)
        if self.up > 1:
            B, C, Tn, H, W = t.shape
            t = F.interpolate(t.reshape(B, C * Tn, H, W), scale_factor=self.up, mode="bilinear", align_corners=False).reshape(B, C, Tn, H * self.up, W * self.up)
        return t


def aux_feats(a, mean, std):
    """20 features: temporal mean and SD of patch-mean for bands 7-16 (source-train scaler)."""
    out = []
    for i in range(0, len(a), 128):
        x = normalise(a[i:i + 128], mean, std)[:, :, 6:]   # (B,25,10,32,32)
        pm = x.mean(axis=(3, 4))                            # (B,25,10)
        out.append(np.concatenate([pm.mean(1), pm.std(1)], 1))
    return np.concatenate(out).astype(np.float32)


def embed(enc, x):
    feats = enc.forward_features(x)[-1]              # (B, 1+N, D), final-normed
    return torch.cat([feats[:, 0], feats[:, 1:].mean(1)], 1)


class Head(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))

    def forward(self, z):
        return self.net(z).squeeze(1)


def fit_head(Z_tr, y_tr, Z_va, y_va, seed, dev, epochs=200, patience=20):
    set_seed(seed)
    mu, sd = Z_tr.mean(0), Z_tr.std(0) + 1e-6
    zt = torch.from_numpy((Z_tr - mu) / sd).to(dev); zv = torch.from_numpy((Z_va - mu) / sd).to(dev)
    yt = torch.from_numpy(y_tr).to(dev)
    head = Head(Z_tr.shape[1]).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    rng = np.random.default_rng(seed)
    best, state, bad = -1, None, 0
    for ep in range(epochs):
        head.train()
        for idx in batches(len(zt), 64, True, rng):
            opt.zero_grad(); F.binary_cross_entropy_with_logits(head(zt[idx]), yt[idx]).backward(); opt.step()
        head.eval()
        with torch.no_grad():
            auc = roc_auc_score(y_va, torch.sigmoid(head(zv)).cpu().numpy())
        if auc > best + 1e-7:
            best, bad, state = auc, 0, {k: v.clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    head.load_state_dict(state)
    return head, mu, sd, best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["probe", "finetune"], required=True)
    p.add_argument("--aux", action="store_true")
    p.add_argument("--sources", default=",".join(ZONES))
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    p.add_argument("--years", default="2000,2006,2012,2018,2024")
    p.add_argument("--upsample", type=int, default=2)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--code-path", default=None, help="local prithvi_mae.py (default: download from HF)")
    p.add_argument("--ckpt-path", default=None, help="local Prithvi_EO_V2_300M.pt (default: download from HF)")
    p.add_argument("--random-init", action="store_true", help="testing only")
    p.add_argument("--small", action="store_true", help="testing only: tiny encoder")
    a = p.parse_args()
    dev = torch.device(a.device)
    years = [int(y) for y in a.years.split(",")]
    yi = [YEARS.index(y) for y in years]
    tag = f"prithvi_{a.mode}" + ("_aux" if a.aux else "")
    mod = load_prithvi_module(a.code_path)
    img = 32 * a.upsample
    seeds = [int(s) for s in a.seeds.split(",")]
    scale, offset, med = detect_scale(load_split(ZONES[0], "train")[0])
    print(f"optical scale detection: NIR median {med:.4f} -> x{scale:g} {offset:+g}")
    opt_view = Optical(yi, scale, offset, a.upsample)

    if a.mode == "probe":
        enc = build_encoder(mod, len(yi), img, a.ckpt_path, a.random_init, a.small).to(dev).eval()
        E = {}
        for z in ZONES:
            for s in SPLITS:
                fp = CACHE / f"{tag.replace('_aux', '')}_emb_{'x'.join(map(str, years))}_{z}_{s}.npy"
                if fp.exists() and not a.random_init:
                    E[(z, s)] = np.load(fp); continue
                x, _, _ = load_split(z, s)
                out = []
                with torch.no_grad():
                    for i in range(0, len(x), a.batch * 2):
                        out.append(embed(enc, opt_view(x[i:i + a.batch * 2]).to(dev)).cpu().numpy())
                E[(z, s)] = np.concatenate(out).astype(np.float32)
                if not a.random_init:
                    np.save(fp, E[(z, s)])
                print(f"  embeddings {z} {s}: {E[(z, s)].shape}")
        del enc; torch.cuda.empty_cache()
        for src in a.sources.split(","):
            od = RESULTS / tag / src; od.mkdir(parents=True, exist_ok=True)
            xtr = load_split(src, "train")[0]
            mean, std = fit_scaler(xtr)
            AUX = {k: aux_feats(load_split(*k)[0], mean, std) for k in E} if a.aux else {}
            def Z(z, s):
                return np.concatenate([E[(z, s)], AUX[(z, s)]], 1) if a.aux else E[(z, s)]
            Ztr, Zva = Z(src, "train"), Z(src, "val")
            ytr, yva = load_split(src, "train")[1], load_split(src, "val")[1]
            for seed in seeds:
                head, mu, sd, best = fit_head(Ztr, ytr, Zva, yva, seed, dev)
                scores = {}
                with torch.no_grad():
                    for t in ZONES:
                        for s in ("val", "test"):
                            _, y, d = load_split(t, s)
                            zz = torch.from_numpy((Z(t, s) - mu) / sd).to(dev)
                            scores[(t, s)] = (y, torch.sigmoid(head.eval()(zz)).cpu().numpy(), d)
                res = save_eval(od, src, seed, scores)
                res["_train"] = {"best_val_auc": float(best), "years": years, "aux": a.aux}
                dump(res, od / f"metrics_seed{seed}.json")
                print(f"[{tag}] {src} seed {seed}: val {best:.4f} | test " + "  ".join(f"{t}={res[t]['test']['auc']:.4f}" for t in ZONES))
        return

    # ---------------- full fine-tuning
    for src in a.sources.split(","):
        od = RESULTS / tag / src; od.mkdir(parents=True, exist_ok=True)
        xtr, ytr, _ = load_split(src, "train")
        xva, yva, _ = load_split(src, "val")
        mean, std = fit_scaler(xtr)
        Atr = aux_feats(xtr, mean, std) if a.aux else None
        Ava = aux_feats(xva, mean, std) if a.aux else None
        for seed in seeds:
            if (od / f"metrics_seed{seed}.json").exists():
                print(f"[{tag}] {src} seed {seed}: done, skipping"); continue
            set_seed(seed)
            enc = build_encoder(mod, len(yi), img, a.ckpt_path, a.random_init, a.small).to(dev)
            d_emb = 2 * enc.cls_token.shape[-1] + (20 if a.aux else 0)
            head = Head(d_emb).to(dev)
            opt = torch.optim.AdamW([{"params": enc.parameters(), "lr": 1e-5}, {"params": head.parameters(), "lr": 1e-3}], weight_decay=0.05)
            rng = np.random.default_rng(seed)

            def fwd(xraw, aux_np):
                z = embed(enc, opt_view(xraw).to(dev))
                if aux_np is not None:
                    z = torch.cat([z, torch.from_numpy(aux_np).to(dev)], 1)
                return head(z)

            def score(xraw, aux_all):
                enc.eval(); head.eval(); out = []
                with torch.no_grad():
                    for i in range(0, len(xraw), a.batch * 2):
                        out.append(torch.sigmoid(fwd(xraw[i:i + a.batch * 2], None if aux_all is None else aux_all[i:i + a.batch * 2])).cpu().numpy())
                return np.concatenate(out)

            best, best_ep, bad, state = -1, 0, 0, None
            for ep in range(1, a.epochs + 1):
                enc.train(); head.train()
                for idx in batches(len(xtr), a.batch, True, rng):
                    idx = np.sort(idx)
                    opt.zero_grad(set_to_none=True)
                    loss = F.binary_cross_entropy_with_logits(fwd(xtr[idx], None if Atr is None else Atr[idx]), torch.from_numpy(ytr[idx]).to(dev))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(head.parameters()), 1.0)
                    opt.step()
                auc = roc_auc_score(yva, score(xva, Ava))
                print(f"  [{tag}] {src} seed {seed} epoch {ep}: val AUC {auc:.4f}")
                if auc > best + 1e-7:
                    best, best_ep, bad = auc, ep, 0
                    state = ({k: v.detach().cpu().clone() for k, v in enc.state_dict().items()},
                             {k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
                else:
                    bad += 1
                    if bad >= a.patience:
                        break
            enc.load_state_dict(state[0]); head.load_state_dict(state[1])
            torch.save({"encoder": state[0], "head": state[1]}, od / f"model_seed{seed}.pt")
            scores = {}
            for t in ZONES:
                for s in ("val", "test"):
                    x, y, d = load_split(t, s)
                    scores[(t, s)] = (y, score(x, aux_feats(x, mean, std) if a.aux else None), d)
            res = save_eval(od, src, seed, scores)
            res["_train"] = {"best_epoch": best_ep, "best_val_auc": float(best), "years": years, "aux": a.aux}
            dump(res, od / f"metrics_seed{seed}.json")
            print(f"[{tag}] {src} seed {seed}: val {best:.4f} | test " + "  ".join(f"{t}={res[t]['test']['auc']:.4f}" for t in ZONES))
            del enc, head, opt; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
