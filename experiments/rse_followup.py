#!/usr/bin/env python3
"""RSE follow-up. Run in Project with conda env Tunde.
python -u rse_followup.py run       # audit, calibrate original, pilots, train, evaluate, export
python rse_followup.py status       # read-only
python rse_followup.py plan         # verify project and hardware
python rse_followup.py calibrate    # CPU analysis of original saved predictions
python rse_followup.py summary      # rebuild both analyses and compact ZIP
python rse_followup.py smoke        # only new pilots
No installation, downloads, or changes to previous study folders.
"""

import traceback

for_env = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS")
import os

for k in for_env:
    os.environ[k] = "1"
import argparse, csv, datetime, fcntl, gc, hashlib, json, math, os, shutil
import subprocess, sys, threading, time, zipfile
from pathlib import Path
from itertools import product
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, stdev

ROOT = Path.cwd().resolve()
HERE = Path(__file__).resolve()
sys.path.insert(0, str(ROOT))
BASELINE = ROOT / "results_rse_arch_v1"
OUT = ROOT / "results_rse_followup_v1"
OLD = ROOT / "results_rse_factorial_v2"
ZONES = ("Anambra", "Kogi", "Sokoto", "Borno")
SEEDS = (42, 123, 456, 789, 2024)
RATES = ("1e-5", "1e-4")
YEARS = (2000, 2004, 2009, 2014, 2018)
CUTOFF = 19
# ViT width, depth, heads, CNN stem channels.
SPECS = {"S": (384, 12, 6, 84)}
NEW = MODELS = ("vit_S", "cnn_S")
EXPECTED_ARCH = "0a2a2496dcd8003befac93be7ab808e8ffd43a8e009e8db27ddfe263814139ab"
LOCAL_POS = {"Anambra": 3, "Kogi": 5, "Sokoto": 3, "Borno": 5}
DRAWS = 20
PIN = "9cee9a8cb17c3859d6365a7e58f723e0f4c08e3e29aa4b8e6523506db70321da"


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def load(p):
    return json.loads(p.read_text())


def put(p, obj):
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def write_csv(name, rows):
    rows = list(rows)
    need(rows, "Empty CSV " + name)
    p = OUT / name
    with p.with_suffix(".part").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    p.with_suffix(".part").replace(p)


def read_csv(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def jobs(pilot=False):
    # Both networks from a pair run at both rates, balanced over devices.
    for m, model in enumerate(NEW):
        for k, seed in enumerate(SEEDS[:1] if pilot else SEEDS):
            for j, source in enumerate(ZONES[:1] if pilot else ZONES):
                for r, lr in enumerate(RATES[1:] if pilot else RATES):
                    yield dict(
                        model=model,
                        source=source,
                        seed=seed,
                        lr=lr,
                        gpu=(k + j + m + r) % 2,
                        pilot=pilot,
                    )


def path(j):
    return (
        OUT / ("pilots" if j["pilot"] else "fits") / j["model"] / j["lr"] / j["source"] / str(j["seed"])
    )


def finite_auc(x):
    return math.isfinite(float(x)) and 0 <= float(x) <= 1


def cnn_encoder(width, dim):
    import torch
    from torch import nn

    class ChannelNorm(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.norm = nn.LayerNorm(d, eps=1e-6)

        def forward(self, x):
            return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    class Block(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.dw = nn.Conv2d(d, d, 7, padding=3, groups=d)
            self.ff = nn.Sequential(
                nn.LayerNorm(d, eps=1e-6), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)
            )
            self.gamma = nn.Parameter(torch.full((d,), 1e-6))

        def forward(self, x):
            y = self.ff(self.dw(x).permute(0, 2, 3, 1)) * self.gamma
            return x + y.permute(0, 3, 1, 2)

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            layers = [nn.Conv2d(6, width, 4, stride=4), ChannelNorm(width)]
            for i, depth in enumerate((3, 3, 9, 3)):
                d = width * (2**i)
                if i:
                    layers.extend([ChannelNorm(d // 2), nn.Conv2d(d // 2, d, 2, stride=2)])
                layers.extend(Block(d) for _ in range(depth))
            self.spatial = nn.Sequential(*layers)
            self.project = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, dim))
            self.temporal = nn.Sequential(nn.Conv1d(dim, dim, 3, padding=1), nn.GELU())
            self.norm = nn.LayerNorm(dim)

        def forward(self, x):
            b, c, t, h, w = x.shape
            frames = x.transpose(1, 2).reshape(b * t, c, h, w)
            features = self.spatial(frames).mean((-2, -1)).reshape(b, t, -1)
            z = self.project(features)
            z = self.norm(z + self.temporal(z.transpose(1, 2)).transpose(1, 2))
            return torch.cat([z.amax(1), z.mean(1)], dim=1)

    return Encoder()


def models(model, bp, mod):
    dim, depth, heads, width = SPECS[model[-1]]
    if model.startswith("vit"):
        enc = mod.PrithviViT(
            img_size=64,
            patch_size=(1, 16, 16),
            num_frames=5,
            in_chans=6,
            mlp_ratio=4.0,
            embed_dim=dim,
            depth=depth,
            num_heads=heads,
        )
    else:
        enc = cnn_encoder(width, dim)
    return enc, bp.Head(2 * dim + 20)


def embedding(model, bp, enc, x):
    return bp.embed(enc, x) if model.startswith("vit") else enc(x)


def count(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def cached_code():
    # Only the pinned architecture definition is needed. All encoders start from scratch.
    possible = []
    if os.getenv("RSE_CODE"):
        possible.append(Path(os.environ["RSE_CODE"]).expanduser())
    possible.append(
        Path.home()
        / ".cache/huggingface/hub/models--ibm-nasa-geospatial--Prithvi-EO-2.0-300M/blobs/ca95177f3a510961618d8ce4c5755b56a61e626a"
    )
    try:
        from huggingface_hub import hf_hub_download

        possible.append(
            Path(
                hf_hub_download(
                    "ibm-nasa-geospatial/Prithvi-EO-2.0-300M", "prithvi_mae.py", local_files_only=True
                )
            )
        )
    except Exception:
        pass
    for f in possible:
        if f.is_file() and sha(f) == PIN:
            return str(f.resolve())
    raise RuntimeError("Set RSE_CODE to the cached prithvi_mae.py used by the factorial experiment.")


def signature():
    return {
        f: sha(ROOT / f)
        for f in [
            "bench_common.py",
            "bench_prithvi.py",
            "rev_common.py",
            "train_static_transfer_v4.py",
        ]
    } | {
        "launcher": sha(HERE),
        "original_protocol": sha(BASELINE / "protocol.json"),
        "historical_scores": sha(OLD / "all_scores.csv"),
        "historical_signature": sha(OLD / "input_signature.json"),
    }


def plan():
    import numpy as np, torch, sklearn
    import bench_common as bc, bench_prithvi as bp

    torch.set_num_threads(4)
    need(bc.BASE.resolve() == ROOT and set(bc.ZONES) == set(ZONES), "Wrong project")
    need(torch.cuda.device_count() >= 2, "Use the Tunde environment with both P40s visible.")
    print("GPUs", [torch.cuda.get_device_name(i) for i in range(2)], "torch", torch.__version__)
    code = cached_code()
    hist = load(OLD / "input_signature.json")
    sig = signature()
    need(hist["inputs"]["code"] == PIN, "Prithvi code version mismatch")
    for name in [
        "bench_common.py",
        "bench_prithvi.py",
        "rev_common.py",
        "train_static_transfer_v4.py",
    ]:
        need(sig[name] == hist["scripts"][name], name + " changed since factorial study")
    for pkg, v in [
        ("torch", str(torch.__version__)),
        ("numpy", np.__version__),
        ("sklearn", sklearn.__version__),
    ]:
        need(v == hist[pkg], "Expected " + pkg + " " + hist[pkg] + ", found " + v)
    original = load(BASELINE / "protocol.json")
    need(
        original["hashes"]["rse_arch"] == EXPECTED_ARCH
        and original["years"] == [2000, 2006, 2012, 2018, 2024],
        "Unknown baseline protocol",
    )
    need(
        all(sig[k] == v for k, v in original["hashes"].items() if k != "rse_arch"),
        "Baseline signature mismatch",
    )
    need(list(bc.YEARS) == list(range(2000, 2025)), "Unexpected cache year order")
    need(len(os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")) >= 2, "Expose two GPUs")
    for zone, sp in product(ZONES, ("train", "val", "test")):
        x, y, d = bc.load_split(zone, sp)
        f = bc.cache_path(zone, sp)
        old = hist["inputs"][f.name]
        need(
            x.shape == (len(y), 25, 16, 32, 32) and y.shape == d.shape and set(np.unique(y)) == {0, 1},
            "Unexpected shape or labels " + f.name,
        )
        need(
            [
                f.stat().st_size,
                f.stat().st_mtime_ns,
                sha(bc.cache_path(zone, sp, "_y")),
                sha(bc.cache_path(zone, sp, "_dist_km")),
            ]
            == old,
            "Changed cache metadata or labels " + f.name,
        )
        if sp == "train":
            need(
                bp.detect_scale(x[:, :CUTOFF])[:2] == (10000.0, 0.0), "Optical units changed in " + zone
            )
    print("Verified 12 cached splits. Optical frames", YEARS, "Scaler and auxiliary years 2000-2018.")
    bp.CACHE = OUT / "private_code"
    bp.CACHE.mkdir(exist_ok=True)
    mod = bp.load_prithvi_module(code)
    params = {}
    for model in MODELS:
        enc, head = models(model, bp, mod)
        enc.eval()
        head.eval()
        with torch.no_grad():
            z = embedding(model, bp, enc, torch.zeros(1, 6, 5, 64, 64))
            y = head(torch.cat([z, torch.zeros(1, 20)], 1))
        need(y.shape == (1,) and torch.isfinite(y).all().item(), "Forward check failed " + model)
        params[model] = dict(encoder=count(enc), head=count(head), total=count(enc) + count(head))
        del enc, head, z, y
        gc.collect()
    need(all(params[m] == original["parameters"][m] for m in MODELS), "Unexpected model sizes")
    for size in SPECS:
        a, b = [params[m + "_" + size]["total"] for m in ("vit", "cnn")]
        print("%s  ViT %d  CNN %d  gap %+.3f%%" % (size, a, b, 100 * (b / a - 1)))
        need(abs(b / a - 1) <= 0.02, "Pair outside 2% parameter tolerance. Inspect model definition.")
    study = dict(
        hashes=sig,
        parameters=params,
        years=list(YEARS),
        rates=list(RATES),
        seeds=list(SEEDS),
        scaling="fixed HLS",
        initialization="random",
        batch=8,
        epochs=30,
        patience=5,
        head_lr=0.001,
        weight_decay=0.05,
        cnn_depths=[3, 3, 9, 3],
        model_definition="Shared ConvNeXt-style frame encoder, residual temporal Conv1d, max and mean pooling versus PrithviViT class and mean pooling",
        spec_fields=["vit_width", "vit_depth", "vit_heads", "cnn_stem_width"],
        scaler_aux_years=[2000, 2018],
        local_validation_positive_counts=LOCAL_POS,
        draws=DRAWS,
        calibration="Original and historical. Positive if p >= threshold. Maximize validation F1, largest threshold on ties. 50 local validation labels sampled without replacement in each of 20 paired draws. Platt logistic regression on clipped logits, C=1. Test never fitted.",
        primary_contrast="ViT minus CNN transfer AUC within each size after source-only rate selection",
        selection="Highest mean source validation AUC over five seeds for each model and source. Ties use 1e-5.",
        secondary="Full and near AUC, common rates, target omissions, calibration and threshold transfer",
        inference="Seed SD represents optimization variation. Directed transfers share zones. Parameter matching does not equalize computation.",
        versions={pkg: hist[pkg] for pkg in ("torch", "numpy", "sklearn")},
        specs={k: list(v) for k, v in SPECS.items()},
    )
    protocol = OUT / "protocol.json"
    if protocol.exists():
        need(load(protocol) == study, "Existing protocol differs. Do not mix configurations.")
    else:
        put(protocol, study)
    write_csv("manifest.csv", jobs())
    write_csv("parameters.csv", [dict(model=m, **v) for m, v in params.items()])
    pending = [j for j in jobs() if not done(j)]
    size = sum(params[j["model"]]["total"] * 4 for j in pending) / 2**30
    print(
        "Full fits remaining",
        len(pending),
        "of 80. Verified pilots",
        sum(done(j) for j in jobs(True)),
        "/ 2",
    )
    print(
        "Estimated checkpoint space %.1f GiB. Free %.1f GiB."
        % (size, shutil.disk_usage(OUT).free / 2**30)
    )
    return code, size


def train(j, run, code, device="cuda"):
    import numpy as np, torch
    import torch.nn.functional as F
    from sklearn.metrics import roc_auc_score
    import bench_common as bc, bench_prithvi as bp

    if device == "cuda":
        need(torch.cuda.device_count() == 1, "Expect one GPU per worker")
        torch.cuda.reset_peak_memory_stats()
        torch.set_num_threads(4)
    started = time.monotonic()
    cfg = load(OUT / "protocol.json")
    need(cfg["hashes"] == signature() and sha(code) == PIN, "Changed inputs or code")
    src, seed, m, smoke = j["source"], j["seed"], j["model"], j["pilot"]
    print("Training", j, flush=True)
    bp.CACHE = run / "code"
    bp.CACHE.mkdir()
    mod = bp.load_prithvi_module(code) if m.startswith("vit") else None
    need(
        cfg["years"] == list(YEARS) and list(bc.YEARS)[:CUTOFF] == list(range(2000, 2019)),
        "Year mismatch",
    )
    optical = bp.Optical([bc.YEARS[:CUTOFF].index(y) for y in YEARS], 10000.0, 0.0, 2)
    x, y, _ = bc.load_split(src, "train")
    mu, sd = bc.fit_scaler(x[:, :CUTOFF])
    need(np.isfinite(mu).all() and np.isfinite(sd).all() and (sd > 0).all(), "Scaler invalid")

    def split(z, sp):
        a, b, d = bc.load_split(z, sp)
        a = a[:, :CUTOFF]
        if smoke:
            idx = np.sort(np.r_[np.flatnonzero(b == 0)[:8], np.flatnonzero(b == 1)[:8]])
            a, b, d = a[idx], b[idx], d[idx]
        return a, b, d, bp.aux_feats(a, mu, sd)

    x, y, _, aux = split(src, "train")
    xv, yv, _, av = split(src, "val")
    bc.set_seed(seed)
    enc, head = models(m, bp, mod)
    enc = enc.to(device)
    head = head.to(device)
    need(count(enc) + count(head) == cfg["parameters"][m]["total"], "Parameter count changed")
    params = list(enc.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": enc.parameters(), "lr": float(j["lr"])},
            {"params": head.parameters(), "lr": 0.001},
        ],
        weight_decay=0.05,
    )
    rng = np.random.default_rng(seed)

    def forward(patches, a):
        z = embedding(m, bp, enc, optical(patches).to(device))
        return head(torch.cat([z, torch.from_numpy(a).to(device)], 1))

    @torch.no_grad()
    def predict(patches, a):
        enc.eval()
        head.eval()
        scores = np.concatenate(
            [
                torch.sigmoid(forward(patches[i : i + 16], a[i : i + 16])).cpu().numpy()
                for i in range(0, len(patches), 16)
            ]
        )
        need(np.isfinite(scores).all(), "Nonfinite predictions")
        return scores

    best, epoch_best, bad, state = -1, 0, 0, None
    curve = []
    start_fit = time.monotonic()
    for ep in range(1, 2 if smoke else 31):
        enc.train()
        head.train()
        losses = []
        for idx in bc.batches(len(x), 8, True, rng):
            idx = np.sort(idx)
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(
                forward(x[idx], aux[idx]), torch.from_numpy(y[idx]).to(device)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        score = float(roc_auc_score(yv, predict(xv, av)))
        train_loss = float(torch.stack(losses).mean().cpu())
        need(math.isfinite(train_loss), "Nonfinite loss")
        curve.append(dict(epoch=ep, loss=train_loss, source_val=score))
        print(
            f'{m} {src} {seed} {j["lr"]} epoch {ep} loss {train_loss:.5f} source val AUC {score:.6f}',
            flush=True,
        )
        if score > best + 1e-7:
            best, epoch_best, bad = score, ep, 0
            state = [
                {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
                for network in (enc, head)
            ]
        else:
            bad += 1
            if bad >= 5:
                break
    fit_time = time.monotonic() - start_fit
    enc.load_state_dict(state[0])
    head.load_state_dict(state[1])
    need(abs(float(roc_auc_score(yv, predict(xv, av))) - best) < 1e-6, "Checkpoint restoration failed")
    if not smoke:
        torch.save(
            dict(
                encoder=state[0],
                head=state[1],
                job=j,
                years=YEARS,
                mu=torch.tensor(mu),
                sd=torch.tensor(sd),
            ),
            run / "best.pt",
        )
    del opt, state
    rows = []
    for z in ZONES:
        for sp in ("val", "test"):
            a, b, d, u = split(z, sp)
            p = predict(a, u)
            name = run / f"{z}_{sp}.npz"
            np.savez_compressed(name, y=b.astype(np.uint8), p=p)
            with np.load(name) as stored:
                need(
                    np.array_equal(b, stored["y"]) and np.array_equal(p, stored["p"]),
                    "Prediction save failed",
                )
            if sp != "test":
                continue
            auc = float(roc_auc_score(b, p))
            keep = (b == 1) | (d <= 2)
            hard = float(roc_auc_score(b[keep], p[keep])) if np.unique(b[keep]).size == 2 else None
            need(smoke or hard is not None, "Undefined near-floodplain AUC")
            rows.append(
                dict(
                    model=m,
                    lr=j["lr"],
                    source=src,
                    target=z,
                    seed=seed,
                    source_val_auc=best,
                    auc=auc,
                    hard2km=hard,
                    origin="new",
                )
            )
    info = dict(
        job=j,
        rows=rows,
        curve=curve,
        best_epoch=epoch_best,
        fit_seconds=fit_time,
        total_seconds=time.monotonic() - started,
        peak_MiB=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0,
    )
    put(run / "metrics.json", info)


def done(j):
    f = path(j) / "complete.json"
    if not f.exists():
        return False
    stamp = load(f)
    run = f.parent / stamp["attempt"]
    need(
        stamp["job"] == j and stamp["protocol"] == sha(OUT / "protocol.json"),
        "Incompatible record " + str(f),
    )
    for name, size in stamp["files"].items():
        fp = run / name
        need(fp.is_file() and fp.stat().st_size == size and size > 0, "Damaged output " + str(fp))
    need(stamp["metrics"] == sha(run / "metrics.json"), "Changed metrics " + str(f))
    return True


def finish(j, run):
    r = load(run / "metrics.json")
    need(
        r["job"] == j and len(r["rows"]) == 4 and {v["target"] for v in r["rows"]} == set(ZONES),
        "Bad fit outputs",
    )
    for v in r["rows"]:
        need(
            all(v[k] == j[k] for k in ("model", "lr", "source", "seed"))
            and finite_auc(v["auc"])
            and finite_auc(v["source_val_auc"])
            and (j["pilot"] or finite_auc(v["hard2km"])),
            "Bad scores",
        )
    names = ["metrics.json"] + [f"{z}_{sp}.npz" for z, sp in product(ZONES, ["val", "test"])]
    if not j["pilot"]:
        names.append("best.pt")
    sizes = {k: (run / k).stat().st_size for k in names}
    need(min(sizes.values()) > 0, "Empty file")
    put(
        path(j) / "complete.json",
        dict(
            job=j,
            attempt=run.name,
            protocol=sha(OUT / "protocol.json"),
            metrics=sha(run / "metrics.json"),
            files=sizes,
        ),
    )


def stage(pilot, code):
    stopped = threading.Event()
    devices = os.getenv("CUDA_VISIBLE_DEVICES", "0,1").split(",")

    def work(g):
        try:
            for j in jobs(pilot):
                if stopped.is_set():
                    return
                if j["gpu"] != g or done(j):
                    continue
                need(shutil.disk_usage(OUT).free > 4 * 2**30, "Free disk space then resume")
                run = path(j) / datetime.datetime.now().strftime("attempt_%Y%m%d_%H%M%S_%f")
                run.mkdir(parents=True)
                put(run / "job.json", j)
                put(OUT / f"gpu{g}.json", dict(job=j, log=str(run / "run.log")))
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=devices[g].strip(),
                    PYTHONUNBUFFERED="1",
                    OMP_NUM_THREADS="4",
                    MKL_NUM_THREADS="4",
                )
                print(f"START GPU {g} {j}", flush=True)
                with (run / "run.log").open("w") as log:
                    ret = subprocess.run(
                        [sys.executable, "-u", str(HERE), "worker", str(run), code],
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                if ret.returncode:
                    print((run / "run.log").read_text(errors="replace")[-2500:], flush=True)
                    raise RuntimeError("See " + str(run / "run.log"))
                finish(j, run)
                print(f"DONE GPU {g} {j}", flush=True)
        except BaseException:
            stopped.set()
            raise

    with ThreadPoolExecutor(2) as ex:
        workers = [ex.submit(work, g) for g in (0, 1)]
        for task in workers:
            task.result()
    need(all(done(j) for j in jobs(pilot)), "Incomplete stage")
    print("Verified 2 pilots" if pilot else "Verified 80 full fits", flush=True)


def status():
    for p in [True, False]:
        js = list(jobs(p))
        ready = [j for j in js if done(j)]
        print("Pilot" if p else "Full", len(ready), "/", len(js))
        if not p:
            for model in NEW:
                print(model, sum(j["model"] == model for j in ready), "/ 40")
    for g in [0, 1]:
        fp = OUT / f"gpu{g}.json"
        if fp.exists():
            log = Path(load(fp)["log"])
            print("GPU", g, "last scheduled", log)
            if log.exists():
                print("\n".join(log.read_text(errors="replace").splitlines()[-2:]))


def read_fits(root):
    """Read complete attempts, never glob stale runs. Preserve original validation selection."""
    ph = sha(root / "protocol.json")
    cfg = load(root / "protocol.json")
    if root == BASELINE:
        need(cfg["hashes"]["rse_arch"] == EXPECTED_ARCH, "Unexpected architecture run")
    else:
        need(cfg["hashes"] == signature(), "Follow-up protocol mismatch")
    items = {}
    for j in jobs():
        base = root / path(j).relative_to(OUT)
        stamp = load(base / "complete.json")
        run = base / stamp["attempt"]
        need(
            stamp["protocol"] == ph
            and stamp["job"] == j
            and stamp["metrics"] == sha(run / "metrics.json"),
            "Incompatible fit " + str(base),
        )
        meta = load(run / "metrics.json")
        need(
            meta["job"] == j
            and len(meta["rows"]) == 4
            and {r["target"] for r in meta["rows"]} == set(ZONES),
            "Incomplete scores",
        )
        vals = {r["source_val_auc"] for r in meta["rows"]}
        need(len(vals) == 1 and finite_auc(next(iter(vals))), "Validation mismatch")
        items[j["model"], j["source"], j["lr"], j["seed"]] = (run, meta, next(iter(vals)))
    choice = {}
    for m, s in product(MODELS, ZONES):
        choice[m, s] = max(RATES, key=lambda lr: mean(items[m, s, lr, k][2] for k in SEEDS))
    return items, choice


def f1_threshold(y, p):
    import numpy as np

    # End of each tied-score group. Compare fractions exactly.
    order = np.argsort(-p, kind="stable")
    score = p[order]
    ends = np.flatnonzero(np.r_[score[1:] != score[:-1], True])
    tp = y[order].cumsum()[ends]
    return float(score[ends[np.argmax(2 * tp / (ends + 1 + y.sum()))]])


def operating(y, p, t, near):
    import numpy as np

    pred = p >= t
    pos = y == 1
    neg = ~pos
    tp = int((pos & pred).sum())
    fp = int((neg & pred).sum())
    fn = int(pos.sum()) - tp
    return dict(
        threshold=float(t),
        f1=2 * tp / (2 * tp + fp + fn),
        fnr=fn / int(pos.sum()),
        fpr=fp / int(neg.sum()),
        near_fpr=float(pred[near & neg].mean()),
        precision=tp / max(1, tp + fp),
        flagged=float(pred.mean()),
    )


def prob_metrics(y, p):
    import numpy as np

    bins = np.minimum((p * 10).astype(int), 9)
    return dict(
        brier=float(np.mean((y - p) ** 2)),
        ece=float(np.abs(np.bincount(bins, weights=y - p, minlength=10)).sum() / len(y)),
    )


def local_draws(y, z):
    import numpy as np

    n = LOCAL_POS[z]
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    need(len(pos) >= n and len(neg) >= 50 - n, "Insufficient target-validation labels " + z)
    # Matched draws across all sources, seeds, models and periods.
    rng = np.random.default_rng(194701 + ZONES.index(z))
    return [
        np.sort(np.r_[rng.choice(pos, n, replace=False), rng.choice(neg, 50 - n, replace=False)])
        for _ in range(DRAWS)
    ]


def grouped(rows, by, fields):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in by), []).append(row)
    return [
        dict(**dict(zip(by, key)), n=len(rr), **{k: mean(float(x[k]) for x in rr) for k in fields})
        for key, rr in sorted(groups.items())
    ]


def calibrate(root, prefix):
    import numpy as np
    from sklearn.metrics import roc_auc_score, average_precision_score
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits
    import bench_common as bc

    print("Checking saved predictions:", prefix, flush=True)
    items, choice = read_fits(root)
    hist = load(OLD / "input_signature.json")
    ref = {}
    draws = {}
    for z, sp in product(ZONES, ["val", "test"]):
        _, y, d = bc.load_split(z, sp)
        entry = hist["inputs"][bc.cache_path(z, sp).name]
        need(
            [sha(bc.cache_path(z, sp, suffix)) for suffix in ["_y", "_dist_km"]] == entry[2:],
            "Changed labels or distances",
        )
        need(set(np.unique(y)) == {0, 1} and len(d) == len(y), "Invalid cache")
        ref[z, sp] = (y.astype(int), d <= 2)
        if sp == "val":
            draws[z] = local_draws(y, z)

    def scores(run, z, sp):
        f = run / (z + "_" + sp + ".npz")
        y, near = ref[z, sp]
        with np.load(f, allow_pickle=False) as data:
            need(np.array_equal(y, data["y"]), "Label mismatch " + str(f))
            p = data["p"].astype(float)
        need(
            p.shape == y.shape and np.all(np.isfinite(p) & (p >= 0) & (p <= 1)), "Bad scores " + str(f)
        )
        return y, p, near

    def logits(p):
        q = np.clip(p, 1e-6, 1 - 1e-6)
        return (np.log(q) - np.log1p(-q))[:, None]

    raw = []
    repeated = []
    audits = []
    with threadpool_limits(limits=1):
        for m, s, k in product(MODELS, ZONES, SEEDS):
            rate = choice[m, s]
            run, meta, v = items[m, s, rate, k]
            srcy, srcp, _ = scores(run, s, "val")
            need(
                abs(roc_auc_score(srcy, srcp) - v) < 1e-6, "Source validation check failed " + str(run)
            )
            threshold = f1_threshold(srcy, srcp)
            for z in ZONES:
                if s == z:
                    continue
                vy, vp, _ = scores(run, z, "val")
                y, p, near = scores(run, z, "test")
                keep = near | (y == 1)
                need(np.any(near & (y == 0)), "No nearby negatives")
                a = roc_auc_score(y, p)
                b = roc_auc_score(y[keep], p[keep])
                r = next(r for r in meta["rows"] if r["target"] == z)
                need(
                    abs(a - r["auc"]) < 1e-7 and abs(b - r["hard2km"]) < 1e-7,
                    "Target AUC mismatch " + str(run),
                )
                tag = dict(model=m, source=s, target=z, seed=k, lr=rate)
                audits.append(
                    dict(
                        **tag,
                        source_val_auc=v,
                        test_auc=a,
                        near_auc=b,
                        ap=average_precision_score(y, p),
                        source_val_sha=sha(run / (s + "_val.npz")),
                        target_val_sha=sha(run / (z + "_val.npz")),
                        test_sha=sha(run / (z + "_test.npz")),
                    )
                )
                for rule, t in [("fixed_05", 0.5), ("source_F1", threshold)]:
                    raw.append(dict(**tag, rule=rule, **operating(y, p, t, near), **prob_metrics(y, p)))
                for i, idx in enumerate(draws[z]):
                    yy, pp = vy[idx], vp[idx]
                    local = f1_threshold(yy, pp)
                    fit = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500).fit(logits(pp), yy)
                    need(fit.n_iter_[0] < 500, "Calibration failed to converge")
                    cal = fit.predict_proba(logits(p))[:, 1]
                    for rule, pr, t in [("local_F1_50", p, local), ("local_Platt50_at_05", cal, 0.5)]:
                        repeated.append(
                            dict(
                                **tag,
                                rule=rule,
                                draw=i,
                                **operating(y, pr, t, near),
                                **prob_metrics(y, pr),
                            )
                        )
    fields = ["threshold", "f1", "fnr", "fpr", "near_fpr", "precision", "flagged", "brier", "ece"]
    keys = ["model", "source", "target", "seed", "lr", "rule"]
    for r in grouped(repeated, keys, fields):
        need(r.pop("n") == DRAWS, "Missing draw")
        raw.append(r)
    need(len(audits) == 120 and len(raw) == 480 and len(repeated) == 4800, "Calibration row count")
    for n, seq in [
        ("predictions", audits),
        ("calibration", raw),
        ("draws", repeated),
        ("by_direction", grouped(raw, ["model", "rule", "source", "target"], fields)),
        ("by_seed", grouped(raw, ["model", "rule", "seed"], fields)),
        ("by_target", grouped(raw, ["model", "rule", "target"], fields)),
    ]:
        write_csv(prefix + "_" + n + ".csv", seq)
    sums = grouped(raw, ["model", "rule"], fields)
    for row in sums:
        need(row["n"] == 60, "Incomplete evaluation")
        print(
            prefix,
            row["model"],
            row["rule"],
            "F1 %.4f Brier %.4f FPR %.4f" % (row["f1"], row["brier"], row["fpr"]),
            flush=True,
        )
    if root == BASELINE:
        for m, auc, brier in [("vit_S", 0.9151030943, 0.3127), ("cnn_S", 0.877487325, 0.2452)]:
            need(
                abs(mean(r["test_auc"] for r in audits if r["model"] == m) - auc) < 1e-6,
                "Original AUC mismatch",
            )
            need(
                abs(
                    next(r["brier"] for r in sums if r["model"] == m and r["rule"] == "fixed_05")
                    - brier
                )
                < 0.0001,
                "Original Brier mismatch",
            )
    write_csv(prefix + "_summary.csv", sums)
    put(
        OUT / (prefix + "_checked.json"),
        dict(
            protocol=sha(root / "protocol.json"),
            launcher=sha(HERE),
            draws=DRAWS,
            local_positive_counts=LOCAL_POS,
            source_selection="mean validation AUC across seeds",
            directions=12,
            prediction_sets=len(audits),
        ),
    )


def compare():
    output = []
    rates = []
    times = []
    paired = []
    summaries = []
    changes = []
    for root, label in [(BASELINE, "original"), (OUT, "historical")]:
        by, picks = read_fits(root)
        for (m, s, lr, k), (run, meta, val) in by.items():
            times.append(
                dict(
                    period=label,
                    model=m,
                    source=s,
                    seed=k,
                    lr=lr,
                    best=meta["best_epoch"],
                    epochs=len(meta["curve"]),
                    seconds=meta["total_seconds"],
                    peak_MiB=meta["peak_MiB"],
                )
            )
            for r in meta["rows"]:
                output.append(dict(period=label, selected=int(picks[m, s] == lr), **r))
        for (m, s), rate in picks.items():
            rates.append(
                dict(
                    period=label,
                    model=m,
                    source=s,
                    selected=rate,
                    **{lr: mean(by[m, s, lr, k][2] for k in SEEDS) for lr in RATES},
                )
            )
        for rule in ["selected", *RATES]:
            for s, t, k in product(ZONES, ZONES, SEEDS):
                if s == t:
                    continue
                row = dict(period=label, rule=rule, source=s, target=t, seed=k)
                for m in MODELS:
                    lr = picks[m, s] if rule == "selected" else rule
                    r = next(v for v in by[m, s, lr, k][1]["rows"] if v["target"] == t)
                    row[m + "_lr"] = lr
                    for metric in ("auc", "hard2km"):
                        row[m + "_" + metric] = r[metric]
                for metric in ("auc", "hard2km"):
                    row["gap_" + metric] = row["vit_S_" + metric] - row["cnn_S_" + metric]
                paired.append(row)
    need(len(output) == 640 and len(paired) == 360, "Missing comparison rows")
    fields = [m + "_" + q for m, q in product(["vit_S", "cnn_S", "gap"], ["auc", "hard2km"])]
    for label, rule, omit in product(
        ["original", "historical"], ["selected", *RATES], ["none", *ZONES, "KA_pair"]
    ):
        aa = [
            x
            for x in paired
            if x["period"] == label
            and x["rule"] == rule
            and x["target"] != omit
            and not (omit == "KA_pair" and {x["source"], x["target"]} == {"Kogi", "Anambra"})
        ]
        dd = grouped(aa, ["source", "target"], fields)
        ss = grouped(aa, ["seed"], fields)
        avg = dict(
            period=label,
            rule=rule,
            omit_target=omit,
            directions=len(dd),
            **{f: mean(x[f] for x in dd) for f in fields},
        )
        for f in ["gap_auc", "gap_hard2km"]:
            avg[f + "_sd"] = stdev(x[f] for x in ss)
            avg[f + "_wins"] = sum(x[f] > 0 for x in dd)
        summaries.append(avg)
        if rule == "selected" and omit == "none":
            print(
                label,
                "transfer ViT %.5f CNN %.5f gap %+.5f near gap %+.5f"
                % (avg["vit_S_auc"], avg["cnn_S_auc"], avg["gap_auc"], avg["gap_hard2km"]),
            )
    for row in summaries:
        if row["period"] != "historical":
            continue
        ref = next(
            x
            for x in summaries
            if x["period"] == "original"
            and x["rule"] == row["rule"]
            and x["omit_target"] == row["omit_target"]
        )
        changes.append(
            dict(
                rule=row["rule"], omit_target=row["omit_target"], **{f: row[f] - ref[f] for f in fields}
            )
        )
    for name, rows in [
        ("all_scores", output),
        ("choices", rates),
        ("timing", times),
        ("paired", paired),
        ("sensitivity", summaries),
        ("historical_minus_original", changes),
        ("directions", grouped(paired, ["period", "rule", "source", "target"], fields)),
        ("seed_means", grouped(paired, ["period", "rule", "seed"], fields)),
    ]:
        write_csv(name + ".csv", rows)


def package(complete):
    dest = OUT / ("RSE_Followup_Results.zip" if complete else "RSE_Calibration_Results.zip")
    files = [HERE, BASELINE / "protocol.json"]
    if complete:
        files.extend(
            OUT / n
            for n in [
                "protocol.json",
                "parameters.csv",
                "manifest.csv",
                "all_scores.csv",
                "choices.csv",
                "timing.csv",
                "paired.csv",
                "sensitivity.csv",
                "historical_minus_original.csv",
                "directions.csv",
                "seed_means.csv",
            ]
        )
    for prefix in (["original", "historical"] if complete else ["original"]):
        files.extend(
            OUT / (prefix + "_" + n + ".csv")
            for n in [
                "predictions",
                "calibration",
                "draws",
                "by_direction",
                "by_seed",
                "by_target",
                "summary",
            ]
        )
        files.append(OUT / (prefix + "_checked.json"))
    temp = dest.with_suffix(".part")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, "baseline_protocol.json" if f.parent == BASELINE else f.name)
        z.writestr(
            "README.txt",
            """Small models, five seeds and 12 directed transfers. No pooled patch weighting.
Original years 2000/2006/2012/2018/2024. Historical 2000/2004/2009/2014/2018.
All 19 annual slices up to 2018 used for historical auxiliary features and source scaler.
The time window and spacing both change. Both evaluations are retrospective.
Selection maximizes mean source validation AUC over five seeds at each period. Common-rate results also reported.
Differences are ViT-S minus CNN-S. Historical minus original is a change in this contrast or a model-specific change.
KA_pair removes Kogi-Anambra in both directions. Other omissions exclude incoming transfers only.
Seeds describe training variation. Sources and targets are shared, so directions are dependent.
Calibration uses validation labels only. Local draws select 3 positives in Anambra/Sokoto and 5 in Kogi/Borno
among 50 samples, approximating the designed test mix. The class mix is assumed, not population prevalence.
Indices are sampled without replacement per draw, shared across models, sources, seeds and windows.
F1 thresholds maximize validation F1 with largest-threshold tie break. Local Platt fits logistic regression
on clipped logits (C=1, intercept) and uses 0.5. Ten equal-width ECE bins. Near FPR uses negatives within 2 km.
Raw probabilities are unchanged by F1 thresholding, so Brier and ECE are identical across threshold-only rows.
Each local metric averages 20 draws before averaging seeds and transfers. The draws are not independent regions.
""",
        )
    with zipfile.ZipFile(temp) as z:
        need(z.testzip() is None, "Bad export")
    temp.replace(dest)
    print("Export", dest, flush=True)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "action", choices=["plan", "calibrate", "smoke", "run", "summary", "status", "worker"]
    )
    p.add_argument("extra", nargs="*")
    a = p.parse_args()
    if a.action == "worker":
        run = Path(a.extra[0]).resolve()
        need(OUT in run.parents, "Invalid worker output")
        return train(load(run / "job.json"), run, a.extra[1])
    if a.action == "status":
        status()
        for f in ["RSE_Calibration_Results.zip", "RSE_Followup_Results.zip"]:
            print(f, "ready" if (OUT / f).exists() else "pending")
        return
    need(
        (ROOT / "bench_common.py").is_file() and (BASELINE / "protocol.json").is_file(),
        "Run from /data/workzone/akere/Project in Tunde",
    )
    OUT.mkdir(exist_ok=True)
    with (OUT / "queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Queue already active. Use status.")
        if a.action in ("plan", "run", "smoke"):
            code, space = plan()
            if a.action == "plan":
                return
            if a.action == "smoke":
                return stage(True, code)
            need(shutil.disk_usage(OUT).free / 2**30 > space * 1.05 + 5, "Not enough disk space")
        if a.action == "summary":
            need(all(done(j) for j in jobs()), "Not all historical fits are complete")
        try:
            calibrate(BASELINE, "original")
            package(False)
            ok = True
        except Exception:
            if a.action != "run":
                raise
            traceback.print_exc()
            print(
                "Original calibration unavailable. Historical fits will continue in their own folder. Check original validation files.",
                flush=True,
            )
            ok = False
        if a.action == "calibrate":
            return
        if a.action == "run":
            stage(True, code)
            stage(False, code)
        compare()
        calibrate(OUT, "historical")
        need(ok, "Historical analysis saved. Fix original calibration inputs, then run summary.")
        package(True)
        print("COMPLETE: 80 historical fits and both calibration analyses verified.", flush=True)


if __name__ == "__main__":
    main()
