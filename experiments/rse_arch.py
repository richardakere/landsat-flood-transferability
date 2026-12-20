#!/usr/bin/env python3
"""Capacity-matched comparison for the four-zone Project. Python 3.9+.
Run in the same environment as rse_p40.py. No network downloads or new packages.
  python rse_arch.py plan      # audit inputs and run shape checks
  python rse_arch.py smoke     # five short GPU pilots on real patches
  python rse_arch.py run       # audit, pilots, then finish the queue, summarize
  python rse_arch.py status    # read progress
  python rse_arch.py summary   # rebuild the tables and compact export
"""

import argparse, csv, datetime, fcntl, gc, hashlib, json, math, os, shutil
import subprocess, sys, threading, time, zipfile
from pathlib import Path
from itertools import product
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, stdev

ROOT = Path.cwd().resolve()
HERE = Path(__file__).resolve()
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results_rse_arch_v1"
OLD = ROOT / "results_rse_factorial_v2"
ZONES = ("Anambra", "Kogi", "Sokoto", "Borno")
SEEDS = (42, 123, 456, 789, 2024)
RATES = ("1e-5", "1e-4")
YEARS = (2000, 2006, 2012, 2018, 2024)
# ViT width, depth, heads, CNN stem channels.
SPECS = {"S": (384, 12, 6, 84), "B": (768, 12, 12, 167), "L": (1024, 24, 16, 316)}
NEW = ("vit_S", "cnn_S", "vit_B", "cnn_B", "cnn_L")
MODELS = NEW + ("vit_L",)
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
        OUT
        / ("pilots" if j["pilot"] else "fits")
        / j["model"]
        / j["lr"]
        / j["source"]
        / str(j["seed"])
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


def prior():
    rows = []
    for r in read_csv(OLD / "all_scores.csv"):
        if r["cell"] not in ("rnd_fixed_1e-5", "rnd_fixed_1e-4"):
            continue
        need(
            r["init"] == "random" and r["scaler"] == "fixed" and r["cell"] == "rnd_fixed_" + r["lr"],
            "Wrong prior design",
        )
        rows.append(
            dict(
                model="vit_L",
                lr=r["lr"],
                source=r["source"],
                target=r["target"],
                seed=int(r["seed"]),
                source_val_auc=float(r["source_val_auc"]),
                auc=float(r["auc"]),
                hard2km=float(r["hard2km"]),
                origin="historical",
            )
        )
    expect = set(product(RATES, ZONES, ZONES, SEEDS))
    need(
        len(rows) == 160 and {(r["lr"], r["source"], r["target"], r["seed"]) for r in rows} == expect,
        "Expected 40 archived random fixed-HLS ViT-L fits with 4 targets each",
    )
    for r in rows:
        need(
            all(finite_auc(r[k]) for k in ["source_val_auc", "auc", "hard2km"]),
            "Invalid historical AUC",
        )
    for lr, reference in zip(RATES, [0.8742189463583767, 0.9111363419078187]):
        avg = mean(r["auc"] for r in rows if r["lr"] == lr and r["source"] != r["target"])
        need(abs(avg - reference) < 1e-8, "Unexpected archived mean for " + lr)
    return rows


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
        "rse_arch": sha(HERE),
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
    prior()
    for zone, sp in product(ZONES, ("train", "val", "test")):
        x, y, d = bc.load_split(zone, sp)
        f = bc.cache_path(zone, sp)
        old = hist["inputs"][f.name]
        need(
            x.shape == (len(y), 25, 16, 32, 32)
            and y.shape == d.shape
            and set(np.unique(y)) == {0, 1},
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
            need(bp.detect_scale(x)[:2] == (10000.0, 0.0), "Optical units changed in " + zone)
    print("Verified 12 cache entries and 40 historical fits.")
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
        historical_cells=["rnd_fixed_1e-5", "rnd_fixed_1e-4"],
        historical_note="Historical metric rows identify cells and seeds. Original batch sizes and all optimizer settings cannot be checked from these rows alone.",
        primary_contrast="ViT minus CNN transfer AUC within each size after source-only rate selection",
        selection="Highest mean source validation AUC over five seeds for each model and source. Ties use 1e-5.",
        secondary="Both common rates, near-floodplain negatives, geographic omission and humid-to-dry subsets",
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
        "of 200. Verified pilots",
        sum(done(j) for j in jobs(True)),
        "/ 5",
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
    started = time.monotonic()
    cfg = load(OUT / "protocol.json")
    need(cfg["hashes"] == signature() and sha(code) == PIN, "Changed inputs or code")
    src, seed, m, smoke = j["source"], j["seed"], j["model"], j["pilot"]
    print("Training", j, flush=True)
    bp.CACHE = run / "code"
    bp.CACHE.mkdir()
    mod = bp.load_prithvi_module(code) if m.startswith("vit") else None
    optical = bp.Optical([bc.YEARS.index(y) for y in YEARS], 10000.0, 0.0, 2)
    x, y, _ = bc.load_split(src, "train")
    mu, sd = bc.fit_scaler(x)
    need(np.isfinite(mu).all() and np.isfinite(sd).all() and (sd > 0).all(), "Scaler invalid")

    def split(z, sp):
        a, b, d = bc.load_split(z, sp)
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
    need(
        abs(float(roc_auc_score(yv, predict(xv, av))) - best) < 1e-6, "Checkpoint restoration failed"
    )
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
    print("Verified 5 pilots" if pilot else "Verified 200 full fits", flush=True)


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


def summarize():
    cfg = load(OUT / "protocol.json")
    need(cfg["hashes"] == signature(), "Code or reference file changed")
    params = cfg["parameters"]
    allrows = prior()
    timing = []
    for j in jobs():
        need(done(j), "Finish all fits before summarizing. Check status.")
        base = path(j)
        d = load(base / load(base / "complete.json")["attempt"] / "metrics.json")
        allrows.extend(d["rows"])
        timing.append(
            dict(
                **j,
                best_epoch=d["best_epoch"],
                epochs=len(d["curve"]),
                fit_seconds=d["fit_seconds"],
                total_seconds=d["total_seconds"],
                peak_MiB=d["peak_MiB"],
            )
        )
    fields = ("model", "lr", "source", "target", "seed")
    idx = {tuple(row[k] for k in fields): row for row in allrows}
    need(
        len(allrows) == len(idx) == 960
        and set(idx) == set(product(MODELS, RATES, ZONES, ZONES, SEEDS)),
        "Missing or duplicated fit-target entries",
    )
    picks = {}
    choices = []
    for m, z in product(MODELS, ZONES):
        vals = {}
        for lr in RATES:
            vals[lr] = mean(idx[m, lr, z, z, s]["source_val_auc"] for s in SEEDS)
        selected = max(RATES, key=vals.get)  # tie goes to 1e-5
        picks[m, z] = selected
        choices.append(
            dict(model=m, source=z, lr=selected, val_1e5=vals["1e-5"], val_1e4=vals["1e-4"])
        )
    tables = []
    pairs = []
    differences = []
    for rule in ("selected",) + RATES:

        def row(m, z, t, s):
            lr = picks[m, z] if rule == "selected" else rule
            return idx[m, lr, z, t, s]

        for m in MODELS:
            tr = [row(m, z, t, s) for z, t, s in product(ZONES, ZONES, SEEDS) if z != t]
            byseed = [mean(r["auc"] for r in tr if r["seed"] == s) for s in SEEDS]
            v = dict(
                rule=rule,
                model=m,
                trainable=params[m]["total"],
                within=mean(row(m, z, z, s)["auc"] for z, s in product(ZONES, SEEDS)),
                transfer=mean(byseed),
                seed_sd=stdev(byseed),
                hard2km=mean(r["hard2km"] for r in tr),
                below_chance=sum(r["auc"] < 0.5 for r in tr),
            )
            for target in ZONES:
                v["into_" + target] = mean(r["auc"] for r in tr if r["target"] == target)
            tables.append(v)
            print(
                "%s %s  within %.5f  transfer %.5f  near %.5f"
                % (rule, m, v["within"], v["transfer"], v["hard2km"])
            )
        for size in SPECS:
            group = []
            for z, t, s in product(ZONES, ZONES, SEEDS):
                if z == t:
                    continue
                a, b = [row(m + "_" + size, z, t, s) for m in ("vit", "cnn")]
                group.append(
                    dict(
                        rule=rule,
                        size=size,
                        source=z,
                        target=t,
                        seed=s,
                        vit_lr=a["lr"],
                        cnn_lr=b["lr"],
                        vit=a["auc"],
                        cnn=b["auc"],
                        gap=a["auc"] - b["auc"],
                        near_gap=a["hard2km"] - b["hard2km"],
                    )
                )
            pairs.extend(group)
            wet = ("Anambra", "Kogi")
            for name, keep in (
                [
                    ("all", lambda r: True),
                    ("humid_to_dry", lambda r: r["source"] in wet and r["target"] not in wet),
                    ("other_eight", lambda r: r["source"] not in wet or r["target"] in wet),
                    ("no_overlap_pair", lambda r: r["source"] not in wet or r["target"] not in wet),
                ]
                + [("omit_target_" + t, lambda r, t=t: r["target"] != t) for t in ZONES]
                + [
                    ("omit_zone_" + t, lambda r, t=t: t not in (r["source"], r["target"]))
                    for t in ZONES
                ]
            ):
                sub = [r for r in group if keep(r)]
                byseed = [mean(r["gap"] for r in sub if r["seed"] == s) for s in SEEDS]
                dirs = {(r["source"], r["target"]) for r in sub}
                wins = sum(
                    mean(r["gap"] for r in sub if (r["source"], r["target"]) == d) > 0 for d in dirs
                )
                differences.append(
                    dict(
                        rule=rule,
                        size=size,
                        scope=name,
                        directions=len(dirs),
                        vit_minus_cnn=mean(byseed),
                        seed_sd=stdev(byseed),
                        win_directions=wins,
                        near_gap=mean(r["near_gap"] for r in sub),
                    )
                )
    write_csv("all_scores.csv", allrows)
    write_csv("timing.csv", timing)
    write_csv("source_choices.csv", choices)
    write_csv("performance.csv", tables)
    write_csv("paired.csv", pairs)
    write_csv("gaps.csv", differences)
    export = [
        "protocol.json",
        "manifest.csv",
        "parameters.csv",
        "all_scores.csv",
        "timing.csv",
        "source_choices.csv",
        "performance.csv",
        "paired.csv",
        "gaps.csv",
    ]
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.6), sharey=True, layout="constrained")
        for ax, rule, title in zip(
            axes, ("selected",) + RATES, ("Source-selected rate", "Rate 1e−5", "Rate 1e−4")
        ):
            for family, label, marker, color in [
                ("vit", "ViT", "o", "#006963"),
                ("cnn", "CNN", "s", "#b74b22"),
            ]:
                pts = sorted(
                    [r for r in tables if r["rule"] == rule and r["model"].startswith(family)],
                    key=lambda r: r["trainable"],
                )
                ax.errorbar(
                    [r["trainable"] / 1e6 for r in pts],
                    [r["transfer"] for r in pts],
                    yerr=[r["seed_sd"] for r in pts],
                    label=label,
                    marker=marker,
                    color=color,
                    capsize=3,
                )
            ax.set_xscale("log")
            ax.set_xticks([22, 87, 305], ["22", "87", "305"])
            ax.minorticks_off()
            ax.set_title(title, fontsize=11)
            ax.grid(axis="y", alpha=0.25)
        axes[0].set_ylabel("Mean transfer AUC ± 1 seed SD")
        axes[0].legend(frameon=False)
        fig.supxlabel("Trainable parameters (millions, log scale)", fontsize=10)
        fig.savefig(OUT / "capacity.pdf")
        plt.close(fig)
        export.append("capacity.pdf")
    except Exception as exc:
        print("Optional plot skipped:", exc)
    pack = OUT / "RSE_Architecture_Results.zip"
    with zipfile.ZipFile(pack.with_suffix(".tmp"), "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in export:
            zf.write(OUT / fn, fn)
    pack.with_suffix(".tmp").replace(pack)
    print("Export:", pack)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("action", choices=["plan", "smoke", "run", "status", "summary", "worker"])
    p.add_argument("extra", nargs="*")
    a = p.parse_args()
    if a.action == "worker":
        run = Path(a.extra[0]).resolve()
        need(OUT in run.parents, "Invalid attempt path")
        return train(load(run / "job.json"), run, a.extra[1])
    if a.action == "status":
        return status()
    need(
        (ROOT / "bench_prithvi.py").exists() and (OLD / "all_scores.csv").exists(),
        "Run from /data/workzone/akere/Project after the factorial study.",
    )
    OUT.mkdir(exist_ok=True)
    with (OUT / "queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Already running. Use status.")
        if a.action == "summary":
            return summarize()
        code, space = plan()
        if a.action == "plan":
            return
        if a.action == "run" and space:
            need(
                shutil.disk_usage(OUT).free / 2**30 > space * 1.04 + 5,
                "Insufficient free space for remaining checkpoints",
            )
        stage(True, code)
        if a.action == "run":
            stage(False, code)
            summarize()


if __name__ == "__main__":
    main()
