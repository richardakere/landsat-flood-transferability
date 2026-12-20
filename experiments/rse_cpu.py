#!/usr/bin/env python3
"""CPU-only post-hoc diagnostics for the Nigerian four-zone V4 experiment.
python rse_cpu.py run                 # complete factorial fits, no GPU
python rse_cpu.py arch                # after all architecture fits and summary
python rse_cpu.py scores ARCHIVE.zip  # portable aggregate-only check
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse, csv, hashlib, io, json, sys, zipfile, datetime
from pathlib import Path
from itertools import product, permutations
from statistics import mean, stdev
import numpy as np

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
FAC = ROOT / "results_rse_factorial_v2"
ARCH = ROOT / "results_rse_arch_v1"
CACHE = ROOT / "bench_cache"
Z = ("Anambra", "Kogi", "Sokoto", "Borno")
S = (42, 123, 456, 789, 2024)
LR = ("1e-5", "1e-4")
BLOCKS = {"Anambra": [3, 5, 8], "Kogi": [6, 10, 13], "Sokoto": [9, 10, 13], "Borno": [7, 8, 16]}
FAMILIES = ("pt_fixed", "rnd_fixed", "pt_source", "rnd_source")
FPAIRS = [
    ("pt_fixed", "rnd_fixed"),
    ("pt_source", "rnd_source"),
    ("pt_fixed", "pt_source"),
    ("rnd_fixed", "rnd_source"),
]
APAIRS = [("vit_" + i, "cnn_" + i) for i in "SBL"]
BANDS = "blue green red NIR SWIR1 SWIR2 NDVI NDWI NDBI BSI rainfall_total rainfall_p95 elevation slope aspect_sin aspect_cos".split()


def need(x, message):
    if not x:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def parse(b):
    return list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))


def write(out, name, rows):
    if not rows:
        return
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def prepare(data, arch, out):
    pairs = APAIRS if arch else FPAIRS
    models = sorted(set(m for pair in pairs for m in pair))
    idx = {}
    for r in parse(data):
        m = r["model"] if arch else r["cell"].rsplit("_", 1)[0]
        k = (m, r["lr"], r["source"], r["target"], int(r["seed"]))
        need(k not in idx, "Duplicate score " + str(k))
        idx[k] = tuple(float(r[n]) for n in ("source_val_auc", "auc", "hard2km"))
        need(all(0 <= v <= 1 for v in idx[k]), "Bad score " + str(k))
    need(set(idx) == set(product(models, LR, Z, Z, S)), "Score table incomplete or unexpected")
    picks = {}
    choices = []
    for m, s in product(models, Z):
        val = {}
        for lr in LR:
            for i in S:
                need(len({idx[m, lr, s, t, i][0] for t in Z}) == 1, "Inconsistent source validation")
            val[lr] = mean(idx[m, lr, s, s, i][0] for i in S)
        picks[m, s] = max(LR, key=val.get)
        choices.append(
            dict(
                model=m, source=s, chosen=picks[m, s], val_lr_1e_5=val[LR[0]], val_lr_1e_4=val[LR[1]]
            )
        )
    write(out, "choices", choices)
    rows = []
    summary = []
    failures = []
    for rule in ("selected",) + LR:
        for j, metric in [(1, "auc"), (2, "hard2km")]:
            vals = {}
            for m in models:
                for s, t in permutations(Z, 2):
                    lr = picks[m, s] if rule == "selected" else rule
                    x = [idx[m, lr, s, t, i][j] for i in S]
                    vals[m, s, t] = mean(x)
                    failures.append(
                        dict(
                            rule=rule,
                            metric=metric,
                            model=m,
                            source=s,
                            target=t,
                            rate=lr,
                            auc=mean(x),
                            seed_sd=stdev(x),
                            minimum=min(x),
                            maximum=max(x),
                            seeds_below_05=sum(v < 0.5 for v in x),
                        )
                    )
            for a, b in pairs:
                key = dict(rule=rule, metric=metric, first=a, second=b)
                g = {}
                for s, t in permutations(Z, 2):
                    x, y = vals[a, s, t], vals[b, s, t]
                    g[s, t] = x - y
                    rows.append(dict(**key, source=s, target=t, first_auc=x, second_auc=y, gap=x - y))
                scopes = {
                    "all": list(g),
                    "no_Kogi_Anambra_pair": [k for k in g if set(k) != set(Z[:2])],
                    "humid_to_dry": list(product(Z[:2], Z[2:])),
                    "dry_to_humid": list(product(Z[2:], Z[:2])),
                }
                for z in Z:
                    scopes["omit_target_" + z] = [k for k in g if k[1] != z]
                    scopes["omit_source_" + z] = [k for k in g if k[0] != z]
                    scopes["omit_zone_" + z] = [k for k in g if z not in k]
                for scope, ks in scopes.items():
                    dif = [g[k] for k in ks]
                    summary.append(
                        dict(
                            **key,
                            scope=scope,
                            directions=len(dif),
                            first_auc=mean(vals[a, s, t] for s, t in ks),
                            second_auc=mean(vals[b, s, t] for s, t in ks),
                            gap=mean(dif),
                            positive=sum(x > 0 for x in dif),
                            median_gap=np.median(dif),
                        )
                    )
    write(out, "direction_gaps", rows)
    write(out, "geography", summary)
    write(out, "failure_profiles", failures)
    for r in summary:
        if r["scope"] == "all" and r["rule"] == "selected":
            print(r["metric"], r["first"], "minus", r["second"], round(r["gap"], 6))
    return models, pairs, picks, idx


def paths(m, lr, s, t, i, old):
    if m == "vit_L":
        m = "rnd_fixed"
    if m in FAMILIES:
        cell = m + "_" + lr
        if (cell, s, i) in old:
            folder = old[cell, s, i]
        else:
            base = FAC / "full" / cell / s / str(i)
            folder = (base / load(base / "complete.json")["metric"]).parent
        return folder / f"pred_test_{s}_to_{t}_seed{i}.npz"
    base = ARCH / "fits" / m / lr / s / str(i)
    return base / load(base / "complete.json")["attempt"] / f"{t}_test.npz"


def cache(z, split, sig):
    base = CACHE / f"{z}_{split}.npy"
    y = CACHE / f"{z}_{split}_y.npy"
    d = CACHE / f"{z}_{split}_dist_km.npy"
    need(
        [base.stat().st_size, base.stat().st_mtime_ns, sha(y), sha(d)] == sig["inputs"][base.name],
        "Cache changed " + base.name,
    )
    x = np.load(base, mmap_mode="r")
    y = np.load(y)
    d = np.load(d)
    need(
        x.shape == (len(y), 25, 16, 32, 32)
        and y.shape == d.shape == (len(y),)
        and set(y) == {0, 1}
        and np.isfinite(d).all()
        and min(d) >= 0,
        "Invalid split " + base.name,
    )
    return x, y, d


def geometry(z, y, d):
    import rev_common as rc
    import rasterio
    from rasterio.windows import Window

    rows = list(rc.load_rows(z, "test"))
    need(np.array_equal([int(r["label"]) for r in rows], y), "Label order mismatch " + z)
    rcidx = np.array([(int(r["row"]), int(r["col"])) for r in rows])
    need(len(np.unique(rcidx, axis=0)) == len(y), "Duplicate centers " + z)
    with rasterio.open(Path(rc.LABELS) / f"{z}_GFD_flood_label.tif") as ds:
        tr = ds.transform
        need(
            ds.crs
            and ds.crs.is_projected
            and abs(ds.crs.linear_units_factor[1] - 1) < 1e-6
            and tr.a > 0
            and tr.e < 0
            and abs(tr.b) + abs(tr.d) < 1e-7
            and abs(tr.a + tr.e) < 1e-5,
            "Check raster projection " + z,
        )
        dims = np.array([ds.height, ds.width])
        need(np.all(rcidx >= 16) and np.all(rcidx <= dims - 16), "Center out of bounds " + z)
        b = (rcidx * 4) // dims
        blocks = 1 + 4 * b[:, 0] + b[:, 1]
        need(sorted(set(blocks)) == BLOCKS[z], "Check S1 block assignment " + z)
        need(
            np.min(np.minimum(rcidx - b * dims / 4, (b + 1) * dims / 4 - rcidx)) >= 14,
            "Check block boundary guard " + z,
        )
        if z == "Anambra":
            need(set(blocks[y == 1]) == {5}, "Unexpected Anambra split")
        # Extra order check on a bounded subset, including both classes and each block.
        rng = np.random.default_rng(1900 + Z.index(z))
        checked = 0
        for k, c in product(BLOCKS[z], [0, 1]):
            ix = np.flatnonzero((blocks == k) & (y == c))
            for h in rng.choice(ix, size=min(12, len(ix)), replace=False):
                r, col = rcidx[h]
                a = ds.read(1, window=Window(int(col) - 16, int(r) - 16, 32, 32))
                need(
                    (np.count_nonzero(a == 1) >= 6) == bool(y[h])
                    and (a[16, 16] == 1) == bool(d[h] == 0),
                    f"Raster spot check failed {z} index {h}",
                )
                checked += 1
        info = dict(
            zone=z,
            crs=str(ds.crs),
            pixel_m=tr.a,
            rows=len(y),
            positive=int(y.sum()),
            positive_blocks=len(set(blocks[y == 1])),
            spot_checked=checked,
            order_sha256=hashlib.sha256(rcidx.astype("<i8").tobytes()).hexdigest(),
        )
        return blocks, (rcidx + 0.5) * tr.a, info


def profile(x):
    # Equal year weights. No imputation. Five optical frames and all 25 auxiliary years.
    values = np.full((len(x), 16), np.nan)
    missing = np.zeros_like(values)
    for i in range(0, len(x), 12):
        for sl, years in ((slice(0, 6), [0, 6, 12, 18, 24]), (slice(6, None), slice(None))):
            v = np.asarray(x[i : i + 12, years, sl, :, :], dtype=np.float32)
            good = np.isfinite(v)
            n = good.sum(axis=(3, 4))
            annual = np.where(good, v, 0).sum(axis=(3, 4), dtype=np.float64) / np.maximum(n, 1)
            k = (n > 0).sum(axis=1)
            values[i : i + 12, sl] = np.where(k > 0, annual.sum(axis=1) / np.maximum(k, 1), np.nan)
            missing[i : i + 12, sl] = 1 - n.mean(axis=1) / 1024
    return values, missing


def environment(sig, out):
    stats = {}
    rows = []
    for z, split in product(Z, ("train", "test")):
        print("Environmental profiles", z, split, flush=True)
        x, y, d = cache(z, split, sig)
        a, miss = profile(x)
        for c, sub in [
            ("positive", y == 1),
            ("negative", y == 0),
            ("near_negative", (y == 0) & (d <= 2)),
        ]:
            for j, b in enumerate(BANDS):
                v = a[sub, j]
                v = v[np.isfinite(v)]
                r = dict(
                    zone=z,
                    split=split,
                    group=c,
                    band=b,
                    n=int(sub.sum()),
                    valid=len(v),
                    avg=float(v.mean()) if len(v) else None,
                    sd=float(v.std(ddof=1)) if len(v) > 1 else None,
                    missing_fraction=float(miss[sub, j].mean()) if sub.any() else None,
                )
                stats[z, split, c, b] = r
                rows.append(r)
    write(out, "environment", rows)
    changes = []
    for s, t in permutations(Z, 2):
        for c, b in product(("positive", "negative", "near_negative"), BANDS):
            a = stats[s, "train", c, b]
            r = stats[t, "test", c, b]
            gap = r["avg"] - a["avg"] if r["valid"] and a["valid"] else None
            scaled = gap / a["sd"] if gap is not None and a["sd"] and a["sd"] > 1.0e-8 else None
            changes.append(
                dict(
                    source=s,
                    target=t,
                    group=c,
                    band=b,
                    source_valid=a["valid"],
                    target_valid=r["valid"],
                    target_minus_source=gap,
                    source_sd_units=scaled,
                )
            )
    write(out, "shifts", changes)


def design(blocks, xy, y, km, n, seed):
    # Occupied grid cells nested within the original design blocks.
    keys = np.column_stack((blocks, (xy // (1000 * km)).astype(int))) if km else blocks[:, None]
    units, u = np.unique(keys, axis=0, return_inverse=True)
    u = u.reshape(-1)
    pos, ip, cp = np.unique(u[y == 1], return_inverse=True, return_counts=True)
    neg, ineg, cn = np.unique(u[y == 0], return_inverse=True, return_counts=True)
    pair = ip.reshape(-1, 1) * len(neg) + ineg.reshape(1, -1)
    if km:
        rng = np.random.default_rng(seed)
        w = np.zeros((n, len(units)), np.int16)
        for b in np.unique(blocks):
            cols = np.flatnonzero(units[:, 0] == b)
            w[:, cols] = rng.multinomial(len(cols), np.full(len(cols), 1 / len(cols)), size=n)
        labels = None
    else:
        labels = units[:, 0]
        w = 1 - np.eye(len(units))
    wp = np.ascontiguousarray(w[:, pos], dtype=float)
    wn = np.ascontiguousarray(w[:, neg], dtype=float)
    den = (wp @ cp) * (wn @ cn)

    def statistic(mat):
        wins = np.bincount(pair.ravel(), weights=mat.ravel(), minlength=len(pos) * len(neg)).reshape(
            len(pos), len(neg)
        )
        num = ((wp @ wins) * wn).sum(axis=1)
        return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)

    return statistic, labels, len(units), len(pos), len(neg)


def wins(y, p):
    # U statistic at each seed, then mean over seeds. Never rank seed-averaged probabilities.
    a = p[:, y == 1]
    b = p[:, y == 0]
    mat = np.zeros((a.shape[1], b.shape[1]))
    for x, z in zip(a, b):
        mat += (x[:, None] > z[None, :]) + 0.5 * (x[:, None] == z[None, :])
    return mat / len(p)


def diagnostics(sig, out, prepared, n, geo):
    from sklearn.metrics import roc_auc_score, average_precision_score

    models, pairs, picks, idx = prepared
    old = {
        (r["cell"], r["source"], int(r["seed"])): Path(r["path"]).parent
        for r in parse((FAC / "prior_audit.csv").read_bytes())
    }
    audit = []
    byblock = []
    drop = []
    bounds = []
    decomposition = []
    support = []
    for t in Z:
        print("Checking predictions into", t, flush=True)
        _, y, d = cache(t, "test", sig)
        blocks, xy = geo[t]
        scores = {}
        for s in Z:
            if s == t:
                continue
            for m in models:
                lr = picks[m, s]
                pred = []
                for i in S:
                    path = paths(m, lr, s, t, i, old)
                    with np.load(path, allow_pickle=False) as data:
                        p = data["p"]
                        need(
                            np.array_equal(y, data["y"])
                            and p.shape == y.shape
                            and np.isfinite(p).all()
                            and p.min() >= 0
                            and p.max() <= 1,
                            "Check " + str(path),
                        )
                    _, auc, hard = idx[m, lr, s, t, i]
                    sub = (y == 1) | (d <= 2)
                    err = max(
                        abs(roc_auc_score(y, p) - auc), abs(roc_auc_score(y[sub], p[sub]) - hard)
                    )
                    need(err < 1e-5, "AUC differs from score table at " + str(path))
                    audit.append(
                        dict(
                            model=m,
                            source=s,
                            target=t,
                            rate=lr,
                            seed=i,
                            n=len(p),
                            max_auc_error=err,
                            prediction_sha256=sha(path),
                        )
                    )
                    pred.append(p)
                p = np.asarray(pred)
                scores[m, s] = p
                for k in sorted(set(blocks)) + ["all"]:
                    mask = blocks == k if k != "all" else np.ones(len(y), bool)
                    a = y[mask]
                    v = p[:, mask]
                    ok = len(set(a)) == 2

                    def rate(sel, fn):
                        return float(fn(p[:, sel]).mean()) if sel.any() else None

                    byblock.append(
                        dict(
                            model=m,
                            source=s,
                            target=t,
                            rate=lr,
                            block=k,
                            n=len(a),
                            positives=int(a.sum()),
                            auc=float(wins(a, v).mean()) if ok else None,
                            ap=mean(average_precision_score(a, pi) for pi in v) if ok else None,
                            brier=float(np.mean((v.astype(float) - a) ** 2)),
                            false_negative_05=rate(mask & (y == 1), lambda u: u < 0.5),
                            false_positive_05=rate(mask & (y == 0), lambda u: u >= 0.5),
                            near_false_positive_05=rate(
                                mask & (y == 0) & (d <= 2), lambda u: u >= 0.5
                            ),
                            far_false_positive_05=rate(mask & (y == 0) & (d > 2), lambda u: u >= 0.5),
                        )
                    )
        for metric, keep in [("auc", np.ones(len(y), bool)), ("hard2km", (y == 1) | (d <= 2))]:
            a = y[keep]
            b = blocks[keep]
            for k in sorted(set(blocks)):
                support.append(
                    dict(
                        target=t,
                        metric=metric,
                        block=k,
                        n=int(sum(b == k)),
                        positive=int(sum((b == k) & (a == 1))),
                        negative=int(sum((b == k) & (a == 0))),
                    )
                )
            matrices = {(m, s): wins(a, p[:, keep]) for (m, s), p in scores.items()}
            if metric == "auc":
                near = d[y == 0] <= 2
                for first, second in pairs:
                    for s in Z:
                        if s == t:
                            continue
                        delta = matrices[first, s] - matrices[second, s]
                        ng = float(delta[:, near].mean())
                        fg = float(delta[:, ~near].mean()) if (~near).any() else None
                        nc = near.mean() * ng
                        fc = (~near).mean() * (fg or 0)
                        need(abs(nc + fc - delta.mean()) < 1.0e-10, "Decomposition failed")
                        decomposition.append(
                            dict(
                                first=first,
                                second=second,
                                source=s,
                                target=t,
                                near_n=int(near.sum()),
                                far_n=int((~near).sum()),
                                near_gap=ng,
                                far_gap=fg,
                                near_contribution=nc,
                                far_contribution=fc,
                                overall_gap=delta.mean(),
                            )
                        )
                del delta
            for km in (0, 5, 10, 20):
                f, labels, nt, np_, nn = design(
                    b, xy[keep], a, km, n, 20261215 + 100 * Z.index(t) + km
                )
                est = {k: f(mat) for k, mat in matrices.items()}
                for first, second in pairs:
                    for s in Z:
                        if s == t:
                            continue
                        key = dict(first=first, second=second, source=s, target=t, metric=metric)
                        point = float(matrices[first, s].mean() - matrices[second, s].mean())
                        diff = est[first, s] - est[second, s]
                        if not km:
                            for h, l in enumerate(labels):
                                ok = np.isfinite(diff[h])
                                drop.append(
                                    dict(
                                        **key,
                                        removed=int(l),
                                        all_gap=point,
                                        remaining_gap=diff[h] if ok else None,
                                        sign_reversal=int(point * diff[h] < 0) if ok else None,
                                        status="ok" if ok else "one class left",
                                    )
                                )
                        else:
                            valid = diff[np.isfinite(diff)]
                            enough = len(valid) >= 0.95 * n and min(np_, nn) >= 5
                            lo, hi = np.quantile(valid, [0.025, 0.975]) if enough else (None, None)
                            bounds.append(
                                dict(
                                    **key,
                                    tile_km=km,
                                    occupied=nt,
                                    positive_tiles=np_,
                                    negative_tiles=nn,
                                    positive_parent_blocks=len(set(b[a == 1])),
                                    requested=n,
                                    valid=len(valid),
                                    gap=point,
                                    p025=lo,
                                    p975=hi,
                                    status=(
                                        "conditional only"
                                        if enough
                                        else "insufficient spatial support"
                                    ),
                                )
                            )
        del matrices, scores
    for key, rows in [
        ("prediction_audit", audit),
        ("distance_decomposition", decomposition),
        ("block_support", support),
        ("block_errors", byblock),
        ("delete_block", drop),
        ("conditional_spatial", bounds),
    ]:
        write(out, key, rows)


NOTES = """Reading these diagnostics

All contrasts are first minus second in AUC units. Each direction gets equal weight after averaging the five seed-specific AUCs. A selected learning rate maximizes mean source validation AUC for one source and model across the five seeds. Ties favor 1e-5. Consult the two common-rate comparisons to assess tuning sensitivity. No target observations enter selection. Results are exploratory and conditional on these four study zones. The directions share sources and targets. The two Kogi and Anambra directions may include geographic overlap. Removing both directions is a sensitivity check. The run records do not verify all historical optimizer settings.

The 2 km subset retains every positive plus negatives centered within 2 km of a mapped GFD flood pixel. It overlaps the full sample. AUC below 0.5 flags a ranking failure. Counts below 0.5 describe seeds. They do not measure statistical significance.

Additional tables produced only in server modes

The server analysis checks selected cross-zone predictions against cached labels and both AUCs. Patch identity follows the project cache builder's row-order convention. The audit checks the script hashes, cache file metadata and label and distance hashes, the entire label vector, the 4 by 4 layout in Table S1 and a sample of local raster labels. Prediction archives lack per-patch IDs. These checks cannot exclude every permutation within a class. The coordinate hash is for later replication.

The distance decomposition keeps all positives fixed. The full AUC difference equals the near-negative gap times the fraction of negatives within 2 km, plus the far-negative gap times the remaining fraction. Both contributions are signed. Average contributions across directions with equal weights. This identity describes the sampled negatives. It does not identify a mechanism or population risk.

Block errors are means over five fits, using a fixed threshold of 0.5 for error rates. AP and AUC are blank for one-class blocks. Brier scores and AP depend on engineered prevalence. Scores are not calibrated population probabilities. Delete-block results recompute each paired AUC gap after excluding one original test block. A missing class makes the gap undefined. Losing Anambra block 5 removes all positives.

The conditional spatial table reports paired, within-target percentile ranges. Square cells of 5, 10 and 20 km are anchored at the upper left raster corner, split at parent block borders and assigned by patch center. Resample occupied cells with replacement separately inside each original test block, retaining every patch of a sampled cell with its multiplicity. The same draws apply to all models, sources and seeds within one target, scale and metric. Compute the weighted positive-negative pair fraction for each model and seed, with half credit for ties, then average over seeds and difference the models. For each subset, sampling uses its occupied cells only. Invalid single-class draws are omitted. The reporting guard suppresses endpoints with fewer than five occupied cells of either class or below 95% usable draws. This is a heuristic. Cell sizes are sensitivity settings, not estimates of the correlation range. Adjacent cells may remain dependent.

These are conditional resampling diagnostics, not confidence intervals for new regions. Three original test blocks per zone cannot support precise geographic inference. Anambra has one positive parent block. The ranges exclude uncertainty in training, tuning, event labels and choice of zones. Do not combine the endpoints across directions or choose a cell size according to which range excludes zero.

Environmental summaries are descriptive. Compute the valid pixel mean per patch and year, then average available annual means using the five optical frames and all 25 years of auxiliary bands. Names follow manuscript Table 2 and values retain cache units. Missing fractions count nonfinite input pixels. Compare target test to source training within positives, all negatives and near negatives separately. Standardized shifts divide by the corresponding source group sample SD. Very small SDs can produce extreme values. Differences can reflect sampling, sensor availability, label quality and terrain. They cannot establish causal mechanisms. Neither raw coordinates nor individual predictions enter the export.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "arch", "scores"))
    parser.add_argument("archive", nargs="?", default="RSE_Factorial_Results.zip")
    parser.add_argument("--draws", default=2000, type=int)
    args = parser.parse_args()
    need(1000 <= args.draws <= 10000, "Use 1000 to 10000 draws")
    arch = args.mode == "arch"
    if args.mode == "scores":
        with zipfile.ZipFile(args.archive) as f:
            data = f.read("all_scores.csv")
    else:
        data = ((ARCH if arch else FAC) / "all_scores.csv").read_bytes()
    tag = args.mode + "_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = ROOT / "results_rse_cpu_v1" / tag
    out.mkdir(parents=True)
    print("Writing", out, flush=True)
    prep = prepare(data, arch, out)
    meta = dict(
        mode=args.mode,
        score_sha256=hashlib.sha256(data).hexdigest(),
        script_sha256=sha(Path(__file__)),
        numpy=np.__version__,
        python=sys.version,
        draws=args.draws if args.mode != "scores" else 0,
    )
    if args.mode != "scores":
        sig = load(FAC / "input_signature.json")
        for name in ("rev_common.py", "bench_common.py", "train_static_transfer_v4.py"):
            need(sha(ROOT / name) == sig["scripts"][name], "Changed project script " + name)
        geo = {}
        audit = []
        for z in Z:
            _, y, d = cache(z, "test", sig)
            b, xy, info = geometry(z, y, d)
            geo[z] = b, xy
            audit.append(info)
            print(info, flush=True)
        write(out, "spatial_audit", audit)
        diagnostics(sig, out, prep, args.draws, geo)
        if not arch:
            environment(sig, out)
    (out / "README.txt").write_text(NOTES, encoding="utf-8")
    (out / "protocol.json").write_text(json.dumps(meta, indent=2))
    final = out.parent / ("RSE_CPU_" + tag + ".zip")
    with zipfile.ZipFile(final.with_suffix(".tmp"), "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            z.write(f, f.name)
        z.write(Path(__file__), "rse_cpu.py")
    final.with_suffix(".tmp").replace(final)
    print("Export", final, flush=True)


if __name__ == "__main__":
    main()
