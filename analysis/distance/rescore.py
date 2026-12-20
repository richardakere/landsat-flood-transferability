#!/usr/bin/env python3
"""ISPRS: rescore existing predictions only. Run from Project with python rescore.py run.
No training, no torch, no network. Only the fresh results folder and its ZIP are written.
"""

from pathlib import Path
import argparse, hashlib, json, csv, zipfile, datetime as dt, sys, os
from itertools import product, permutations
from collections import defaultdict
from statistics import mean, stdev

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np

Z = ("Anambra", "Kogi", "Sokoto", "Borno")
SEEDS = (42, 123, 456, 789, 2024)
DIRECTIONS = list(permutations(Z, 2))
BASE = {
    "Prithvi FT + aux.": "prithvi_finetune_aux",
    "Frozen + aux.": "prithvi_probe_aux",
    "Frozen optical": "prithvi_probe",
    "CNN-LSTM": "cnnlstm",
    "Random forest": "rf",
    "CNN-TAE": "cnntae",
    "XGBoost": "xgb",
    "Static ResNet": "resnet",
}
EXTRA = {"ViT-S": "vit_S", "CNN-S": "cnn_S", "ViT-L random": "vit_L"}
BINS = ("0-1", "1-2", "2-5", "5-10", ">10")
GROUPS = ("full", "<=2", ">2") + BINS
PAIRS = [("CNN-LSTM", "Random forest"), ("Prithvi FT + aux.", "ViT-L random"), ("ViT-S", "CNN-S")]


# Fixed before seeing five-bin results. Contains summary checks and file digests only.
REF = json.loads(Path(__file__).with_name('reference.json').read_text())


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def masks(d):
    # searchsorted(side='left') puts an observation exactly on an edge in the lower bin.
    i = np.searchsorted([1.0, 2.0, 5.0, 10.0], d, side="left")
    return {
        "full": np.ones(len(d), bool),
        "<=2": d <= 2,
        ">2": d > 2,
        **{k: i == j for j, k in enumerate(BINS)},
    }


def auc_per_negative(y, p):
    a = np.sort(p[y == 1])
    x = p[y == 0]
    lo = np.searchsorted(a, x, side="left")
    hi = np.searchsorted(a, x, side="right")
    return 1 - (lo + hi) / (2.0 * len(a))


def check_arrays(y, d, t):
    check(
        y.ndim == 1 and d.shape == y.shape and np.isin(y, [0, 1]).all(),
        t + " label or distance shape",
    )
    check(np.isfinite(d).all() and (d >= 0).all(), t + " invalid distances")
    check(
        [int(y.sum()), int((y == 0).sum()), int(((y == 0) & (d <= 2)).sum())] == REF["counts"][t],
        t + " wrong split counts",
    )


def inputs(root):
    result = {}
    for t in Z:
        base = root / "bench_cache"
        paths = [base / (t + "_test_" + k + ".npy") for k in ["y", "dist_km"]]
        check(
            [sha(p) for p in paths] == REF["hash"][t],
            t + " cache hash changed since original factorial export",
        )
        y, d = [np.load(p, allow_pickle=False) for p in paths]
        check_arrays(y, d, t)
        result[t] = (y, d, masks(d[y == 0]))
    return result


def score(y, p, m):
    check(
        p.shape == y.shape and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1,
        "invalid scores",
    )
    v = auc_per_negative(y, p)
    a = {g: float(v[q].mean()) if q.any() else None for g, q in m.items()}
    for key, parts in [("full", BINS), ("<=2", BINS[:2]), (">2", BINS[2:])]:
        if a[key] is None:
            continue
        q = sum(a[b] * m[b].sum() for b in parts if a[b] is not None) / m[key].sum()
        check(abs(q - a[key]) < 1e-12, "AUC reconstruction failed for " + key)
    return a, v


def elev(root, t, y, d):
    compact = root / "elevations" / (t + ".npy")
    if compact.exists():
        h = np.load(compact,allow_pickle=False)
        check(h.shape==y.shape, "elevation lengths differ")
    else:
        x = np.load(root / "bench_cache" / (t + "_test.npy"), allow_pickle=False, mmap_mode="r")
        check(x.shape == (len(y), 25, 16, 32, 32), "unexpected terrain cache for " + t)
        h = np.empty(len(y))
        for i in range(0, len(y), 32):
            g = np.asarray(x[i : i + 32, :, 12, :, :], dtype=np.float32)
            valid = np.isfinite(g)
            n = valid.sum((2, 3))
            a = np.where(valid, g, 0).sum((2, 3), dtype=np.float64) / np.maximum(n, 1)
            k = (n > 0).sum(axis=1)
            h[i : i + len(g)] = np.where(k > 0, a.sum(axis=1) / np.maximum(k, 1), np.nan)
    chk = [np.nanmean(h[q]) for q in (y == 1, y == 0, (y == 0) & (d <= 2))]
    check(np.allclose(chk, REF["elev"][t], atol=1e-5, rtol=0), t + " elevation check failed")
    return h


def overlap(h, m, width):
    # Standardize both negative populations to the shared histogram of elevation.
    valid = np.isfinite(h)
    strata = np.floor(np.where(valid, h, 0) / width)
    a = m["<=2"] & valid
    b = m[">2"] & valid
    w = np.zeros((2, len(h)))
    for j in np.intersect1d(strata[a], strata[b]):
        x = a & (strata == j)
        z = b & (strata == j)
        n = min(x.sum(), z.sum())
        w[0, x] = n / x.sum()
        w[1, z] = n / z.sum()
    if w[0].sum() == 0:
        return None, None
    support = int(round(w[0].sum()))
    w = w / w.sum(axis=1, keepdims=True)
    check(np.allclose(w.sum(axis=1), 1), "invalid weights")
    for j in np.unique(strata[valid]):
        u = w[:, strata == j].sum(axis=1)
        check(abs(u[0] - u[1]) < 1e-10, "unbalanced elevation strata")
    summary = {"overlap_mass_per_group": support}
    for k, label in enumerate(("near", "far")):
        summary[label + "_retained"] = int((w[k] > 0).sum())
        summary[label + "_effective_n"] = float(1 / np.sum(w[k] ** 2))
        summary[label + "_weighted_elevation_m"] = float(np.dot(w[k], np.where(valid, h, 0)))
    return w, summary


def locate(root, name, s, t, i):
    tgt = f"pred_test_{s}_to_{t}_seed{i}.npz"
    if name in BASE:
        return root / "results_bench" / BASE[name] / s / tgt
    code = EXTRA[name]
    rate = REF["extra"][code][f"{s}_{t}_{i}"][0]
    if code == "vit_L":
        folder = "scratch" if rate == "1e-4" else "scratch_lr1e-5"
        return root / "results_bench_variants" / folder / "prithvi_finetune_aux" / s / tgt
    home = root / "results_rse_arch_v1" / "fits" / code / rate / s / str(i)
    run = (home / json.loads((home / "complete.json").read_text())["attempt"]).resolve()
    check(home.resolve() in run.parents, "attempt path outside fit")
    return run / (t + "_test.npz")


def model(root, name, data, weights, verify=True):
    lines = []
    audit = []
    terrain = []
    for s, t in DIRECTIONS:
        y, d, m = data[t]
        for i in SEEDS:
            path = locate(root, name, s, t, i)
            digest = sha(path)
            with np.load(path, allow_pickle=False) as p:
                check(np.array_equal(y, p["y"]), f"label order mismatch: {path.name}")
                a, q = score(y, p["p"], m)
            key = dict(model=name, source=s, target=t, seed=i)
            c = "pt_fixed" if name == "Prithvi FT + aux." else EXTRA.get(name)
            if verify and c:
                rate, sha0, f, n = REF["extra"][c][f"{s}_{t}_{i}"]
                check(
                    digest == sha0 and max(abs(a["full"] - f), abs(a["<=2"] - n)) < 1e-5,
                    "prior audit mismatch " + str(key),
                )
            lines.append(dict(**key, **a))
            audit.append(
                dict(**key, file_sha256=digest, labels_ok=True, bin_reconstruction_ok=True)
            )
            for width, w in weights.get(t, {}).items():
                near, far = w @ q
                terrain.append(
                    dict(**key, width_m=width, near=near, far=far, far_minus_near=far - near)
                )
    if verify and name in BASE:
        for s, t in DIRECTIONS:
            score0 = mean(r["full"] for r in lines if r["source"] == s and r["target"] == t)
            check(
                abs(score0 - REF["checks"][name][s + "_" + t]) <= 0.00051,
                f"Table S6 mismatch {s} to {t}: {score0:.7f}",
            )
        for g, expected in zip(["full", "<=2"], REF["means"][name]):
            v = mean(r[g] for r in lines)
            check(abs(v - expected) <= 0.00051, f"Table 6 mismatch {name} {g}: {v:.7f}")
    return lines, audit, terrain


def avg(rows, key):
    v = [r[key] for r in rows]
    return mean(v) if v and None not in v else None


def aggregate(rows, cols, keys):
    by = defaultdict(list)
    for r in rows:
        by[tuple(r[c] for c in keys)].append(r)
    return [dict(zip(keys, k), **{c: avg(sub, c) for c in cols}) for k, sub in by.items()]


def figure(dst, overall, targets, names, counts):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update(
        {"pdf.fonttype": 42, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    colors = [
        "#006d9c",
        "#6598bd",
        "#83628c",
        "#c05222",
        "#007965",
        "#b8890c",
        "#754530",
        "#465568",
    ]
    f, ax = plt.subplots(2, 2, figsize=(11.8, 8), sharey=True)
    series = {(r["model"], r["target"]): r for r in targets}
    v = [series[n, t][k] for t in Z for n in names for k in BINS if series[n, t][k] is not None]
    for t, a in zip(Z, ax.flat):
        a.set_title(t, loc="left", fontweight="bold")
        a.grid(axis="y", alpha=0.24)
        for i, n in enumerate(names):
            a.plot(
                range(5),
                [series[n, t][k] for k in BINS],
                "-",
                color=colors[i],
                marker="os^Dvx+P"[i],
                ms=4.6,
                lw=1.2,
                label=n,
            )
        a.set_xticks(range(5))
        a.set_xticklabels([b + "\n" + str(counts[t, b]) for b in BINS])
        a.set_ylim(max(0, min(0.48, min(v) - 0.05)), 1.02)
        a.set_xlim(-0.2, 4.2)
    for a in ax[:, 0]:
        a.set_ylabel("Mean transfer AUC")
    f.legend(*ax[0, 0].get_legend_handles_labels(), ncol=4, loc="upper center", frameon=False)
    f.text(
        0.5, 0.036, "Negative patch distance (km) and unique negative count per target", ha="center"
    )
    f.text(
        0.5,
        0.011,
        "First bin includes 0. Upper edges included. Empty bins have no estimate. Lines connect category means.",
        ha="center",
        size=9,
    )
    f.subplots_adjust(left=0.073, right=0.985, top=0.875, bottom=0.143, wspace=0.105, hspace=0.33)
    f.savefig(dst / "distance_by_target.pdf")
    f.savefig(dst / "distance_by_target.png", dpi=250)
    plt.close(f)


def analyse(root, dst, optional=True, terrain=True):
    data = inputs(root)
    print("Input hashes and all four test splits verified.", flush=True)
    support = []
    counts = {}
    weights = {}
    match = []
    warnings = []
    for t, (y, d, m) in data.items():
        h = None
        if terrain and ((root / "bench_cache" / (t + "_test.npy")).exists() or (root / "elevations" / (t + ".npy")).exists()):
            try:
                h = elev(root, t, y, d)
            except Exception as e:
                warnings.append(t + " elevation check failed: " + str(e))
        if h is not None:
            weights[t] = {}
            for width in (5, 10, 20):
                w, stats = overlap(h[y == 0], m, width)
                if w is None:
                    warnings.append(f"{t} no elevation overlap at width {width} m")
                    continue
                weights[t][width] = w
                match.append(dict(target=t, width_m=width, **stats))
        for k in GROUPS:
            b = m[k]
            count = int(b.sum())
            counts[t, k] = count
            row = dict(
                target=t,
                group=k,
                positive=int(y.sum()),
                negative=count,
                below_30=int(count < 30),
                zero_km=int(((d[y == 0] == 0) & b).sum()),
            )
            if h is not None and count:
                v = h[y == 0][b]
                row.update(
                    valid_elevation=int(np.isfinite(v).sum()),
                    elevation_gap_m=(
                        float(np.nanmean(v) - np.nanmean(h[y == 1]))
                        if np.isfinite(v).any()
                        else None
                    ),
                )
            support.append(row)
        print(
            t,
            "positive",
            int(y.sum()),
            "negatives by bin",
            [counts[t, b] for b in BINS],
            flush=True,
        )
    for r in support:
        r.setdefault("valid_elevation", None)
        r.setdefault("elevation_gap_m", None)
    save(dst / "sample_support.csv", support)
    save(dst / "elevation_support.csv", match)
    results = []
    checks = []
    adjusted = []
    names = []
    failed = []
    for name in list(BASE) + (list(EXTRA) if optional else []):
        try:
            lines, audit, extras = model(root, name, data, weights)
            print(
                "Verified",
                name,
                "full %.6f near %.6f far %.6f" % tuple(avg(lines, k) for k in GROUPS[:3]),
                flush=True,
            )
            results.extend(lines)
            checks.extend(audit)
            adjusted.extend(extras)
            names.append(name)
        except Exception as e:
            if name in BASE:
                failed.append(name)
            msg = name + " omitted: " + str(e).replace(str(root) + "/", "")
            print(msg, flush=True)
            warnings.append(msg)
    if not weights:
        warnings.append(
            "No elevation results. Raw cached test images were absent or terrain checks were disabled."
        )
    if failed:
        warnings.append("Incomplete benchmark. Do not claim all eight models passed.")
    dirs = aggregate(results, GROUPS, ["model", "source", "target"])
    targ = aggregate(dirs, GROUPS, ["model", "target"])
    full = aggregate(dirs, GROUPS, ["model"])
    for r in full:
        chosen = [x for x in dirs if x["model"] == r["model"]]
        check(len(chosen) == 12, "missing directions")
        r["far_higher_directions"] = sum(x[">2"] > x["<=2"] for x in chosen)
        valid = [x for x in chosen if all(x[b] is not None for b in BINS)]
        r["directions_all_five"] = len(valid)
        r["nondecreasing_directions"] = sum(
            all(x[j] >= x[i] for i, j in zip(BINS, BINS[1:])) for x in valid
        )
        for b in BINS:
            r["n_dirs_" + b] = sum(x[b] is not None for x in chosen)
        print(
            r["model"], " ".join("NA" if r[b] is None else f"{r[b]:.4f}" for b in BINS), flush=True
        )
    # Every cell is an equal-seed then equal-direction estimate. A missing target suppresses its full macro mean.
    sensitivity = []
    for name in names:
        data0 = [r for r in dirs if r["model"] == name]
        for t in list(Z) + ["Kogi-Anambra pair"]:
            sub = [
                r
                for r in data0
                if (
                    r["target"] != t
                    if t in Z
                    else {r["source"], r["target"]} != {"Kogi", "Anambra"}
                )
            ]
            sensitivity.append(
                dict(model=name, omit=t, directions=len(sub), **{b: avg(sub, b) for b in GROUPS})
            )
    contrasts = []
    index = {(r["model"], r["source"], r["target"]): r for r in dirs}
    for left, right in PAIRS:
        if left not in names or right not in names:
            continue
        for k in GROUPS:
            diffs = [
                index[left, s, t][k] - index[right, s, t][k]
                for s, t in DIRECTIONS
                if index[left, s, t][k] is not None and index[right, s, t][k] is not None
            ]
            contrasts.append(
                dict(
                    left=left,
                    right=right,
                    group=k,
                    directions=len(diffs),
                    left_higher=sum(x > 0 for x in diffs),
                    mean_gap=mean(diffs) if len(diffs) == 12 else None,
                )
            )
    save(dst / "by_seed.csv", results)
    save(dst / "by_direction.csv", dirs)
    save(dst / "by_target.csv", targ)
    save(dst / "means.csv", full)
    save(dst / "contrasts.csv", contrasts)
    save(dst / "sensitivity.csv", sensitivity)
    save(dst / "file_checks.csv", checks)
    if adjusted:
        cols = ["near", "far", "far_minus_near"]
        ac = aggregate(adjusted, cols, ["model", "width_m", "source", "target"])
        save(dst / "elevation_by_direction.csv", ac)
        save(dst / "elevation_by_target.csv", aggregate(ac, cols, ["model", "width_m", "target"]))
        save(
            dst / "elevation_means.csv",
            [
                r
                for r in aggregate(ac, cols, ["model", "width_m"])
                if sum(a["width_m"] == r["width_m"] and a["model"] == r["model"] for a in ac) == 12
            ],
        )
    if not failed:
        try:
            figure(dst, full, targ, list(BASE), counts)
        except Exception as e:
            warnings.append("Chart unavailable: " + str(e))
    report = dict(
        benchmark_complete=not failed,
        verified=names,
        required_omissions=failed,
        notes=warnings,
        numpy=np.__version__,
        python=sys.version.split()[0],
    )
    (dst / "status.json").write_text(json.dumps(report, indent=2))
    (dst / "README.txt").write_text(NOTES, encoding="utf-8")
    return not failed


NOTES = """The five groups are [0,1], (1,2], (2,5], (5,10], (10,infinity) km.
Use the original projected-grid distance from a patch center to the nearest mapped flood pixel. A patch with fewer than six flooded pixels may have center distance zero.
All target positives are kept in every bin. The original full and <=2 tests remain as references. >2 is the disjoint complement, not the full set.
AUC is the mean fraction of positive scores above each negative score with half credit for ties. Reconstruct the full and near AUC by weighting bins by their negative counts WITHIN each run.
Average five seeds per direction, then give equal weight to directions. Target summaries average three incoming directions. No pooling of scores, no imputation. Empty bins have blank AUC. A missing direction suppresses the corresponding 12-direction mean. The below-30 flag is descriptive only. Report counts, target dependence and possible nonmonotonicity. Do not treat shared targets or seeds as independent geographic replicates.
The first eight rows are the original benchmark when status.json confirms completion. The last three, if available, are exploratory source-selected models. Verify against rounded Tables 6 and S6, cache digests, prediction order by label vector and archived run digests where available. No patch IDs exist in the prediction archives, so label checks cannot exclude every within-class permutation.
Optional elevation analysis compares <=2 with >2 km. Use held-out patch mean elevation across available annual means (channel 12, zero based). Within each target, use 10 m strata anchored at 0 m, with 5 m and 20 m sensitivity checks. Reweight both negative groups to the same stratum mass proportional to the smaller count in each stratum. Keep all positives. Report common support, effective sample sizes and residual elevation imbalance. Does not match on HAND or remove unmeasured confounding. Treat estimates as descriptive.
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", nargs="?", choices=["run", "plan"], default="run")
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--benchmark-only", action="store_true")
    p.add_argument("--no-elevation", action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    if args.command == "plan":
        data = inputs(root)
        for t, (_, _, m) in data.items():
            print(t, [int(m[b].sum()) for b in BINS])
        for n in BASE:
            print(
                n,
                sum(locate(root, n, s, t, i).is_file() for s, t in DIRECTIONS for i in SEEDS),
                "/60",
            )
        return
    dst = root / "results_isprs_bins" / dt.datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    dst.mkdir(parents=True, exist_ok=False)
    print("Writing", dst, flush=True)
    ok = analyse(root, dst, not args.benchmark_only, not args.no_elevation)
    out = dst.parent / ("ISPRS_Bins_" + dst.name + ".zip")
    with zipfile.ZipFile(out, "x", zipfile.ZIP_DEFLATED) as z:
        for a in sorted(dst.iterdir()):
            z.write(a, a.name)
        z.write(__file__, "rescore.py")
        z.write(Path(__file__).with_name("reference.json"),"reference.json")
    with zipfile.ZipFile(out) as z:
        check(z.testzip() is None, "ZIP integrity error")
    print("Complete benchmark" if ok else "INCOMPLETE - check status.json")
    print("Export", out)
    if not ok:
        sys.exit(2)


if __name__ == "__main__":
    main()
