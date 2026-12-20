"""Recalculate the spatial diagnostics from archived aggregates."""
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
base = root / 'data'
OUT_DIR = root / 'outputs' / 'spatial'
OUT_DIR.mkdir(exist_ok=True, parents=True)
meta = json.loads((base/'spatial/protocol.json').read_text())
assert meta["score_sha256"] == hashlib.sha256((base/'factorial.csv').read_bytes()).hexdigest()
assert meta["script_sha256"] == hashlib.sha256((root/'experiments/rse_cpu.py').read_bytes()).hexdigest()


def read(file):
    return pd.read_csv(base / 'spatial' / (file+'.csv'))


def check(a, b):
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)


def focus(d):
    return d[(d["first"] == "pt_fixed") & (d.second == "rnd_fixed")].copy()


def save(d, name):
    d.to_csv(OUT_DIR / (name + ".csv"), index=False, float_format="%.10f")


s = pd.read_csv(base/"factorial.csv")
assert len(s) == 640 and not s.duplicated(["cell", "source", "target", "seed"]).any()
s["model"] = s.cell.str.rsplit("_", n=1).str[0]
val = (
    s[s.source == s.target]
    .groupby(["model", "source", "lr"])
    .source_val_auc.mean()
    .reset_index()
)
choices = val.sort_values(
    ["source_val_auc", "lr"], ascending=[False, True]
).drop_duplicates(["model", "source"])
merged = choices.merge(read("choices"), on=["model", "source"], validate="1:1")
assert len(merged) == 16
check(merged.chosen, merged.lr)
s = s[s.source != s.target]
sel = s.merge(
    choices[["model", "source", "lr"]], on=["model", "source", "lr"], validate="m:1"
)
keys = ["model", "source", "target", "seed"]
pr = read("prediction_audit")
assert len(pr) == len(sel) == 240 and pr.prediction_sha256.nunique() == 240
assert (
    len(pr.merge(sel, on=keys, validate="1:1")) == 240 and pr.max_auc_error.max() == 0
)
blocks = read("block_support")
tot = blocks.groupby(["target", "metric"])[["positive", "negative"]].sum()
near = tot.xs("hard2km", level="metric")
full = tot.xs("auc", level="metric")
check(near.positive, full.positive)
assert (
    full.positive.sum() == 861
    and full.negative.sum() == 9450
    and near.negative.sum() == 840
)
assert full.sum().sum() == read("spatial_audit").rows.sum()
x = read("direction_gaps")
for rule, part in [
    ("selected", sel),
    ("1e-5", s[s.lr == 1e-5]),
    ("1e-4", s[s.lr == 1e-4]),
]:
    u = part.groupby(keys[:-1])[["auc", "hard2km"]].mean()
    for r in x[x.rule == rule].itertuples():
        av = u.loc[(r.first, r.source, r.target), r.metric]
        bv = u.loc[(r.second, r.source, r.target), r.metric]
        check([av, bv, av - bv], [r.first_auc, r.second_auc, r.gap])
dec = read("distance_decomposition")
for r in dec.itertuples():
    assert (
        r.near_n == near.loc[r.target, "negative"]
        and r.far_n + r.near_n == full.loc[r.target, "negative"]
    )
    frac = r.near_n / (r.far_n + r.near_n)
    m = x[
        (x.rule == "selected")
        & (x["first"] == r.first)
        & (x.second == r.second)
        & (x.source == r.source)
        & (x.target == r.target)
    ].set_index("metric")
    check(
        [
            r.overall_gap,
            r.near_gap,
            r.near_contribution,
            r.far_contribution,
            r.near_contribution + r.far_contribution,
        ],
        [
            m.loc["auc", "gap"],
            m.loc["hard2km", "gap"],
            r.near_gap * frac,
            r.far_gap * (1 - frac),
            r.overall_gap,
        ],
    )
d = focus(dec)
d["near_share"] = d.near_n / (d.near_n + d.far_n)
save(d, "direction_distance")
r = focus(x[x.rule == "selected"])
ab = focus(read("delete_block"))
ci = focus(read("conditional_spatial"))
assert len(ci) == 72 and (ci.requested == 2000).all() and ci.valid.min() >= 1900
group = ["metric", "source", "target"]
for q, field in [(ci, "gap"), (ab, "all_gap")]:
    comp = q.merge(
        r[group + ["gap"]].rename(columns={"gap": "ref"}), on=group, validate="m:1"
    )
    check(comp[field], comp.ref)
w = (
    ci.groupby(group)
    .agg(
        min_lower=("p025", "min"),
        max_upper=("p975", "max"),
        valid_min=("valid", "min"),
        scales=("tile_km", "nunique"),
    )
    .reset_index()
)
assert (w.scales == 3).all()
w["sign_at_all_scales"] = np.select(
    [w.min_lower > 0, w.max_upper < 0], ["positive", "negative"], default="inconclusive"
)
save(
    w.merge(
        ab.groupby(group)
        .agg(
            deletions_defined=("remaining_gap", "count"),
            min_post_deletion=("remaining_gap", "min"),
            max_post_deletion=("remaining_gap", "max"),
        )
        .reset_index(),
        on=group,
    ),
    "stability",
)
out = []
for (metric, t, k), u in ab.groupby(["metric", "target", "removed"]):
    raw = r[r.metric == metric].set_index(["source", "target"]).gap.copy()
    assert len(u) == 3 and len(raw) == 12
    before = raw.mean()
    before_in = u.all_gap.mean()
    for row in u.itertuples():
        raw.loc[(row.source, t)] = row.remaining_gap
    after = raw.mean(skipna=False)
    after_in = u.remaining_gap.mean(skipna=False)
    if pd.notna(after):
        check(after, before + (after_in - before_in) / 4)
    b = blocks[
        (blocks.metric == metric) & (blocks.target == t) & (blocks.block == k)
    ].iloc[0]
    out.append(
        dict(
            metric=metric,
            target=t,
            block=k,
            removed_positive=b.positive,
            removed_negative=b.negative,
            incoming_before=before_in,
            incoming_after=after_in,
            macro_before=before,
            macro_after=after,
            change=after - before,
        )
    )
a = pd.DataFrame(out)
save(a, "joint_deletion")
env = read("environment")
summary = []
for t, g in env[env.split == "test"].groupby("zone"):
    row = {
        "zone": t,
        "n_positive": full.loc[t, "positive"],
        "n_negative": full.loc[t, "negative"],
        "n_near": near.loc[t, "negative"],
    }
    for b in ["elevation", "slope", "rainfall_total", "NDVI", "SWIR1"]:
        v = g[g.band == b].set_index("group").avg
        for name in v.index:
            row[b + "_" + name] = v[name]
        row[b + "_all_gap"] = v.negative - v.positive
        row[b + "_near_gap"] = v.near_negative - v.positive
    summary.append(row)
save(pd.DataFrame(summary), "environmental_contrasts")
print(a.to_string(index=False))
print("All checks passed")
