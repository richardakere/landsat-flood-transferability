#!/usr/bin/env python3
from pathlib import Path
import csv, json, math
import numpy as np
import rasterio

BASE = Path("/data/workzone/akere/Project")
OUT = BASE / "patch_index_v4"
OUT.mkdir(parents=True, exist_ok=True)

STATIC_LABEL_DIR = BASE / "labels_v4"
TEMP_LABEL_DIR = BASE / "labels_temporal_v4" / "GFD_labels"
TERRAIN_DIR = BASE / "terrain_v4"
PRED_DIR = BASE / "data_v4_clean"

ZONES = ["Kogi", "Anambra", "Sokoto", "Borno"]
MAIN_YEARS = list(range(2000, 2025))
TEMP_YEARS = list(range(2000, 2012))

PATCH = 32
HALF = PATCH // 2
STRIDE = 32
DENSE_STRIDE = 16
FLOOD_THRESH = 0.005
MIN_FLOOD_PIXELS = math.ceil(PATCH * PATCH * FLOOD_THRESH)

BR = BC = 4
SEED = 42
LABEL_NODATA = 255

TARGETS_STATIC = {
    "train": {1: 900, 0: 900},
    "val":   {1: 300, 0: 300},
    "test":  {1: 300, 0: 2700},
}
ZONE_SCALE = {"Kogi": 1.0, "Anambra": 1.0, "Borno": 1.0, "Sokoto": 0.5}

TARGETS_TEMP = {
    "train": {1: 900, 0: 900},
    "val":   {1: 200, 0: 200},
    "test_recurrent": 300,
    "test_novel": 300,
    "test_negative": 2700,
}

def make_integral(a):
    t = np.cumsum(a.astype(np.int32), axis=0, dtype=np.int32)
    np.cumsum(t, axis=1, dtype=np.int32, out=t)
    ii = np.zeros((a.shape[0] + 1, a.shape[1] + 1), dtype=np.int32)
    ii[1:, 1:] = t
    return ii

def rect_sum(ii, r, c):
    r0, r1 = r - HALF, r + HALF
    c0, c1 = c - HALF, c + HALF
    return int(ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0])

def make_blocks(H, W):
    redges = np.linspace(0, H, BR + 1, dtype=int)
    cedges = np.linspace(0, W, BC + 1, dtype=int)
    return {
        br * BC + bc: {
            "r0": int(redges[br]), "r1": int(redges[br + 1]),
            "c0": int(cedges[bc]), "c1": int(cedges[bc + 1]),
        }
        for br in range(BR) for bc in range(BC)
    }

def centres_for_block(block, stride):
    r0 = block["r0"] + HALF
    r1 = block["r1"] - HALF
    c0 = block["c0"] + HALF
    c1 = block["c1"] - HALF
    if r1 <= r0 or c1 <= c0:
        return []
    return [(int(r), int(c))
            for r in np.arange(r0, r1, stride)
            for c in np.arange(c0, c1, stride)]

def split_blocks_from_ranked(ranked):
    test = {ranked[1], ranked[6], ranked[9]}
    val  = {ranked[2], ranked[7], ranked[10]}
    train = set(range(16)) - test - val
    assert len(train) == 10 and len(val) == 3 and len(test) == 3
    assert not (train & val or train & test or val & test)
    return {"train": sorted(train), "val": sorted(val), "test": sorted(test)}

def load_terrain_valid(zone, shape):
    p = TERRAIN_DIR / f"{zone}_terrain_v4.tif"
    with rasterio.open(p) as src:
        if (src.height, src.width) != shape:
            raise RuntimeError(f"{zone}: terrain shape mismatch")
        masks = src.read_masks()
        valid = np.all(masks > 0, axis=0)
    return valid

def load_label(path):
    with rasterio.open(path) as src:
        a = src.read(1)
        profile = {
            "crs": str(src.crs),
            "height": src.height,
            "width": src.width,
            "transform": tuple(src.transform)[:6],
            "nodata": src.nodata,
        }
    vals = set(np.unique(a).tolist())
    if not vals.issubset({0, 1, LABEL_NODATA}):
        raise RuntimeError(f"{path}: unexpected values {sorted(vals)}")
    return a, profile

def patch_valid(valid_ii, r, c):
    return rect_sum(valid_ii, r, c) == PATCH * PATCH

def patch_positive(flood_ii, r, c):
    return rect_sum(flood_ii, r, c) >= MIN_FLOOD_PIXELS

def rank_blocks(flood_ii, valid_ii, blocks):
    counts = []
    for bid, block in blocks.items():
        npos = 0
        nvalid = 0
        for r, c in centres_for_block(block, STRIDE):
            if not patch_valid(valid_ii, r, c):
                continue
            nvalid += 1
            npos += int(patch_positive(flood_ii, r, c))
        counts.append((bid, npos, nvalid))
    counts.sort(key=lambda x: (-x[1], x[0]))
    return [x[0] for x in counts], counts

def collect_binary(flood_ii, valid_ii, blocks, block_ids, label_value, stride):
    out = []
    for bid in block_ids:
        for r, c in centres_for_block(blocks[bid], stride):
            if not patch_valid(valid_ii, r, c):
                continue
            y = int(patch_positive(flood_ii, r, c))
            if y == int(label_value):
                out.append((r, c, bid))
    return out

def pick(candidates, n, rng, used=None):
    if used is None:
        used = set()
    good = [x for x in candidates if (x[0], x[1]) not in used]
    rng.shuffle(good)
    chosen = good[:min(n, len(good))]
    used.update((r, c) for r, c, _ in chosen)
    return chosen

def guard_assert(rows, blocks):
    for x in rows:
        r, c, bid = int(x["row"]), int(x["col"]), int(x["block"])
        b = blocks[bid]
        assert r - HALF >= b["r0"] and r + HALF <= b["r1"]
        assert c - HALF >= b["c0"] and c + HALF <= b["c1"]

def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

def verify_predictor_inventory():
    manifest = {}
    for z in ZONES:
        manifest[z] = {}
        for y in MAIN_YEARS:
            d = PRED_DIR / z
            paths = sorted(d.glob(f"{z}_{y}_bands16_v4clean*.tif"))
            exp = 2 if z == "Kogi" else 1
            if len(paths) != exp:
                raise RuntimeError(f"{z} {y}: {len(paths)} predictor TIFFs, expected {exp}")
            for p in paths:
                with rasterio.open(p) as src:
                    if src.count != 16:
                        raise RuntimeError(f"{p}: expected 16 bands")
            manifest[z][str(y)] = [str(p) for p in paths]
    (OUT / "predictor_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest

def static_index():
    all_summary = {}
    for zone in ZONES:
        print("\n" + "="*100)
        print("STATIC", zone)
        print("="*100)

        label_path = STATIC_LABEL_DIR / f"{zone}_GFD_flood_label.tif"
        label, profile = load_label(label_path)
        H, W = label.shape
        terrain_valid = load_terrain_valid(zone, (H, W))

        valid = (label != LABEL_NODATA) & terrain_valid
        flood = (label == 1)

        valid_ii = make_integral(valid)
        flood_ii = make_integral(flood)

        blocks = make_blocks(H, W)
        ranked, block_counts = rank_blocks(flood_ii, valid_ii, blocks)
        split_blocks = split_blocks_from_ranked(ranked)

        print("ranked blocks:", block_counts)
        print("split blocks :", split_blocks)

        scale = ZONE_SCALE[zone]
        target = {
            s: {k: int(TARGETS_STATIC[s][k] * scale) for k in [0,1]}
            for s in TARGETS_STATIC
        }

        rng = np.random.default_rng(SEED)
        rows = []

        for split in ["train", "val", "test"]:
            used = set()

            pos = pick(
                collect_binary(flood_ii, valid_ii, blocks, split_blocks[split], 1, STRIDE),
                target[split][1], rng, used
            )
            if split == "train" and len(pos) < target[split][1]:
                extra = pick(
                    collect_binary(flood_ii, valid_ii, blocks, split_blocks[split], 1, DENSE_STRIDE),
                    target[split][1] - len(pos), rng, used
                )
                pos += extra

            neg = pick(
                collect_binary(flood_ii, valid_ii, blocks, split_blocks[split], 0, STRIDE),
                target[split][0], rng, used
            )

            for r,c,bid in pos:
                rows.append(dict(zone=zone, task="static", split=split,
                                 row=r, col=c, block=bid, label=1, stratum="flood"))
            for r,c,bid in neg:
                rows.append(dict(zone=zone, task="static", split=split,
                                 row=r, col=c, block=bid, label=0, stratum="nonflood"))

            print(f"{split:5s}: positive={len(pos):4d} negative={len(neg):4d}")

        guard_assert(rows, blocks)

        split_sets = {
            s: {int(r["block"]) for r in rows if r["split"] == s}
            for s in ["train","val","test"]
        }
        assert not (split_sets["train"] & split_sets["val"])
        assert not (split_sets["train"] & split_sets["test"])
        assert not (split_sets["val"] & split_sets["test"])

        write_csv(OUT / f"static_centres_{zone}.csv", rows)
        all_summary[zone] = dict(
            profile=profile,
            block_counts=block_counts,
            split_blocks=split_blocks,
            counts={
                s: {
                    "positive": sum(r["split"]==s and int(r["label"])==1 for r in rows),
                    "negative": sum(r["split"]==s and int(r["label"])==0 for r in rows),
                } for s in ["train","val","test"]
            },
            valid_pixel_pct=float(valid.mean()*100),
        )

        del valid_ii, flood_ii, terrain_valid, valid, flood, label

    return all_summary

def temporal_index():
    summary = {}
    for zone in ["Kogi", "Borno", "Sokoto"]:
        print("\n" + "="*100)
        print("TEMPORAL", zone)
        print("="*100)

        pre, pprof = load_label(TEMP_LABEL_DIR / f"{zone}_GFD_pre2012.tif")
        post, qprof = load_label(TEMP_LABEL_DIR / f"{zone}_GFD_post2012.tif")
        if pre.shape != post.shape:
            raise RuntimeError(f"{zone}: temporal shapes differ")

        H, W = pre.shape
        terrain_valid = load_terrain_valid(zone, (H, W))
        valid = (pre != LABEL_NODATA) & (post != LABEL_NODATA) & terrain_valid

        pre_flood = (pre == 1)
        post_flood = (post == 1)

        valid_ii = make_integral(valid)
        pre_ii = make_integral(pre_flood)
        post_ii = make_integral(post_flood)

        blocks = make_blocks(H, W)

        ranked, block_counts = rank_blocks(pre_ii, valid_ii, blocks)
        split_blocks = split_blocks_from_ranked(ranked)

        print("PRE-ranked blocks:", block_counts)
        print("split blocks     :", split_blocks)

        rng = np.random.default_rng(SEED)
        rows = []

        for split in ["train", "val"]:
            used = set()
            pos = pick(
                collect_binary(pre_ii, valid_ii, blocks, split_blocks[split], 1, STRIDE),
                TARGETS_TEMP[split][1], rng, used
            )
            if split == "train" and len(pos) < TARGETS_TEMP[split][1]:
                pos += pick(
                    collect_binary(pre_ii, valid_ii, blocks, split_blocks[split], 1, DENSE_STRIDE),
                    TARGETS_TEMP[split][1] - len(pos), rng, used
                )
            neg = pick(
                collect_binary(pre_ii, valid_ii, blocks, split_blocks[split], 0, STRIDE),
                TARGETS_TEMP[split][0], rng, used
            )

            for r,c,bid in pos:
                rows.append(dict(zone=zone, task="temporal", split=split,
                                 row=r, col=c, block=bid, label=1, stratum="pre_flood"))
            for r,c,bid in neg:
                rows.append(dict(zone=zone, task="temporal", split=split,
                                 row=r, col=c, block=bid, label=0, stratum="pre_nonflood"))
            print(f"{split:5s}: positive={len(pos):4d} negative={len(neg):4d}")

        rec, nov, neg = [], [], []
        for bid in split_blocks["test"]:
            for r,c in centres_for_block(blocks[bid], STRIDE):
                if not patch_valid(valid_ii, r, c):
                    continue
                pre_pos = patch_positive(pre_ii, r, c)
                post_pos = patch_positive(post_ii, r, c)
                if post_pos and pre_pos:
                    rec.append((r,c,bid))
                elif post_pos and not pre_pos:
                    nov.append((r,c,bid))
                else:
                    neg.append((r,c,bid))

        rng.shuffle(rec); rng.shuffle(nov); rng.shuffle(neg)
        rec = rec[:min(TARGETS_TEMP["test_recurrent"], len(rec))]
        nov = nov[:min(TARGETS_TEMP["test_novel"], len(nov))]
        neg = neg[:min(TARGETS_TEMP["test_negative"], len(neg))]

        for r,c,bid in rec:
            rows.append(dict(zone=zone, task="temporal", split="test",
                             row=r, col=c, block=bid, label=1, stratum="recurrent"))
        for r,c,bid in nov:
            rows.append(dict(zone=zone, task="temporal", split="test",
                             row=r, col=c, block=bid, label=1, stratum="novel"))
        for r,c,bid in neg:
            rows.append(dict(zone=zone, task="temporal", split="test",
                             row=r, col=c, block=bid, label=0, stratum="post_nonflood"))

        print(f"test : recurrent={len(rec):4d} novel={len(nov):4d} negative={len(neg):4d}")

        guard_assert(rows, blocks)
        split_sets = {
            s: {int(r["block"]) for r in rows if r["split"] == s}
            for s in ["train","val","test"]
        }
        assert not (split_sets["train"] & split_sets["val"])
        assert not (split_sets["train"] & split_sets["test"])
        assert not (split_sets["val"] & split_sets["test"])

        write_csv(OUT / f"temporal_centres_{zone}.csv", rows)
        summary[zone] = dict(
            pre_profile=pprof,
            post_profile=qprof,
            block_counts_pre=block_counts,
            split_blocks=split_blocks,
            counts={
                "train_pos": sum(r["split"]=="train" and int(r["label"])==1 for r in rows),
                "train_neg": sum(r["split"]=="train" and int(r["label"])==0 for r in rows),
                "val_pos": sum(r["split"]=="val" and int(r["label"])==1 for r in rows),
                "val_neg": sum(r["split"]=="val" and int(r["label"])==0 for r in rows),
                "test_recurrent": sum(r["stratum"]=="recurrent" for r in rows),
                "test_novel": sum(r["stratum"]=="novel" for r in rows),
                "test_negative": sum(r["stratum"]=="post_nonflood" for r in rows),
            },
            valid_pixel_pct=float(valid.mean()*100),
        )

        del valid_ii, pre_ii, post_ii, terrain_valid, valid, pre_flood, post_flood, pre, post

    summary["Anambra"] = {
        "status": "not_estimable",
        "reason": "post2012 GFD label has zero positive pixels"
    }
    return summary

def main():
    verify_predictor_inventory()

    config = {
        "version": "V4_PATCH_INDEX_1",
        "patch": PATCH,
        "half_guard": HALF,
        "stride_val_test": STRIDE,
        "dense_train_positive_stride": DENSE_STRIDE,
        "flood_fraction_threshold": FLOOD_THRESH,
        "min_flood_pixels_per_patch": MIN_FLOOD_PIXELS,
        "blocks": [BR, BC],
        "seed": SEED,
        "main_predictor_years": MAIN_YEARS,
        "temporal_predictor_years": TEMP_YEARS,
        "bands": 16,
        "label_nodata": LABEL_NODATA,
        "missing_predictor_rule": (
            "Do not use predictor missingness to choose split/centres. "
            "At training time, fit normalization on TRAIN patches only while ignoring nodata; "
            "after normalization, replace missing values with 0 (the training mean in standardized space). "
            "No missingness mask is supplied to the model."
        ),
        "split_rule": (
            "4x4 geographic blocks; rank using positive patch-centre counts; "
            "test ranks 2,7,10; val ranks 3,8,11; train remaining 10; "
            "32x32 patches with 16-pixel block guard."
        ),
        "temporal_rule": (
            "Spatial blocks ranked using PRE-2012 labels only. Train/val candidates use PRE labels only. "
            "POST labels are consulted only inside held-out TEST blocks to define recurrent/novel/post-negative strata."
        ),
    }

    static_summary = static_index()
    temporal_summary = temporal_index()

    (OUT / "config.json").write_text(json.dumps(config, indent=2))
    (OUT / "static_summary.json").write_text(json.dumps(static_summary, indent=2))
    (OUT / "temporal_summary.json").write_text(json.dumps(temporal_summary, indent=2))

    print("\n" + "="*100)
    print("PATCH INDEX BUILD COMPLETE")
    print("="*100)
    print("Output:", OUT)
    print("Predictor years (main):", MAIN_YEARS[0], "-", MAIN_YEARS[-1], f"({len(MAIN_YEARS)} years)")
    print("Predictor years (temporal):", TEMP_YEARS[0], "-", TEMP_YEARS[-1], f"({len(TEMP_YEARS)} years)")
    print("No predictor patches were duplicated to .npy files.")
    print("Anambra temporal test: NOT ESTIMABLE (zero post-2012 positives).")

if __name__ == "__main__":
    main()
