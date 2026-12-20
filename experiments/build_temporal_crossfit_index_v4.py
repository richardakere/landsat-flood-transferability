#!/usr/bin/env python3

from pathlib import Path
import csv
import json
import math
import gc

import numpy as np
import rasterio


BASE = Path("/data/workzone/akere/Project")

TDIR = (
    BASE
    / "labels_temporal_v4"
    / "GFD_labels"
)

TERRAIN = BASE / "terrain_v4"

OUT = (
    BASE
    / "temporal_crossfit_index_v4"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


ZONES = [
    "Kogi",
    "Borno",
    "Sokoto",
    "Anambra",
]

PATCH = 32
HALF = 16

STRIDE = 32
DENSE_STRIDE = 16

BR = 4
BC = 4

FLOOD_THRESH = 0.005

MIN_FLOOD_PIXELS = math.ceil(
    PATCH * PATCH * FLOOD_THRESH
)

LABEL_NODATA = 255

TRAIN_TARGET = 900
VAL_TARGET = 200

SPLIT_SEED = 42


# ============================================================
# Integral image utilities
# ============================================================

def integral(a):
    a = a.astype(
        np.int32,
        copy=False,
    )

    x = np.cumsum(
        a,
        axis=0,
        dtype=np.int32,
    )

    np.cumsum(
        x,
        axis=1,
        dtype=np.int32,
        out=x,
    )

    ii = np.zeros(
        (
            a.shape[0] + 1,
            a.shape[1] + 1,
        ),
        dtype=np.int32,
    )

    ii[1:, 1:] = x

    return ii


def rect_sum(
    ii,
    r,
    c,
):
    r0 = r - HALF
    r1 = r + HALF

    c0 = c - HALF
    c1 = c + HALF

    return int(
        ii[r1, c1]
        - ii[r0, c1]
        - ii[r1, c0]
        + ii[r0, c0]
    )


def patch_valid(
    valid_ii,
    r,
    c,
):
    return (
        rect_sum(
            valid_ii,
            r,
            c,
        )
        == PATCH * PATCH
    )


def patch_positive(
    flood_ii,
    r,
    c,
):
    return (
        rect_sum(
            flood_ii,
            r,
            c,
        )
        >= MIN_FLOOD_PIXELS
    )


# ============================================================
# Geographic blocks
# ============================================================

def make_blocks(
    H,
    W,
):
    redges = np.linspace(
        0,
        H,
        BR + 1,
        dtype=int,
    )

    cedges = np.linspace(
        0,
        W,
        BC + 1,
        dtype=int,
    )

    blocks = {}

    for br in range(BR):
        for bc in range(BC):

            bid = (
                br * BC + bc
            )

            blocks[bid] = {
                "r0":
                    int(redges[br]),

                "r1":
                    int(
                        redges[
                            br + 1
                        ]
                    ),

                "c0":
                    int(cedges[bc]),

                "c1":
                    int(
                        cedges[
                            bc + 1
                        ]
                    ),
            }

    return blocks


def centres(
    block,
    stride,
):
    r0 = (
        block["r0"]
        + HALF
    )

    r1 = (
        block["r1"]
        - HALF
    )

    c0 = (
        block["c0"]
        + HALF
    )

    c1 = (
        block["c1"]
        - HALF
    )

    if (
        r1 <= r0
        or c1 <= c0
    ):
        return []

    return [
        (
            int(r),
            int(c),
        )
        for r
        in np.arange(
            r0,
            r1,
            stride,
        )
        for c
        in np.arange(
            c0,
            c1,
            stride,
        )
    ]


# ============================================================
# Load labels / valid footprint
# ============================================================

def load_label(
    path,
):
    with rasterio.open(
        path
    ) as src:

        a = src.read(1)

        profile = {
            "height":
                src.height,

            "width":
                src.width,

            "crs":
                str(src.crs),

            "nodata":
                src.nodata,
        }

    vals = set(
        np.unique(
            a
        ).tolist()
    )

    if not vals.issubset(
        {
            0,
            1,
            LABEL_NODATA,
        }
    ):
        raise RuntimeError(
            f"{path}: "
            f"unexpected values "
            f"{sorted(vals)}"
        )

    return a, profile


def terrain_valid(
    zone,
    shape,
):
    p = (
        TERRAIN
        / f"{zone}_terrain_v4.tif"
    )

    with rasterio.open(
        p
    ) as src:

        if (
            src.height,
            src.width,
        ) != shape:

            raise RuntimeError(
                f"{zone}: "
                "terrain/label shape mismatch"
            )

        # Terrain bands share the same
        # footprint, so one mask is enough.
        valid = (
            src.read_masks(1)
            > 0
        )

    return valid


# ============================================================
# Candidate collection
# ============================================================

def collect_pre(
    pre_ii,
    valid_ii,
    blocks,
    block_ids,
    label_value,
    stride,
):
    out = []

    for bid in block_ids:

        for r, c in centres(
            blocks[bid],
            stride,
        ):

            if not patch_valid(
                valid_ii,
                r,
                c,
            ):
                continue

            y = int(
                patch_positive(
                    pre_ii,
                    r,
                    c,
                )
            )

            if (
                y
                == int(
                    label_value
                )
            ):
                out.append(
                    (
                        r,
                        c,
                        bid,
                    )
                )

    return out


def unique_candidates(
    seq,
):
    d = {}

    for r, c, bid in seq:
        d[
            (
                int(r),
                int(c),
            )
        ] = (
            int(r),
            int(c),
            int(bid),
        )

    return list(
        d.values()
    )


def select_train(
    pre_ii,
    valid_ii,
    blocks,
    train_blocks,
    rng,
):

    coarse_pos = collect_pre(
        pre_ii,
        valid_ii,
        blocks,
        train_blocks,
        1,
        STRIDE,
    )

    dense_pos = collect_pre(
        pre_ii,
        valid_ii,
        blocks,
        train_blocks,
        1,
        DENSE_STRIDE,
    )

    neg = collect_pre(
        pre_ii,
        valid_ii,
        blocks,
        train_blocks,
        0,
        STRIDE,
    )

    rng.shuffle(
        coarse_pos
    )

    chosen_pos = (
        coarse_pos[
            :min(
                TRAIN_TARGET,
                len(
                    coarse_pos
                ),
            )
        ]
    )

    used = {
        (
            r,
            c,
        )
        for r, c, _
        in chosen_pos
    }

    if (
        len(chosen_pos)
        < TRAIN_TARGET
    ):

        dense_extra = [
            x
            for x in unique_candidates(
                dense_pos
            )
            if (
                x[0],
                x[1],
            )
            not in used
        ]

        rng.shuffle(
            dense_extra
        )

        need = (
            TRAIN_TARGET
            - len(
                chosen_pos
            )
        )

        chosen_pos += (
            dense_extra[:need]
        )

    # Keep train class-balanced.
    n = min(
        TRAIN_TARGET,
        len(
            chosen_pos
        ),
        len(neg),
    )

    chosen_pos = (
        chosen_pos[:n]
    )

    rng.shuffle(
        neg
    )

    chosen_neg = (
        neg[:n]
    )

    return (
        chosen_pos,
        chosen_neg,
        len(coarse_pos),
        len(
            unique_candidates(
                coarse_pos
                + dense_pos
            )
        ),
        len(neg),
    )


def select_val(
    pre_ii,
    valid_ii,
    blocks,
    val_blocks,
    rng,
):

    pos = collect_pre(
        pre_ii,
        valid_ii,
        blocks,
        val_blocks,
        1,
        STRIDE,
    )

    neg = collect_pre(
        pre_ii,
        valid_ii,
        blocks,
        val_blocks,
        0,
        STRIDE,
    )

    n = min(
        VAL_TARGET,
        len(pos),
        len(neg),
    )

    rng.shuffle(
        pos
    )

    rng.shuffle(
        neg
    )

    return (
        pos[:n],
        neg[:n],
        len(pos),
        len(neg),
    )


# ============================================================
# Main
# ============================================================

all_summary = {}

for zi, zone in enumerate(
    ZONES
):

    print(
        "\n"
        + "=" * 105
    )

    print(
        "TEMPORAL CROSSFIT:",
        zone
    )

    print(
        "=" * 105
    )

    pre, pre_profile = load_label(
        TDIR
        / f"{zone}_GFD_pre2012.tif"
    )

    post, post_profile = load_label(
        TDIR
        / f"{zone}_GFD_post2012.tif"
    )

    if (
        pre.shape
        != post.shape
    ):
        raise RuntimeError(
            f"{zone}: "
            "pre/post shape mismatch"
        )

    H, W = pre.shape

    terr_valid = terrain_valid(
        zone,
        (H, W),
    )

    valid = (
        (pre != LABEL_NODATA)
        & (post != LABEL_NODATA)
        & terr_valid
    )

    pre_flood = (
        pre == 1
    )

    post_flood = (
        post == 1
    )

    print(
        "pre positive pixels :",
        f"{int(pre_flood.sum()):,}"
    )

    print(
        "post positive pixels:",
        f"{int(post_flood.sum()):,}"
    )

    if (
        post_flood.sum()
        == 0
    ):
        print(
            "STATUS: NOT ESTIMABLE — "
            "zero post-2012 positives"
        )

        all_summary[
            zone
        ] = {
            "status":
                "not_estimable",

            "reason":
                (
                    "zero post-2012 "
                    "positive pixels"
                ),
        }

        del (
            pre,
            post,
            terr_valid,
            valid,
            pre_flood,
            post_flood,
        )

        gc.collect()

        continue

    valid_ii = integral(
        valid
    )

    pre_ii = integral(
        pre_flood
    )

    post_ii = integral(
        post_flood
    )

    blocks = make_blocks(
        H,
        W,
    )

    # --------------------------------------------------------
    # Rank blocks using PRE-2012 labels only.
    # --------------------------------------------------------

    ranked_info = []

    for bid in range(16):

        n_pos = 0
        n_valid = 0

        for r, c in centres(
            blocks[bid],
            STRIDE,
        ):

            if not patch_valid(
                valid_ii,
                r,
                c,
            ):
                continue

            n_valid += 1

            n_pos += int(
                patch_positive(
                    pre_ii,
                    r,
                    c,
                )
            )

        ranked_info.append(
            (
                bid,
                n_pos,
                n_valid,
            )
        )

    ranked_info.sort(
        key=lambda x:
        (
            -x[1],
            x[0],
        )
    )

    ranked = [
        x[0]
        for x in ranked_info
    ]

    print(
        "PRE-ranked blocks:",
        ranked_info
    )

    # --------------------------------------------------------
    # Four geographic cross-fit test groups.
    #
    # Round-robin through the PRE-ranked list spreads
    # flood-rich and flood-poor blocks across folds.
    #
    # Every block is TEST exactly once.
    # --------------------------------------------------------

    test_groups = {
        f:
        ranked[f::4]
        for f in range(4)
    }

    test_seen = []

    trainval_rows = []
    test_rows = []

    fold_summaries = []

    for fold in range(4):

        test_blocks = list(
            test_groups[
                fold
            ]
        )

        # Two validation blocks from the next
        # geographic group. Choice still depends
        # only on PRE ranking, never POST labels.
        val_source = list(
            test_groups[
                (fold + 1) % 4
            ]
        )

        val_blocks = (
            val_source[:2]
        )

        train_blocks = sorted(
            set(
                range(16)
            )
            - set(
                test_blocks
            )
            - set(
                val_blocks
            )
        )

        assert (
            len(test_blocks)
            == 4
        )

        assert (
            len(val_blocks)
            == 2
        )

        assert (
            len(train_blocks)
            == 10
        )

        assert not (
            set(train_blocks)
            & set(val_blocks)
        )

        assert not (
            set(train_blocks)
            & set(test_blocks)
        )

        assert not (
            set(val_blocks)
            & set(test_blocks)
        )

        test_seen.extend(
            test_blocks
        )

        rng = (
            np.random.default_rng(
                SPLIT_SEED
                + zi * 100
                + fold
            )
        )

        (
            tr_pos,
            tr_neg,
            tr_pos_coarse_n,
            tr_pos_dense_unique_n,
            tr_neg_available,
        ) = select_train(
            pre_ii,
            valid_ii,
            blocks,
            train_blocks,
            rng,
        )

        (
            va_pos,
            va_neg,
            va_pos_available,
            va_neg_available,
        ) = select_val(
            pre_ii,
            valid_ii,
            blocks,
            val_blocks,
            rng,
        )

        for (
            split,
            label,
            seq,
        ) in [
            (
                "train",
                1,
                tr_pos,
            ),
            (
                "train",
                0,
                tr_neg,
            ),
            (
                "val",
                1,
                va_pos,
            ),
            (
                "val",
                0,
                va_neg,
            ),
        ]:

            for r, c, bid in seq:

                trainval_rows.append({
                    "zone":
                        zone,

                    "fold":
                        fold,

                    "split":
                        split,

                    "row":
                        r,

                    "col":
                        c,

                    "block":
                        bid,

                    "label":
                        label,
                })

        # ----------------------------------------------------
        # POST labels are first consulted HERE,
        # after fold geography has been fixed.
        # ----------------------------------------------------

        rec = 0
        nov = 0
        neg = 0

        for bid in test_blocks:

            for r, c in centres(
                blocks[bid],
                STRIDE,
            ):

                if not patch_valid(
                    valid_ii,
                    r,
                    c,
                ):
                    continue

                pre_pos = (
                    patch_positive(
                        pre_ii,
                        r,
                        c,
                    )
                )

                post_pos = (
                    patch_positive(
                        post_ii,
                        r,
                        c,
                    )
                )

                if (
                    post_pos
                    and pre_pos
                ):
                    stratum = (
                        "recurrent"
                    )
                    rec += 1

                elif (
                    post_pos
                    and not pre_pos
                ):
                    stratum = (
                        "novel"
                    )
                    nov += 1

                else:
                    # Correct temporal negative:
                    # negative in POST period.
                    stratum = (
                        "post_negative"
                    )
                    neg += 1

                test_rows.append({
                    "zone":
                        zone,

                    "fold":
                        fold,

                    "row":
                        r,

                    "col":
                        c,

                    "block":
                        bid,

                    "stratum":
                        stratum,
                })

        fs = {
            "fold":
                fold,

            "train_blocks":
                train_blocks,

            "val_blocks":
                val_blocks,

            "test_blocks":
                test_blocks,

            "train_selected_positive":
                len(tr_pos),

            "train_selected_negative":
                len(tr_neg),

            "train_positive_stride32_available":
                tr_pos_coarse_n,

            "train_positive_stride16_unique_available":
                tr_pos_dense_unique_n,

            "train_negative_available":
                tr_neg_available,

            "val_selected_positive":
                len(va_pos),

            "val_selected_negative":
                len(va_neg),

            "val_positive_available":
                va_pos_available,

            "val_negative_available":
                va_neg_available,

            "test_recurrent":
                rec,

            "test_novel":
                nov,

            "test_post_negative":
                neg,
        }

        fold_summaries.append(
            fs
        )

        print(
            f"\nFOLD {fold}"
        )

        print(
            "  train blocks:",
            train_blocks
        )

        print(
            "  val blocks  :",
            val_blocks
        )

        print(
            "  test blocks :",
            test_blocks
        )

        print(
            "  train       :",
            f"{len(tr_pos)} pos / "
            f"{len(tr_neg)} neg"
        )

        print(
            "  val         :",
            f"{len(va_pos)} pos / "
            f"{len(va_neg)} neg"
        )

        print(
            "  test        :",
            f"rec={rec} "
            f"nov={nov} "
            f"post-neg={neg}"
        )

    # Every block must be TEST exactly once.
    assert (
        sorted(test_seen)
        == list(
            range(16)
        )
    )

    total_rec = sum(
        x[
            "test_recurrent"
        ]
        for x in fold_summaries
    )

    total_nov = sum(
        x[
            "test_novel"
        ]
        for x in fold_summaries
    )

    total_neg = sum(
        x[
            "test_post_negative"
        ]
        for x in fold_summaries
    )

    # Primary temporal evaluation retains at most
    # 300 positives per stratum, matching the old
    # intended test size, but uses all available
    # positives when fewer than 300 exist.
    eval_rec = min(
        300,
        total_rec,
    )

    eval_nov = min(
        300,
        total_nov,
    )

    # Separate standardized 1:9 negative pools
    # will be selected for each positive stratum.
    eval_rec_neg = min(
        total_neg,
        9 * eval_rec,
    )

    eval_nov_neg = min(
        total_neg,
        9 * eval_nov,
    )

    print(
        "\nCROSSFIT AGGREGATE"
    )

    print(
        "  recurrent candidates :",
        total_rec
    )

    print(
        "  novel candidates     :",
        total_nov
    )

    print(
        "  post-negative pool   :",
        total_neg
    )

    print(
        "  planned recurrent eval:",
        f"{eval_rec} pos + "
        f"{eval_rec_neg} neg"
    )

    print(
        "  planned novel eval    :",
        f"{eval_nov} pos + "
        f"{eval_nov_neg} neg"
    )

    # --------------------------------------------------------
    # Save exact metadata
    # --------------------------------------------------------

    tv_path = (
        OUT
        / f"{zone}_trainval_centres.csv"
    )

    with tv_path.open(
        "w",
        newline="",
    ) as f:

        w = csv.DictWriter(
            f,
            fieldnames=[
                "zone",
                "fold",
                "split",
                "row",
                "col",
                "block",
                "label",
            ],
        )

        w.writeheader()
        w.writerows(
            trainval_rows
        )

    test_path = (
        OUT
        / f"{zone}_test_candidates.csv"
    )

    with test_path.open(
        "w",
        newline="",
    ) as f:

        w = csv.DictWriter(
            f,
            fieldnames=[
                "zone",
                "fold",
                "row",
                "col",
                "block",
                "stratum",
            ],
        )

        w.writeheader()
        w.writerows(
            test_rows
        )

    zsummary = {
        "status":
            "estimable",

        "protocol":
            {
                "predictor_years":
                    list(
                        range(
                            2000,
                            2012,
                        )
                    ),

                "n_predictor_years":
                    12,

                "bands":
                    16,

                "patch":
                    PATCH,

                "stride":
                    STRIDE,

                "dense_train_positive_stride":
                    DENSE_STRIDE,

                "flood_fraction_threshold":
                    FLOOD_THRESH,

                "minimum_flood_pixels":
                    MIN_FLOOD_PIXELS,

                "geographic_blocks":
                    16,

                "crossfit_folds":
                    4,

                "test_blocks_per_fold":
                    4,

                "validation_blocks_per_fold":
                    2,

                "training_blocks_per_fold":
                    10,

                "fold_assignment":
                    (
                        "blocks ranked using "
                        "PRE-2012 labels only; "
                        "round-robin allocation "
                        "across four test folds"
                    ),

                "post_label_usage":
                    (
                        "POST labels consulted only "
                        "after test geography is fixed, "
                        "to classify held-out patches "
                        "as recurrent, novel, or "
                        "post-negative"
                    ),

                "test_negative_definition":
                    (
                        "post-2012 negative regardless "
                        "of pre-2012 status"
                    ),
            },

        "pre_profile":
            pre_profile,

        "post_profile":
            post_profile,

        "pre_ranked_blocks":
            ranked_info,

        "test_groups":
            {
                str(k): v
                for k, v
                in test_groups.items()
            },

        "folds":
            fold_summaries,

        "aggregate_test_candidates":
            {
                "recurrent":
                    total_rec,

                "novel":
                    total_nov,

                "post_negative":
                    total_neg,
            },

        "planned_standardized_evaluation":
            {
                "recurrent_positive":
                    eval_rec,

                "recurrent_negative":
                    eval_rec_neg,

                "novel_positive":
                    eval_nov,

                "novel_negative":
                    eval_nov_neg,
            },
    }

    with (
        OUT
        / f"{zone}_summary.json"
    ).open(
        "w"
    ) as f:

        json.dump(
            zsummary,
            f,
            indent=2,
        )

    all_summary[
        zone
    ] = zsummary

    del (
        pre,
        post,
        terr_valid,
        valid,
        pre_flood,
        post_flood,
        valid_ii,
        pre_ii,
        post_ii,
    )

    gc.collect()


with (
    OUT
    / "temporal_crossfit_summary.json"
).open(
    "w"
) as f:

    json.dump(
        all_summary,
        f,
        indent=2,
    )


print(
    "\n"
    + "=" * 105
)

print(
    "FINAL TEMPORAL CROSSFIT INDEX"
)

print(
    "=" * 105
)

for zone in ZONES:

    s = all_summary[
        zone
    ]

    if (
        s["status"]
        == "not_estimable"
    ):

        print(
            f"{zone:8s}: "
            "NOT ESTIMABLE"
        )

        continue

    a = s[
        "aggregate_test_candidates"
    ]

    p = s[
        "planned_standardized_evaluation"
    ]

    print(
        f"{zone:8s}: "
        f"raw rec={a['recurrent']:4d} "
        f"nov={a['novel']:4d} "
        f"neg={a['post_negative']:6d} | "
        f"eval rec={p['recurrent_positive']:3d}+"
        f"{p['recurrent_negative']:4d} "
        f"nov={p['novel_positive']:3d}+"
        f"{p['novel_negative']:4d}"
    )

print(
    "\nRESULT: INDEX BUILD PASS"
)
