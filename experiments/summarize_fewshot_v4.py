#!/usr/bin/env python3

import json
import csv
from pathlib import Path

import numpy as np


BASE = Path("results_fewshot_v4")
OUT = Path("frozen_results_v4/fewshot_adaptation")
OUT.mkdir(parents=True, exist_ok=True)

ZONES = [
    "Kogi",
    "Anambra",
    "Sokoto",
    "Borno",
]

SEEDS_EXPECTED = {
    "42",
    "123",
    "456",
    "789",
    "2024",
}

SHOTS = [
    50,
    100,
    200,
    400,
]

CONDITIONS = [
    "zeroshot",
    "head_50",
    "full_50",
    "head_100",
    "full_100",
    "head_200",
    "full_200",
    "head_400",
    "full_400",
]


def ms(x):
    x = np.asarray(
        x,
        dtype=float,
    )

    return (
        float(x.mean()),
        float(x.std(ddof=1)),
    )


def fmt(x):
    m, s = ms(x)
    return f"{m:.4f}±{s:.4f}"


def load_pair(source, target):

    p = (
        BASE
        / f"{source}_to_{target}.json"
    )

    if not p.exists():
        raise RuntimeError(
            f"Missing pair file: {p}"
        )

    r = json.load(
        p.open()
    )

    seeds = set(
        r["seeds"].keys()
    )

    if seeds != SEEDS_EXPECTED:
        raise RuntimeError(
            f"{source}->{target}: "
            f"seed mismatch {sorted(seeds)}"
        )

    for seed in SEEDS_EXPECTED:

        cond = (
            r["seeds"][seed][
                "conditions"
            ]
        )

        missing = (
            set(CONDITIONS)
            - set(cond)
        )

        if missing:
            raise RuntimeError(
                f"{source}->{target} "
                f"seed {seed}: "
                f"missing {sorted(missing)}"
            )

    return r


# ============================================================
# Load all 12 directed pairs
# ============================================================

pairs = {}

for src in ZONES:
    for tgt in ZONES:

        if src == tgt:
            continue

        pairs[
            (src, tgt)
        ] = load_pair(
            src,
            tgt,
        )


print("=" * 122)
print("V4 FEW-SHOT ADAPTATION — 12 DIRECTED PAIRS × 5 SEEDS")
print("=" * 122)

print(
    "Protocol: zero-shot + head/full fine-tuning "
    "with N={50,100,200,400} balanced target-TRAIN patches."
)

print(
    "F1@valT uses the full target validation split for "
    "threshold selection and is therefore reported as "
    "validation-assisted."
)


# ============================================================
# Detailed pair-condition table
# ============================================================

rows = []

for (src, tgt), r in pairs.items():

    zero_auc_by_seed = {}
    zero_ap_by_seed = {}

    for seed in sorted(
        SEEDS_EXPECTED,
        key=int,
    ):

        z = (
            r["seeds"][seed][
                "conditions"
            ][
                "zeroshot"
            ][
                "test_fixed_0p5"
            ]
        )

        zero_auc_by_seed[
            seed
        ] = float(
            z["auc"]
        )

        zero_ap_by_seed[
            seed
        ] = float(
            z["ap"]
        )

    for condition in CONDITIONS:

        auc = []
        ap = []

        f1_fixed = []
        f1_val = []

        brier = []
        ece = []

        thresholds = []

        delta_auc = []
        delta_ap = []

        for seed in sorted(
            SEEDS_EXPECTED,
            key=int,
        ):

            c = (
                r["seeds"][seed][
                    "conditions"
                ][condition]
            )

            fixed = (
                c[
                    "test_fixed_0p5"
                ]
            )

            valt = (
                c[
                    "test_val_threshold"
                ]
            )

            auc.append(
                float(
                    fixed["auc"]
                )
            )

            ap.append(
                float(
                    fixed["ap"]
                )
            )

            f1_fixed.append(
                float(
                    fixed["f1"]
                )
            )

            f1_val.append(
                float(
                    valt["f1"]
                )
            )

            brier.append(
                float(
                    fixed["brier"]
                )
            )

            ece.append(
                float(
                    fixed["ece10"]
                )
            )

            thresholds.append(
                float(
                    c[
                        "target_val_threshold"
                    ]
                )
            )

            delta_auc.append(
                float(
                    fixed["auc"]
                )
                - zero_auc_by_seed[
                    seed
                ]
            )

            delta_ap.append(
                float(
                    fixed["ap"]
                )
                - zero_ap_by_seed[
                    seed
                ]
            )

        auc_m, auc_s = ms(auc)
        ap_m, ap_s = ms(ap)

        ff_m, ff_s = ms(
            f1_fixed
        )

        fv_m, fv_s = ms(
            f1_val
        )

        br_m, br_s = ms(
            brier
        )

        ec_m, ec_s = ms(
            ece
        )

        th_m, th_s = ms(
            thresholds
        )

        da_m, da_s = ms(
            delta_auc
        )

        dp_m, dp_s = ms(
            delta_ap
        )

        rows.append({
            "source":
                src,

            "target":
                tgt,

            "condition":
                condition,

            "auc_mean":
                auc_m,

            "auc_sd":
                auc_s,

            "ap_mean":
                ap_m,

            "ap_sd":
                ap_s,

            "f1_fixed_0p5_mean":
                ff_m,

            "f1_fixed_0p5_sd":
                ff_s,

            "f1_val_threshold_mean":
                fv_m,

            "f1_val_threshold_sd":
                fv_s,

            "brier_mean":
                br_m,

            "brier_sd":
                br_s,

            "ece10_mean":
                ec_m,

            "ece10_sd":
                ec_s,

            "val_threshold_mean":
                th_m,

            "val_threshold_sd":
                th_s,

            "paired_delta_auc_mean":
                da_m,

            "paired_delta_auc_sd":
                da_s,

            "paired_delta_ap_mean":
                dp_m,

            "paired_delta_ap_sd":
                dp_s,
        })


with (
    OUT
    / "fewshot_v4_pair_condition_summary.csv"
).open(
    "w",
    newline="",
) as f:

    w = csv.DictWriter(
        f,
        fieldnames=list(
            rows[0].keys()
        ),
    )

    w.writeheader()
    w.writerows(rows)


# ============================================================
# Print compact pair tables
# ============================================================

for src in ZONES:

    for tgt in ZONES:

        if src == tgt:
            continue

        print(
            "\n"
            + "=" * 122
        )

        print(
            f"{src} -> {tgt}"
        )

        print(
            "=" * 122
        )

        print(
            f"{'Condition':12s} "
            f"{'AUC':>17s} "
            f"{'ΔAUC':>17s} "
            f"{'AP':>17s} "
            f"{'ΔAP':>17s} "
            f"{'F1@.5':>17s} "
            f"{'F1@valT':>17s}"
        )

        rr = [
            x
            for x in rows
            if (
                x["source"] == src
                and
                x["target"] == tgt
            )
        ]

        for x in rr:

            print(
                f"{x['condition']:12s} "
                f"{x['auc_mean']:.4f}±{x['auc_sd']:.4f} "
                f"{x['paired_delta_auc_mean']:+.4f}±{x['paired_delta_auc_sd']:.4f} "
                f"{x['ap_mean']:.4f}±{x['ap_sd']:.4f} "
                f"{x['paired_delta_ap_mean']:+.4f}±{x['paired_delta_ap_sd']:.4f} "
                f"{x['f1_fixed_0p5_mean']:.4f}±{x['f1_fixed_0p5_sd']:.4f} "
                f"{x['f1_val_threshold_mean']:.4f}±{x['f1_val_threshold_sd']:.4f}"
            )


# ============================================================
# Aggregate paired changes across the 12 transfer directions
#
# Each pair contributes equally.
# AUC is suitable for this broad aggregate.
# AP is saved but should be interpreted within target because
# test prevalence differs between zones.
# ============================================================

print(
    "\n"
    + "=" * 122
)

print(
    "AGGREGATE ADAPTATION EFFECT ACROSS 12 DIRECTED PAIRS"
)

print(
    "=" * 122
)

print(
    f"{'Condition':12s} "
    f"{'Mean ΔAUC':>13s} "
    f"{'Median ΔAUC':>15s} "
    f"{'Pairs +AUC':>12s} "
    f"{'Mean AUC':>13s}"
)

aggregate_rows = []

for condition in CONDITIONS:

    cr = [
        x
        for x in rows
        if x[
            "condition"
        ] == condition
    ]

    pair_delta = np.asarray(
        [
            x[
                "paired_delta_auc_mean"
            ]
            for x in cr
        ],
        dtype=float,
    )

    pair_auc = np.asarray(
        [
            x["auc_mean"]
            for x in cr
        ],
        dtype=float,
    )

    aggregate_rows.append({
        "condition":
            condition,

        "mean_pair_delta_auc":
            float(
                pair_delta.mean()
            ),

        "median_pair_delta_auc":
            float(
                np.median(
                    pair_delta
                )
            ),

        "improved_pairs":
            int(
                (
                    pair_delta > 0
                ).sum()
            ),

        "total_pairs":
            int(
                len(
                    pair_delta
                )
            ),

        "mean_pair_auc":
            float(
                pair_auc.mean()
            ),

        "sd_pair_auc":
            float(
                pair_auc.std(
                    ddof=1
                )
            ),
    })

    print(
        f"{condition:12s} "
        f"{pair_delta.mean():+13.4f} "
        f"{np.median(pair_delta):+15.4f} "
        f"{int((pair_delta>0).sum()):>5d}/{len(pair_delta):<6d} "
        f"{pair_auc.mean():13.4f}"
    )


with (
    OUT
    / "fewshot_v4_aggregate_ladder.csv"
).open(
    "w",
    newline="",
) as f:

    w = csv.DictWriter(
        f,
        fieldnames=list(
            aggregate_rows[0].keys()
        ),
    )

    w.writeheader()
    w.writerows(
        aggregate_rows
    )


# ============================================================
# Hard-transfer subset
#
# Defined a priori from frozen V4 zero-shot outcome:
# mean zero-shot AUC < 0.80.
#
# We report this subset descriptively rather than selecting
# a "winning" condition.
# ============================================================

hard_pairs = []

for src in ZONES:

    for tgt in ZONES:

        if src == tgt:
            continue

        z = next(
            x
            for x in rows
            if (
                x["source"] == src
                and
                x["target"] == tgt
                and
                x["condition"]
                == "zeroshot"
            )
        )

        if (
            z["auc_mean"]
            < 0.80
        ):
            hard_pairs.append(
                (
                    src,
                    tgt,
                )
            )


print(
    "\n"
    + "=" * 122
)

print(
    "LOWER-ZERO-SHOT TRANSFER DIRECTIONS "
    "(frozen zero-shot mean AUC < 0.80)"
)

print(
    "=" * 122
)

print(
    ", ".join(
        f"{s}->{t}"
        for s, t
        in hard_pairs
    )
)

print()

print(
    f"{'Condition':12s} "
    f"{'Mean AUC':>13s} "
    f"{'Mean ΔAUC':>13s} "
    f"{'Pairs +AUC':>12s}"
)

hard_rows = []

for condition in CONDITIONS:

    cr = [
        x
        for x in rows
        if (
            x[
                "condition"
            ] == condition
            and
            (
                x["source"],
                x["target"],
            )
            in hard_pairs
        )
    ]

    auc = np.asarray(
        [
            x["auc_mean"]
            for x in cr
        ]
    )

    delta = np.asarray(
        [
            x[
                "paired_delta_auc_mean"
            ]
            for x in cr
        ]
    )

    hard_rows.append({
        "condition":
            condition,

        "mean_auc":
            float(
                auc.mean()
            ),

        "mean_delta_auc":
            float(
                delta.mean()
            ),

        "improved_pairs":
            int(
                (
                    delta > 0
                ).sum()
            ),

        "total_pairs":
            int(
                len(delta)
            ),
    })

    print(
        f"{condition:12s} "
        f"{auc.mean():13.4f} "
        f"{delta.mean():+13.4f} "
        f"{int((delta>0).sum()):>5d}/{len(delta):<6d}"
    )


with (
    OUT
    / "fewshot_v4_hard_transfer_ladder.csv"
).open(
    "w",
    newline="",
) as f:

    w = csv.DictWriter(
        f,
        fieldnames=list(
            hard_rows[0].keys()
        ),
    )

    w.writeheader()
    w.writerows(
        hard_rows
    )


# ============================================================
# Head vs full paired comparison at each N
# ============================================================

print(
    "\n"
    + "=" * 122
)

print(
    "HEAD-ONLY VS FULL FINE-TUNING — AUC"
)

print(
    "=" * 122
)

print(
    f"{'Shots':>7s} "
    f"{'Head AUC':>13s} "
    f"{'Full AUC':>13s} "
    f"{'Full-Head':>13s} "
    f"{'Full better':>13s}"
)

head_full_rows = []

for n in SHOTS:

    h = {
        (
            x["source"],
            x["target"],
        ): x
        for x in rows
        if x[
            "condition"
        ] == f"head_{n}"
    }

    f = {
        (
            x["source"],
            x["target"],
        ): x
        for x in rows
        if x[
            "condition"
        ] == f"full_{n}"
    }

    keys = sorted(
        h.keys()
    )

    hd = np.asarray(
        [
            h[k][
                "auc_mean"
            ]
            for k in keys
        ]
    )

    fd = np.asarray(
        [
            f[k][
                "auc_mean"
            ]
            for k in keys
        ]
    )

    diff = fd - hd

    head_full_rows.append({
        "shots":
            n,

        "head_mean_auc":
            float(
                hd.mean()
            ),

        "full_mean_auc":
            float(
                fd.mean()
            ),

        "mean_full_minus_head_auc":
            float(
                diff.mean()
            ),

        "full_better_pairs":
            int(
                (
                    diff > 0
                ).sum()
            ),

        "total_pairs":
            int(
                len(diff)
            ),
    })

    print(
        f"{n:7d} "
        f"{hd.mean():13.4f} "
        f"{fd.mean():13.4f} "
        f"{diff.mean():+13.4f} "
        f"{int((diff>0).sum()):>5d}/{len(diff):<6d}"
    )


with (
    OUT
    / "fewshot_v4_head_vs_full.csv"
).open(
    "w",
    newline="",
) as f:

    w = csv.DictWriter(
        f,
        fieldnames=list(
            head_full_rows[0].keys()
        ),
    )

    w.writeheader()
    w.writerows(
        head_full_rows
    )


# ============================================================
# Save concise JSON
# ============================================================

summary = {
    "pairs":
        12,

    "seeds_per_pair":
        5,

    "shots":
        SHOTS,

    "conditions":
        CONDITIONS,

    "hard_pairs_zero_shot_auc_lt_0p80":
        [
            f"{s}->{t}"
            for s, t
            in hard_pairs
        ],

    "notes": {
        "f1_fixed":
            (
                "Test F1 at fixed probability threshold 0.5."
            ),

        "f1_val_threshold":
            (
                "Test F1 after threshold selection on the "
                "full target validation split; validation-assisted."
            ),

        "normalization":
            (
                "Frozen SOURCE-TRAIN normalization used unchanged "
                "for target train/validation/test."
            ),

        "test_usage":
            (
                "Target test split used only for final evaluation."
            ),
    },
}

with (
    OUT
    / "fewshot_v4_summary.json"
).open(
    "w"
) as f:

    json.dump(
        summary,
        f,
        indent=2,
    )


print(
    "\nSaved:"
)

for p in [
    OUT
    / "fewshot_v4_pair_condition_summary.csv",

    OUT
    / "fewshot_v4_aggregate_ladder.csv",

    OUT
    / "fewshot_v4_hard_transfer_ladder.csv",

    OUT
    / "fewshot_v4_head_vs_full.csv",

    OUT
    / "fewshot_v4_summary.json",
]:

    print(
        " ",
        p
    )
