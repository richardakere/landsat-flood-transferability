#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import (
    spearmanr,
    rankdata,
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path("/data/workzone/akere/Project")

OUT = ROOT / "figures_v4"
OUT.mkdir(parents=True, exist_ok=True)

PNG = OUT / "Fig6_IOM_External_Validation_REFERENCE.png"
PDF = OUT / "Fig6_IOM_External_Validation_REFERENCE.pdf"
SVG = OUT / "Fig6_IOM_External_Validation_REFERENCE.svg"


# ============================================================
# FIND THE AUDITED CSV BY EXACT SCHEMA
# ============================================================

search_roots = [
    ROOT / "frozen_results_v4",
    ROOT / "results_external_impact_v4",
]

required = {
    "zone",
    "lga",
    "affected",
    "pop_lga_total",
    "exp_ensemble",
    "exp_gt05_ensemble",
    "include_primary",
}

CSV = None

for root in search_roots:

    if not root.exists():
        continue

    for p in sorted(root.rglob("*.csv")):

        try:
            cols = set(
                pd.read_csv(
                    p,
                    nrows=1,
                ).columns
            )
        except Exception:
            continue

        if required.issubset(cols):

            CSV = p
            break

    if CSV is not None:
        break


if CSV is None:

    raise FileNotFoundError(
        "Could not find CSV containing exact audited "
        "external-impact schema."
    )


print("=" * 88)
print("FIGURE 6 — IOM EXTERNAL VALIDATION")
print("=" * 88)

print(
    "Using:",
    CSV,
)


# ============================================================
# READ DATA
# ============================================================

df = pd.read_csv(
    CSV
)


# Handle boolean/string forms safely.
def as_bool(x):

    if isinstance(
        x,
        bool,
    ):
        return x

    return str(x).strip().lower() in {
        "true",
        "1",
        "yes",
        "y",
    }


df["include_primary"] = (
    df["include_primary"]
    .map(as_bool)
)


# Use ONLY the audited primary rows.
df = df[
    df["include_primary"]
].copy()


for c in [
    "affected",
    "pop_lga_total",
    "exp_ensemble",
    "exp_gt05_ensemble",
]:

    df[c] = pd.to_numeric(
        df[c],
        errors="coerce",
    )


df = df.dropna(
    subset=[
        "zone",
        "lga",
        "affected",
        "pop_lga_total",
        "exp_ensemble",
        "exp_gt05_ensemble",
    ]
)


ZONES = [
    "Kogi",
    "Anambra",
    "Borno",
]


df = df[
    df["zone"].isin(
        ZONES
    )
].copy()


print()
print("Primary retained rows:")

for zone in ZONES:

    print(
        f"  {zone:8s}:",
        (
            df["zone"]
            == zone
        ).sum(),
    )

print(
    "  TOTAL   :",
    len(df),
)


# ============================================================
# ASSOCIATION FUNCTIONS
# ============================================================

def rho(
    frame,
    xcol,
):

    z = frame[
        [
            xcol,
            "affected",
        ]
    ].dropna()

    if len(z) < 3:

        return np.nan

    return float(
        spearmanr(
            z[xcol],
            z["affected"],
        ).statistic
    )


def pooled_within_zone_rho(
    frame,
    xcol,
):

    all_x = []
    all_y = []

    for zone in ZONES:

        z = frame[
            frame["zone"]
            == zone
        ][
            [
                xcol,
                "affected",
            ]
        ].dropna()


        if len(z) < 2:
            continue


        all_x.extend(
            rankdata(
                z[xcol].to_numpy(
                    dtype=float
                )
            )
        )


        all_y.extend(
            rankdata(
                z["affected"].to_numpy(
                    dtype=float
                )
            )
        )


    return float(
        spearmanr(
            all_x,
            all_y,
        ).statistic
    )


def permutation_p(
    frame,
    xcol,
    n_perm=10000,
    seed=2026,
):

    observed = (
        pooled_within_zone_rho(
            frame,
            xcol,
        )
    )


    blocks = []

    for zone in ZONES:

        z = frame[
            frame["zone"]
            == zone
        ][
            [
                xcol,
                "affected",
            ]
        ].dropna()


        xr = rankdata(
            z[xcol].to_numpy(
                dtype=float
            )
        )


        yr = rankdata(
            z["affected"].to_numpy(
                dtype=float
            )
        )


        blocks.append(
            (
                xr,
                yr,
            )
        )


    rng = np.random.default_rng(
        seed
    )


    extreme = 0


    for _ in range(
        n_perm
    ):

        px = []
        py = []

        for xr, yr in blocks:

            px.extend(
                xr
            )

            py.extend(
                rng.permutation(
                    yr
                )
            )


        rr = float(
            spearmanr(
                px,
                py,
            ).statistic
        )


        if (
            abs(rr)
            >= abs(observed)
        ):

            extreme += 1


    p = (
        extreme + 1
    ) / (
        n_perm + 1
    )


    return (
        observed,
        p,
    )


# ============================================================
# COMPUTE ALL ASSOCIATIONS
# ============================================================

ESTIMANDS = [
    (
        "Total population",
        "pop_lga_total",
    ),

    (
        "Population × S",
        "exp_ensemble",
    ),

    (
        "Population in S ≥ 0.5",
        "exp_gt05_ensemble",
    ),
]


RESULTS = {}


for label, col in ESTIMANDS:

    RESULTS[
        label
    ] = {}


    for zone in ZONES:

        RESULTS[
            label
        ][
            zone
        ] = rho(
            df[
                df["zone"]
                == zone
            ],
            col,
        )


    (
        pooled_r,
        pooled_p,
    ) = permutation_p(
        df,
        col,
    )


    RESULTS[
        label
    ][
        "Pooled"
    ] = pooled_r

    RESULTS[
        label
    ][
        "p"
    ] = pooled_p


print()
print("=" * 88)
print("ASSOCIATION AUDIT")
print("=" * 88)


for label, _ in ESTIMANDS:

    r = RESULTS[
        label
    ]

    print(
        f"{label:24s} | "
        f"Kogi={r['Kogi']:+.3f} | "
        f"Anambra={r['Anambra']:+.3f} | "
        f"Borno={r['Borno']:+.3f} | "
        f"Pooled={r['Pooled']:+.3f} | "
        f"p={r['p']:.4f}"
    )


# ============================================================
# STYLE
# ============================================================

plt.rcParams.update({
    "font.family": "sans-serif",

    "font.sans-serif": [
        "Arial",
        "Liberation Sans",
        "DejaVu Sans",
    ],

    "font.size": 7.5,

    "axes.linewidth": 0.55,

    "xtick.major.width": 0.45,
    "ytick.major.width": 0.45,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,

    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


COLORS = {
    "Kogi": "#4F81BD",
    "Anambra": "#73B66B",
    "Borno": "#D95F5F",
    "Pooled": "#222222",
}

GRID = "#DDDDDD"


# ============================================================
# FIGURE
# ============================================================

fig = plt.figure(
    figsize=(
        7.35,
        5.35,
    ),

    facecolor="white",
)


gs = fig.add_gridspec(
    2,
    3,

    height_ratios=[
        1.00,
        0.56,
    ],

    left=0.075,
    right=0.985,

    top=0.955,
    bottom=0.125,

    wspace=0.26,
    hspace=0.38,
)


# ============================================================
# A–C: PRIMARY SCATTERS
#
# Use population in S >= 0.5 because it is the
# threshold-based exposure estimand.
# ============================================================

XCOL = "exp_gt05_ensemble"

letters = [
    "A",
    "B",
    "C",
]


for i, (
    zone,
    letter,
) in enumerate(
    zip(
        ZONES,
        letters,
    )
):

    ax = fig.add_subplot(
        gs[
            0,
            i,
        ]
    )


    z = df[
        df["zone"]
        == zone
    ].copy()


    xraw = z[
        XCOL
    ].to_numpy(
        dtype=float
    )

    yraw = z[
        "affected"
    ].to_numpy(
        dtype=float
    )


    # Log only for visualization.
    x = np.log10(
        1.0
        + np.maximum(
            xraw,
            0,
        )
    )


    y = np.log10(
        1.0
        + np.maximum(
            yraw,
            0,
        )
    )


    ax.scatter(
        x,
        y,

        s=34,

        color=COLORS[
            zone
        ],

        edgecolor="white",

        linewidth=0.55,

        alpha=0.90,

        zorder=3,
    )


    # LGA labels
    for xx, yy, name in zip(
        x,
        y,
        z["lga"].astype(str),
    ):

        ax.annotate(
            name,

            (
                xx,
                yy,
            ),

            xytext=(
                3,
                2,
            ),

            textcoords=(
                "offset points"
            ),

            fontsize=4.5,

            color="#444444",

            alpha=0.90,
        )


    rr = rho(
        z,
        XCOL,
    )


    ax.text(
        0.04,
        0.96,

        (
            f"{zone}\n"
            f"ρ = {rr:+.2f}, "
            f"n = {len(z)}"
        ),

        transform=ax.transAxes,

        ha="left",
        va="top",

        fontsize=6.5,

        bbox=dict(
            boxstyle="square,pad=0.18",

            facecolor="white",

            edgecolor="none",

            alpha=0.82,
        ),
    )


    ax.text(
        -0.13,
        1.05,

        letter,

        transform=ax.transAxes,

        fontsize=10.0,

        ha="left",
        va="top",
    )


    ax.grid(
        color=GRID,

        linewidth=0.40,

        linestyle="--",

        zorder=0,
    )


    ax.spines[
        "top"
    ].set_visible(
        False
    )

    ax.spines[
        "right"
    ].set_visible(
        False
    )


    ax.tick_params(
        labelsize=5.1,
    )


    ax.set_xlabel(
        "log10(1 + population in S ≥ 0.5)",

        fontsize=5.4,
    )


    if i == 0:

        ax.set_ylabel(
            "log10(1 + IOM affected persons)",

            fontsize=5.5,
        )


# ============================================================
# D: ALL ESTIMANDS
# ============================================================

ax = fig.add_subplot(
    gs[
        1,
        :,
    ]
)


xpos = np.arange(
    len(
        ESTIMANDS
    ),
    dtype=float,
)


series = [
    "Kogi",
    "Anambra",
    "Borno",
    "Pooled",
]


offsets = [
    -0.24,
    -0.08,
    +0.08,
    +0.24,
]


for series_name, offset in zip(
    series,
    offsets,
):

    vals = np.asarray(
        [
            RESULTS[
                label
            ][
                series_name
            ]

            for label, _
            in ESTIMANDS
        ],
        dtype=float,
    )


    if series_name == "Pooled":

        ax.scatter(
            xpos + offset,

            vals,

            marker="D",

            s=32,

            facecolor="white",

            edgecolor="#222222",

            linewidth=0.85,

            label="Pooled",

            zorder=4,
        )

    else:

        ax.scatter(
            xpos + offset,

            vals,

            s=27,

            color=COLORS[
                series_name
            ],

            edgecolor="white",

            linewidth=0.40,

            label=series_name,

            zorder=3,
        )


ax.axhline(
    0,

    color="#777777",

    linewidth=0.50,

    linestyle="--",
)


ax.set_ylim(
    -1.0,
    1.0,
)


ax.set_yticks(
    [
        -1.0,
        -0.5,
        0,
        0.5,
        1.0,
    ]
)


ax.set_ylabel(
    "Spearman ρ",

    fontsize=6.2,
)


ax.set_xticks(
    xpos
)


ax.set_xticklabels(
    [
        "Total\npopulation",
        "Population\n× S",
        "Population\nin S ≥ 0.5",
    ],

    fontsize=6.0,
)


ax.grid(
    axis="y",

    color=GRID,

    linewidth=0.40,

    linestyle="--",
)


ax.spines[
    "top"
].set_visible(
    False
)


ax.spines[
    "right"
].set_visible(
    False
)


ax.text(
    -0.035,
    1.08,

    "D",

    transform=ax.transAxes,

    fontsize=10.0,

    ha="left",
    va="top",
)


# pooled permutation p-values
for i, (
    label,
    _,
) in enumerate(
    ESTIMANDS
):

    p = RESULTS[
        label
    ][
        "p"
    ]


    if p < 0.001:

        txt = "p < 0.001"

    else:

        txt = (
            f"p = {p:.3f}"
        )


    ax.text(
        xpos[i],

        0.91,

        txt,

        fontsize=5.0,

        color="#555555",

        ha="center",

        va="top",
    )


ax.legend(
    loc="lower center",

    bbox_to_anchor=(
        0.5,
        -0.37,
    ),

    ncol=4,

    frameon=False,

    fontsize=5.8,

    handletextpad=0.35,

    columnspacing=1.3,
)


# ============================================================
# EXPORT
# ============================================================

fig.savefig(
    PNG,

    dpi=600,

    bbox_inches="tight",

    pad_inches=0.025,

    facecolor="white",
)


fig.savefig(
    PDF,

    bbox_inches="tight",

    pad_inches=0.025,

    facecolor="white",
)


fig.savefig(
    SVG,

    bbox_inches="tight",

    pad_inches=0.025,

    facecolor="white",
)


plt.close(
    fig
)


print()
print("=" * 88)
print("FIGURE 6 COMPLETE")
print("=" * 88)

print(
    "PNG:",
    PNG,
)

print(
    "PDF:",
    PDF,
)

print(
    "SVG:",
    SVG,
)
