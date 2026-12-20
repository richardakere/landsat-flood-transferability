#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.patches import Rectangle, Patch
import rasterio
from rasterio.enums import Resampling

import train_static_transfer_v4 as base


# ============================================================
# PATHS
# ============================================================

ROOT = Path("/data/workzone/akere/Project")

LABELS = ROOT / "labels_v4"

OUT = ROOT / "figures_v4"
OUT.mkdir(parents=True, exist_ok=True)

PNG = OUT / "Fig2_Spatial_Partitions_V4.png"
PDF = OUT / "Fig2_Spatial_Partitions_V4.pdf"
SVG = OUT / "Fig2_Spatial_Partitions_V4.svg"


# ============================================================
# CONFIG
# ============================================================

ZONES = [
    "Kogi",
    "Anambra",
    "Sokoto",
    "Borno",
]

PANEL_LETTERS = [
    "A",
    "B",
    "C",
    "D",
]

# restrained journal palette
SPLIT_COLORS = {
    "train": "#D9D9D9",
    "val":   "#F3C969",
    "test":  "#D97973",
}

FLOOD_COLOR = (
    0.00,
    0.62,
    0.78,
    0.72,
)

GUARD_PX = 16

MAX_DISPLAY = 1100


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

    "font.size": 8.0,

    "axes.linewidth": 0.65,

    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,

    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


# ============================================================
# DISCOVER STATIC LABEL
# ============================================================

def find_static_label(zone):

    candidates = []

    for ext in [
        "*.tif",
        "*.tiff",
    ]:

        for path in LABELS.rglob(ext):

            name = str(path).lower()

            if zone.lower() not in name:
                continue

            if any(
                token in name
                for token in [
                    "pre2012",
                    "post2012",
                    "pre_2012",
                    "post_2012",
                ]
            ):
                continue

            candidates.append(
                path
            )


    if not candidates:

        raise FileNotFoundError(
            f"No static label found for {zone}"
        )


    candidates.sort(
        key=lambda p: (
            len(str(p)),
            str(p),
        )
    )


    return candidates[0]


# ============================================================
# LOAD LABEL FOR DISPLAY
# ============================================================

def load_display_label(
    label_path,
):

    with rasterio.open(
        label_path
    ) as ds:

        width = ds.width
        height = ds.height

        scale = max(
            width / MAX_DISPLAY,
            height / MAX_DISPLAY,
            1,
        )

        out_w = max(
            1,
            int(
                width / scale
            ),
        )

        out_h = max(
            1,
            int(
                height / scale
            ),
        )


        arr = ds.read(
            1,

            out_shape=(
                out_h,
                out_w,
            ),

            resampling=(
                Resampling.nearest
            ),
        )


        flood = (
            (arr > 0)
            & (arr < 255)
            & np.isfinite(arr)
        )


        return {
            "flood": flood,
            "width": width,
            "height": height,
            "out_w": out_w,
            "out_h": out_h,
            "crs": str(ds.crs),
        }


# ============================================================
# GET BLOCK -> SPLIT ASSIGNMENT
# ============================================================

def get_split_info(zone):

    split_rows = {}

    for split in [
        "train",
        "val",
        "test",
    ]:

        rows = (
            base.load_rows(
                zone,
                split,
            )
        )

        split_rows[
            split
        ] = rows


    block_to_split = {}

    counts = {}


    for split, rows in (
        split_rows.items()
    ):

        blocks = sorted(
            set(
                int(r["block"])
                for r in rows
            )
        )


        for block in blocks:

            if (
                block in block_to_split
                and
                block_to_split[block]
                != split
            ):

                raise RuntimeError(
                    f"{zone}: block {block} "
                    "appears in more than one split."
                )


            block_to_split[
                block
            ] = split


        n = len(
            rows
        )

        pos = int(
            sum(
                int(r["label"])
                for r in rows
            )
        )


        counts[
            split
        ] = {
            "n": n,
            "pos": pos,
            "neg": n - pos,
        }


    if len(
        block_to_split
    ) != 16:

        raise RuntimeError(
            f"{zone}: expected 16 assigned blocks, "
            f"found {len(block_to_split)}."
        )


    return (
        block_to_split,
        counts,
    )


# ============================================================
# MAP BLOCK GEOMETRY
# ============================================================

def block_bounds(
    block,
    width,
    height,
):

    # Block convention assumed row-major:
    # 0  1  2  3
    # 4  5  6  7
    # ...
    #
    # load_rows/block IDs from the V4 pipeline
    # determine split membership.

    br = (
        block // 4
    )

    bc = (
        block % 4
    )


    x0 = (
        bc
        * width
        / 4.0
    )

    x1 = (
        (bc + 1)
        * width
        / 4.0
    )


    y0 = (
        br
        * height
        / 4.0
    )

    y1 = (
        (br + 1)
        * height
        / 4.0
    )


    return (
        x0,
        y0,
        x1,
        y1,
    )


# ============================================================
# DRAW ONE ZONE
# ============================================================

def draw_zone(
    ax,
    zone,
    panel_letter,
):

    label_path = (
        find_static_label(
            zone
        )
    )


    info = (
        load_display_label(
            label_path
        )
    )


    (
        block_to_split,
        counts,
    ) = (
        get_split_info(
            zone
        )
    )


    width = (
        info["width"]
    )

    height = (
        info["height"]
    )


    # --------------------------------------------------------
    # Clean background
    # --------------------------------------------------------

    ax.set_facecolor(
        "#F7F7F7"
    )


    # --------------------------------------------------------
    # Split blocks
    # --------------------------------------------------------

    for block in range(16):

        split = (
            block_to_split[
                block
            ]
        )


        (
            x0,
            y0,
            x1,
            y1,
        ) = block_bounds(
            block,
            width,
            height,
        )


        rect = Rectangle(
            (
                x0,
                y0,
            ),

            x1 - x0,
            y1 - y0,

            facecolor=(
                SPLIT_COLORS[
                    split
                ]
            ),

            edgecolor="white",

            linewidth=1.1,

            alpha=0.34,

            zorder=1,
        )


        ax.add_patch(
            rect
        )


    # --------------------------------------------------------
    # GFD event-union flood label
    # --------------------------------------------------------

    flood = (
        info["flood"]
    )


    rgba = np.zeros(
        (
            flood.shape[0],
            flood.shape[1],
            4,
        ),

        dtype=float,
    )


    rgba[
        ...,
        0
    ] = FLOOD_COLOR[0]

    rgba[
        ...,
        1
    ] = FLOOD_COLOR[1]

    rgba[
        ...,
        2
    ] = FLOOD_COLOR[2]

    rgba[
        ...,
        3
    ] = (
        flood.astype(
            float
        )
        * FLOOD_COLOR[3]
    )


    ax.imshow(
        rgba,

        extent=[
            0,
            width,
            height,
            0,
        ],

        interpolation="nearest",

        zorder=2,
    )


    # --------------------------------------------------------
    # 16-pixel guard bands
    # --------------------------------------------------------

    half_guard = (
        GUARD_PX / 2.0
    )


    for k in [
        1,
        2,
        3,
    ]:

        x = (
            k
            * width
            / 4.0
        )

        ax.axvspan(
            x - half_guard,
            x + half_guard,

            color="white",

            alpha=0.96,

            linewidth=0,

            zorder=3,
        )


        y = (
            k
            * height
            / 4.0
        )

        ax.axhspan(
            y - half_guard,
            y + half_guard,

            color="white",

            alpha=0.96,

            linewidth=0,

            zorder=3,
        )


    # re-draw thin block lines after guard
    for k in [
        0,
        1,
        2,
        3,
        4,
    ]:

        x = (
            k
            * width
            / 4.0
        )

        ax.plot(
            [
                x,
                x,
            ],

            [
                0,
                height,
            ],

            color="#BEBEBE",

            linewidth=0.45,

            zorder=4,
        )


        y = (
            k
            * height
            / 4.0
        )

        ax.plot(
            [
                0,
                width,
            ],

            [
                y,
                y,
            ],

            color="#BEBEBE",

            linewidth=0.45,

            zorder=4,
        )


    # --------------------------------------------------------
    # Block IDs
    # --------------------------------------------------------

    for block in range(16):

        (
            x0,
            y0,
            x1,
            y1,
        ) = block_bounds(
            block,
            width,
            height,
        )


        ax.text(
            (
                x0 + x1
            ) / 2,

            (
                y0 + y1
            ) / 2,

            str(
                block + 1
            ),

            fontsize=5.2,

            color="#555555",

            alpha=0.72,

            ha="center",

            va="center",

            zorder=5,
        )


    # --------------------------------------------------------
    # Zone label
    # --------------------------------------------------------

    ax.text(
        0.025,
        0.975,

        zone,

        transform=ax.transAxes,

        ha="left",

        va="top",

        fontsize=9.2,

        fontweight="bold",

        color="#111111",

        bbox=dict(
            boxstyle="square,pad=0.16",

            facecolor="white",

            edgecolor="#CCCCCC",

            linewidth=0.45,

            alpha=0.95,
        ),

        zorder=10,
    )


    # --------------------------------------------------------
    # Panel letter
    # --------------------------------------------------------

    ax.text(
        -0.045,
        1.025,

        panel_letter,

        transform=ax.transAxes,

        fontsize=11.5,

        fontweight="bold",

        ha="left",

        va="bottom",

        color="black",
    )


    # --------------------------------------------------------
    # North arrow
    # --------------------------------------------------------

    ax.annotate(
        "",

        xy=(
            0.950,
            0.930,
        ),

        xytext=(
            0.950,
            0.845,
        ),

        xycoords="axes fraction",

        arrowprops=dict(
            arrowstyle="-|>",

            color="#333333",

            linewidth=0.75,

            mutation_scale=10,
        ),
    )


    ax.text(
        0.950,
        0.945,

        "N",

        transform=ax.transAxes,

        fontsize=6.7,

        fontweight="bold",

        ha="center",

        va="bottom",
    )


    # --------------------------------------------------------
    # Tiny split count bar chart
    # styled like reference-paper map insets
    # --------------------------------------------------------

    inset = ax.inset_axes(
        [
            0.040,
            0.045,
            0.375,
            0.225,
        ],

        zorder=20,
    )


    splits = [
        "train",
        "val",
        "test",
    ]


    values = np.array(
        [
            counts[s]["n"]
            for s in splits
        ],

        dtype=float,
    )


    ypos = np.arange(
        len(splits)
    )


    inset.barh(
        ypos,

        values,

        color=[
            SPLIT_COLORS[
                s
            ]
            for s in splits
        ],

        edgecolor="#777777",

        linewidth=0.35,

        height=0.62,
    )


    inset.set_yticks(
        ypos
    )


    inset.set_yticklabels(
        [
            "Train",
            "Val.",
            "Test",
        ],

        fontsize=5.2,
    )


    inset.invert_yaxis()


    inset.set_xticks([])


    maxv = max(
        values.max(),
        1,
    )


    inset.set_xlim(
        0,
        maxv * 1.28,
    )


    for yy, split, val in zip(
        ypos,
        splits,
        values,
    ):

        pos = (
            counts[
                split
            ][
                "pos"
            ]
        )


        inset.text(
            val + (
                maxv
                * 0.025
            ),

            yy,

            f"{int(val):,}",

            fontsize=4.9,

            ha="left",

            va="center",

            color="#333333",
        )


    inset.text(
        0.00,
        1.08,

        "Sampled patches",

        transform=inset.transAxes,

        fontsize=5.3,

        fontweight="bold",

        ha="left",

        va="bottom",
    )


    inset.set_facecolor(
        (1, 1, 1, 0.86)
    )


    for spine in (
        inset.spines.values()
    ):

        spine.set_visible(
            False
        )


    inset.tick_params(
        axis="y",

        length=0,

        pad=1.5,
    )


    # --------------------------------------------------------
    # Axes
    # --------------------------------------------------------

    ax.set_xlim(
        0,
        width,
    )

    ax.set_ylim(
        height,
        0,
    )


    ax.set_xticks([])
    ax.set_yticks([])


    for spine in (
        ax.spines.values()
    ):

        spine.set_visible(
            True
        )

        spine.set_color(
            "#555555"
        )

        spine.set_linewidth(
            0.65
        )


    print()
    print(
        f"{zone}:"
    )

    print(
        "  label:",
        label_path.name,
    )

    print(
        "  raster:",
        f"{width} x {height}",
    )

    for split in [
        "train",
        "val",
        "test",
    ]:

        print(
            f"  {split:5s}: "
            f"n={counts[split]['n']:,}, "
            f"pos={counts[split]['pos']:,}"
        )


# ============================================================
# FIGURE
# ============================================================

fig, axes = plt.subplots(
    2,
    2,

    figsize=(
        7.35,
        6.30,
    ),

    facecolor="white",
)


for ax, zone, letter in zip(
    axes.flat,
    ZONES,
    PANEL_LETTERS,
):

    draw_zone(
        ax,
        zone,
        letter,
    )


# ============================================================
# SHARED LEGEND
# ============================================================

legend_items = [
    Patch(
        facecolor=(
            SPLIT_COLORS[
                "train"
            ]
        ),

        edgecolor="#777777",

        linewidth=0.4,

        label="Training blocks",
    ),

    Patch(
        facecolor=(
            SPLIT_COLORS[
                "val"
            ]
        ),

        edgecolor="#777777",

        linewidth=0.4,

        label="Validation blocks",
    ),

    Patch(
        facecolor=(
            SPLIT_COLORS[
                "test"
            ]
        ),

        edgecolor="#777777",

        linewidth=0.4,

        label="Test blocks",
    ),

    Patch(
        facecolor=(
            FLOOD_COLOR
        ),

        edgecolor="none",

        label="GFD event-union extent",
    ),
]


fig.legend(
    handles=legend_items,

    loc="lower center",

    bbox_to_anchor=(
        0.5,
        0.008,
    ),

    ncol=4,

    frameon=False,

    fontsize=6.6,

    handlelength=1.25,

    columnspacing=1.4,
)


fig.subplots_adjust(
    left=0.035,

    right=0.985,

    top=0.975,

    bottom=0.080,

    wspace=0.080,

    hspace=0.100,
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
print("=" * 80)
print("FIGURE 2 COMPLETE")
print("=" * 80)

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
