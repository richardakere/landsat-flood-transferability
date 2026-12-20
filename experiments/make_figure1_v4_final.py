#!/usr/bin/env python3

from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

import geopandas as gpd
import rasterio

from rasterio.enums import Resampling
from rasterio.windows import Window
from rasterio.warp import transform as rio_transform
from rasterio.warp import reproject


# ============================================================
# PATHS
# ============================================================

ROOT = Path("/data/workzone/akere/Project")

DATA = ROOT / "data_v4_clean"
LABELS = ROOT / "labels_v4"

OUT = ROOT / "figures_v4"
ASSETS = OUT / "assets"

OUT.mkdir(parents=True, exist_ok=True)
ASSETS.mkdir(parents=True, exist_ok=True)

PNG = OUT / "Fig1_Study_Area_V4_FINAL.png"
PDF = OUT / "Fig1_Study_Area_V4_FINAL.pdf"
SVG = OUT / "Fig1_Study_Area_V4_FINAL.svg"


# ============================================================
# ZONES
# ============================================================

ZONES = {
    "Kogi": {
        "bbox": (6.0, 8.5, 6.5, 8.5),
        "color": "#D99A55",
    },

    "Anambra": {
        "bbox": (6.5, 7.8, 5.5, 6.8),
        "color": "#74BFA7",
    },

    "Sokoto": {
        "bbox": (4.5, 6.5, 12.0, 13.5),
        "color": "#8587C5",
    },

    "Borno": {
        "bbox": (12.5, 14.5, 10.5, 12.5),
        "color": "#D879AF",
    },
}

ORDER = [
    "Kogi",
    "Anambra",
    "Sokoto",
    "Borno",
]


# Final cleaned label locations
LABEL_POSITIONS = {
    "Kogi": (7.25, 8.48),
    "Anambra": (6.85, 6.05),
    "Sokoto": (5.45, 13.20),
    "Borno": (13.55, 12.60),
}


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

    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,

    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,

    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


# ============================================================
# VECTOR DATA
# ============================================================

WORLD = ASSETS / "naturalearth_admin0.geojson"
NGA1 = ASSETS / "gadm41_NGA_1.json"


if not WORLD.exists():

    print("Downloading Natural Earth country boundaries...")

    urlretrieve(
        "https://raw.githubusercontent.com/"
        "nvkelso/natural-earth-vector/master/"
        "geojson/ne_110m_admin_0_countries.geojson",
        WORLD,
    )


if not NGA1.exists():

    print("Downloading Nigeria ADM1 boundaries...")

    urlretrieve(
        "https://geodata.ucdavis.edu/"
        "gadm/gadm4.1/json/"
        "gadm41_NGA_1.json",
        NGA1,
    )


world = (
    gpd.read_file(WORLD)
    .to_crs(4326)
)

states = (
    gpd.read_file(NGA1)
    .to_crs(4326)
)


name_field = None

for candidate in [
    "ADMIN",
    "NAME",
    "NAME_EN",
    "SOVEREIGNT",
]:

    if candidate in world.columns:
        name_field = candidate
        break


if name_field is None:

    raise RuntimeError(
        "Could not identify country-name field."
    )


if "CONTINENT" in world.columns:

    africa = world[
        world["CONTINENT"]
        .astype(str)
        .str.lower()
        .eq("africa")
    ]

else:

    africa = world.cx[-20:55, -40:40]


nigeria = world[
    world[name_field]
    .astype(str)
    .str.lower()
    .str.contains("nigeria")
]


if nigeria.empty:

    raise RuntimeError(
        "Nigeria not found in Natural Earth."
    )


# ============================================================
# FILE DISCOVERY
# ============================================================

def find_year_rasters(
    zone,
    year=2024,
):

    matches = []

    for ext in [
        "*.tif",
        "*.tiff",
    ]:

        for p in DATA.rglob(ext):

            s = str(p).lower()

            if (
                zone.lower() in s
                and str(year) in s
            ):

                matches.append(p)

    matches = sorted(set(matches))

    if not matches:

        raise FileNotFoundError(
            f"No {year} V4 raster found for {zone}"
        )

    return matches


def find_static_label(zone):

    candidates = []

    for ext in [
        "*.tif",
        "*.tiff",
    ]:

        for p in LABELS.rglob(ext):

            s = str(p).lower()

            if zone.lower() not in s:
                continue

            if any(
                token in s
                for token in [
                    "pre2012",
                    "post2012",
                    "pre_2012",
                    "post_2012",
                ]
            ):
                continue

            candidates.append(p)

    if not candidates:

        raise FileNotFoundError(
            f"No static V4 label raster for {zone}"
        )

    candidates.sort(
        key=lambda p: (
            len(str(p)),
            str(p),
        )
    )

    return candidates[0]


# ============================================================
# REPRESENTATIVE FLOOD LOCATION
# ============================================================

def representative_positive_xy(
    label_path,
):

    with rasterio.open(label_path) as ds:

        scale = max(
            ds.width / 900,
            ds.height / 900,
            1,
        )

        out_w = max(
            1,
            int(ds.width / scale),
        )

        out_h = max(
            1,
            int(ds.height / scale),
        )

        arr = ds.read(
            1,

            out_shape=(
                out_h,
                out_w,
            ),

            resampling=Resampling.nearest,
        )


        positive = (
            (arr > 0)
            & (arr < 255)
            & np.isfinite(arr)
        )


        yy, xx = np.where(
            positive
        )


        if len(xx) == 0:

            raise RuntimeError(
                f"No flood-labelled pixels in {label_path}"
            )


        mx = np.median(xx)
        my = np.median(yy)

        dist = (
            (xx - mx) ** 2
            + (yy - my) ** 2
        )

        i = int(
            np.argmin(dist)
        )


        row_small = int(
            yy[i]
        )

        col_small = int(
            xx[i]
        )


        sx = (
            ds.width
            / out_w
        )

        sy = (
            ds.height
            / out_h
        )


        row_full = (
            row_small + 0.5
        ) * sy

        col_full = (
            col_small + 0.5
        ) * sx


        x, y = (
            ds.transform
            * (
                col_full,
                row_full,
            )
        )


        return (
            float(x),
            float(y),
            ds.crs,
        )


# ============================================================
# FIND 2024 TILE
# ============================================================

def containing_raster(
    paths,
    x,
    y,
    source_crs,
):

    for path in paths:

        with rasterio.open(path) as ds:

            xx = x
            yy = y


            if ds.crs != source_crs:

                tx, ty = rio_transform(
                    source_crs,
                    ds.crs,
                    [x],
                    [y],
                )

                xx = tx[0]
                yy = ty[0]


            b = ds.bounds


            if (
                b.left <= xx <= b.right
                and
                b.bottom <= yy <= b.top
            ):

                return (
                    path,
                    float(xx),
                    float(yy),
                )


    raise RuntimeError(
        "Representative flood location "
        "did not intersect a 2024 tile."
    )


# ============================================================
# RGB STRETCH
# ============================================================

def stretch_rgb(rgb):

    out = np.zeros_like(
        rgb,
        dtype=np.float32,
    )


    for b in range(3):

        band = rgb[b].astype(
            np.float32
        )


        invalid = (
            ~np.isfinite(band)
            | (band <= -9990)
        )


        valid = band[
            ~invalid
        ]


        if valid.size == 0:
            continue


        lo, hi = np.percentile(
            valid,
            [
                2,
                98,
            ],
        )


        if hi <= lo:

            hi = (
                lo
                + 1e-6
            )


        band = (
            band - lo
        ) / (
            hi - lo
        )


        band = np.clip(
            band,
            0,
            1,
        )


        band[
            invalid
        ] = 0


        out[b] = band


    return np.moveaxis(
        out,
        0,
        -1,
    )


# ============================================================
# LOAD SAMPLE
# ============================================================

def load_sample(
    zone,
    size=640,
):

    label_path = (
        find_static_label(
            zone
        )
    )


    (
        x,
        y,
        label_crs,
    ) = (
        representative_positive_xy(
            label_path
        )
    )


    imagery = (
        find_year_rasters(
            zone,
            2024,
        )
    )


    (
        image_path,
        ix,
        iy,
    ) = (
        containing_raster(
            imagery,
            x,
            y,
            label_crs,
        )
    )


    with rasterio.open(
        image_path
    ) as src:

        row, col = src.index(
            ix,
            iy,
        )


        half = (
            size // 2
        )


        col0 = max(
            0,
            min(
                src.width - size,
                col - half,
            ),
        )


        row0 = max(
            0,
            min(
                src.height - size,
                row - half,
            ),
        )


        window = Window(
            col0,
            row0,

            min(
                size,
                src.width,
            ),

            min(
                size,
                src.height,
            ),
        )


        # V4 bands:
        # 1 Blue
        # 2 Green
        # 3 Red
        #
        # RGB display:
        # 3, 2, 1

        rgb = src.read(
            [
                3,
                2,
                1,
            ],
            window=window,
            boundless=False,
        )


        rgb = stretch_rgb(
            rgb
        )


        dst_transform = (
            src.window_transform(
                window
            )
        )


        dst_shape = (
            rgb.shape[0],
            rgb.shape[1],
        )


        label = np.zeros(
            dst_shape,
            dtype=np.uint8,
        )


        with rasterio.open(
            label_path
        ) as lab:

            reproject(
                source=rasterio.band(
                    lab,
                    1,
                ),

                destination=label,

                src_transform=lab.transform,
                src_crs=lab.crs,

                dst_transform=dst_transform,
                dst_crs=src.crs,

                resampling=Resampling.nearest,

                dst_nodata=0,
            )


        flood = (
            (label > 0)
            & (label < 255)
        )


        pixel_m = abs(
            src.transform.a
        )


    print(
        f"{zone:8s} | "
        f"image={image_path.name} | "
        f"label={label_path.name}"
    )


    return (
        rgb,
        flood,
        pixel_m,
    )


# ============================================================
# FIGURE
# ============================================================

fig = plt.figure(
    figsize=(
        7.35,
        4.25,
    ),
    facecolor="white",
)


# ============================================================
# PANEL A
#
# Explicit placement lets A and B align vertically
# with the C block.
# ============================================================

axA = fig.add_axes(
    [
        0.025,
        0.275,
        0.180,
        0.600,
    ]
)


africa.plot(
    ax=axA,

    facecolor="#F3F3F3",

    edgecolor="#A8A8A8",

    linewidth=0.38,
)


nigeria.plot(
    ax=axA,

    facecolor="#333333",

    edgecolor="#1A1A1A",

    linewidth=0.75,
)


axA.set_xlim(
    -18,
    52,
)

axA.set_ylim(
    -36,
    37,
)

axA.set_aspect(
    "equal"
)

axA.axis(
    "off"
)


# ============================================================
# PANEL B
# ============================================================

axB = fig.add_axes(
    [
        0.205,
        0.175,
        0.340,
        0.700,
    ]
)


states.plot(
    ax=axB,

    facecolor="#FAFAFA",

    edgecolor="#D3D3D3",

    linewidth=0.28,
)


nigeria.boundary.plot(
    ax=axB,

    edgecolor="#222222",

    linewidth=0.90,
)


for zone, info in ZONES.items():

    (
        xmin,
        xmax,
        ymin,
        ymax,
    ) = info["bbox"]


    rect = Rectangle(
        (
            xmin,
            ymin,
        ),

        xmax - xmin,
        ymax - ymin,

        facecolor=info["color"],

        edgecolor=info["color"],

        alpha=0.14,

        linewidth=1.20,

        zorder=5,
    )


    axB.add_patch(
        rect
    )


    lx, ly = (
        LABEL_POSITIONS[
            zone
        ]
    )


    axB.text(
        lx,
        ly,
        zone,

        fontsize=7.0,

        fontweight="bold",

        ha="center",

        va="center",

        color="#111111",

        zorder=7,

        bbox=dict(
            boxstyle="round,pad=0.08",

            facecolor="white",

            edgecolor="none",

            alpha=0.70,
        ),
    )


axB.set_xlim(
    2.3,
    15.2,
)

axB.set_ylim(
    4.0,
    14.25,
)

axB.set_aspect(
    "equal"
)


axB.set_xlabel(
    "Longitude (°E)",
    fontsize=7.2,
)

axB.set_ylabel(
    "Latitude (°N)",
    fontsize=7.2,
)


axB.tick_params(
    labelsize=6.2,
)


for side in [
    "top",
    "right",
]:

    axB.spines[
        side
    ].set_visible(
        False
    )


# North arrow

axB.annotate(
    "",

    xy=(
        0.918,
        0.915,
    ),

    xytext=(
        0.918,
        0.810,
    ),

    xycoords="axes fraction",

    arrowprops=dict(
        arrowstyle="-|>",

        linewidth=0.75,

        color="#333333",

        shrinkA=0,

        shrinkB=0,
    ),
)


axB.text(
    0.918,
    0.942,
    "N",

    transform=axB.transAxes,

    ha="center",

    va="bottom",

    fontsize=7.0,

    fontweight="bold",
)


# ============================================================
# PANEL C
#
# Explicit 2 x 2 square image positions.
# Tight vertical and horizontal spacing.
# ============================================================

C_POSITIONS = {
    "Kogi": [
        0.565,
        0.515,
        0.202,
        0.350,
    ],

    "Anambra": [
        0.775,
        0.515,
        0.202,
        0.350,
    ],

    "Sokoto": [
        0.565,
        0.145,
        0.202,
        0.350,
    ],

    "Borno": [
        0.775,
        0.145,
        0.202,
        0.350,
    ],
}


for zone in ORDER:

    ax = fig.add_axes(
        C_POSITIONS[
            zone
        ]
    )


    (
        rgb,
        flood,
        pixel_m,
    ) = load_sample(
        zone
    )


    ax.imshow(
        rgb,

        interpolation="nearest",
    )


    # Cyan GFD overlay

    overlay = np.zeros(
        (
            flood.shape[0],
            flood.shape[1],
            4,
        ),

        dtype=np.float32,
    )


    overlay[..., 0] = 0.00
    overlay[..., 1] = 0.72
    overlay[..., 2] = 0.92


    overlay[..., 3] = (
        flood.astype(
            np.float32
        )
        * 0.36
    )


    ax.imshow(
        overlay,

        interpolation="nearest",
    )


    # Zone name

    ax.text(
        0.025,
        0.965,
        zone,

        transform=ax.transAxes,

        ha="left",

        va="top",

        fontsize=7.1,

        fontweight="bold",

        bbox=dict(
            boxstyle="round,pad=0.10",

            facecolor="white",

            edgecolor="none",

            alpha=0.86,
        ),
    )


    ax.set_xticks([])
    ax.set_yticks([])


    for spine in ax.spines.values():

        spine.set_linewidth(
            0.52
        )

        spine.set_color(
            "#555555"
        )


    # --------------------------------------------------------
    # 5 km scale bar
    # --------------------------------------------------------

    if pixel_m > 0:

        n_px = (
            5000.0
            / pixel_m
        )


        width_px = (
            rgb.shape[1]
        )


        frac = (
            n_px
            / width_px
        )


        frac = min(
            frac,
            0.40,
        )


        x0 = 0.060

        x1 = (
            x0
            + frac
        )


        y0 = 0.065


        # black backing

        ax.plot(
            [
                x0,
                x1,
            ],

            [
                y0,
                y0,
            ],

            transform=ax.transAxes,

            color="black",

            linewidth=3.0,

            solid_capstyle="butt",
        )


        # white bar

        ax.plot(
            [
                x0,
                x1,
            ],

            [
                y0,
                y0,
            ],

            transform=ax.transAxes,

            color="white",

            linewidth=1.7,

            solid_capstyle="butt",
        )


        for xx in [
            x0,
            x1,
        ]:

            ax.plot(
                [
                    xx,
                    xx,
                ],

                [
                    y0 - 0.012,
                    y0 + 0.012,
                ],

                transform=ax.transAxes,

                color="white",

                linewidth=1.0,
            )


        ax.text(
            (
                x0 + x1
            ) / 2,

            y0 + 0.021,

            "5 km",

            transform=ax.transAxes,

            ha="center",

            va="bottom",

            fontsize=5.5,

            fontweight="bold",

            color="white",

            bbox=dict(
                facecolor="black",

                edgecolor="none",

                alpha=0.25,

                pad=0.15,
            ),
        )


# ============================================================
# PANEL LETTERS
#
# Same size and same visual style.
# ============================================================

fig.text(
    0.018,
    0.890,
    "A",

    fontsize=10.5,

    fontweight="bold",

    ha="left",

    va="top",
)


fig.text(
    0.196,
    0.890,
    "B",

    fontsize=10.5,

    fontweight="bold",

    ha="left",

    va="top",
)


fig.text(
    0.552,
    0.890,
    "C",

    fontsize=10.5,

    fontweight="bold",

    ha="left",

    va="top",
)


# ============================================================
# LEGEND
# ============================================================

legend_patch = Patch(
    facecolor="#00B8EB",

    edgecolor="none",

    alpha=0.55,

    label="GFD event-union extent",
)


fig.legend(
    handles=[
        legend_patch
    ],

    loc="lower right",

    bbox_to_anchor=(
        0.977,
        0.073,
    ),

    frameon=False,

    fontsize=6.2,

    handlelength=1.15,

    handleheight=0.70,

    borderaxespad=0,
)


# ============================================================
# EXPORT
# ============================================================

fig.savefig(
    PNG,

    dpi=600,

    bbox_inches="tight",

    pad_inches=0.018,

    facecolor="white",
)


fig.savefig(
    PDF,

    bbox_inches="tight",

    pad_inches=0.018,

    facecolor="white",
)


fig.savefig(
    SVG,

    bbox_inches="tight",

    pad_inches=0.018,

    facecolor="white",
)


plt.close(fig)


print()
print("=" * 78)
print("FIGURE 1 FINAL REDRAW COMPLETE")
print("=" * 78)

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
