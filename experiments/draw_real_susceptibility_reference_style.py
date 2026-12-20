#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

import rasterio
from rasterio.warp import (
    calculate_default_transform,
    reproject,
    Resampling,
)

import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader


# ============================================================
# PATHS
# ============================================================

ROOT = Path("/data/workzone/akere/Project")

RESULTS = ROOT / "results_external_impact_v4"

CSV = (
    ROOT
    / "frozen_results_v4"
    / "external_impact"
    / "lga_association"
    / "lga_exposure_all_matched_v4.csv"
)

OUT = ROOT / "figures_v4"
OUT.mkdir(parents=True, exist_ok=True)

PNG = OUT / "Fig5_Real_Susceptibility_Maps_REFERENCE.png"
PDF = OUT / "Fig5_Real_Susceptibility_Maps_REFERENCE.pdf"
SVG = OUT / "Fig5_Real_Susceptibility_Maps_REFERENCE.svg"


ZONES = [
    "Kogi",
    "Anambra",
    "Borno",
]

LETTERS = [
    "A",
    "B",
    "C",
]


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

    "font.size": 7,

    "axes.linewidth": 0.55,

    "xtick.major.width": 0.45,
    "ytick.major.width": 0.45,

    "xtick.major.size": 2,
    "ytick.major.size": 2,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,

    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


CMAP = mcolors.LinearSegmentedColormap.from_list(
    "susceptibility",
    [
        "#fffaf0",
        "#f7e8c5",
        "#e9c58f",
        "#c98b5e",
        "#925346",
        "#502a3f",
    ]
)

PROFILE_COLOR = "#8B4961"

NODATA = np.nan


# ============================================================
# READ LGA ASSOCIATION DATA
# ============================================================

if not CSV.exists():

    raise FileNotFoundError(
        CSV
    )


lga_df = pd.read_csv(
    CSV
)


def as_bool(x):

    if isinstance(x, bool):
        return x

    return str(x).strip().lower() in {
        "true",
        "1",
        "yes",
        "y",
    }


if "include_primary" in lga_df.columns:

    lga_df["include_primary"] = (
        lga_df["include_primary"]
        .map(as_bool)
    )


# ============================================================
# REPROJECT RASTER TO LAT/LON
# ============================================================

def read_reprojected(path):

    with rasterio.open(path) as src:

        src_arr = src.read(
            1
        ).astype(
            np.float32
        )

        src_arr[
            ~np.isfinite(
                src_arr
            )
        ] = np.nan


        transform, width, height = (
            calculate_default_transform(
                src.crs,
                "EPSG:4326",

                src.width,
                src.height,

                *src.bounds,
            )
        )


        dst = np.full(
            (
                height,
                width,
            ),

            np.nan,

            dtype=np.float32,
        )


        reproject(
            source=src_arr,

            destination=dst,

            src_transform=src.transform,
            src_crs=src.crs,

            dst_transform=transform,
            dst_crs="EPSG:4326",

            src_nodata=src.nodata,

            dst_nodata=np.nan,

            resampling=(
                Resampling.bilinear
            ),
        )


    left = transform.c
    top = transform.f

    right = (
        left
        + width
        * transform.a
    )

    bottom = (
        top
        + height
        * transform.e
    )


    extent = [
        left,
        right,
        bottom,
        top,
    ]


    return (
        dst,
        extent,
    )


# ============================================================
# NATURAL EARTH ADMIN-1
# ============================================================

admin1_path = (
    shpreader.natural_earth(
        resolution="10m",
        category="cultural",
        name="admin_1_states_provinces",
    )
)


admin1_records = list(
    shpreader.Reader(
        admin1_path
    ).records()
)


def nigeria_state_geometry(zone):

    matches = []

    for rec in admin1_records:

        a = rec.attributes

        admin = str(
            a.get(
                "admin",
                ""
            )
        ).lower()

        name = str(
            a.get(
                "name",
                ""
            )
        ).lower()

        if (
            admin == "nigeria"
            and
            name == zone.lower()
        ):

            matches.append(
                rec.geometry
            )


    return matches


# ============================================================
# PROFILE
# ============================================================

def smooth(
    x,
    n=7,
):

    x = np.asarray(
        x,
        dtype=float,
    )

    if len(x) < n:
        return x

    kernel = (
        np.ones(n)
        / n
    )

    return np.convolve(
        x,
        kernel,
        mode="same",
    )


# ============================================================
# INSET LGA BARS
# ============================================================

def add_lga_inset(
    ax,
    zone,
):

    z = lga_df[
        lga_df["zone"]
        == zone
    ].copy()


    if (
        "include_primary"
        in z.columns
    ):

        z = z[
            z["include_primary"]
        ]


    if (
        "exp_gt05_ensemble"
        not in z.columns
    ):

        return


    z[
        "exp_gt05_ensemble"
    ] = pd.to_numeric(
        z[
            "exp_gt05_ensemble"
        ],

        errors="coerce",
    )


    z = (
        z.dropna(
            subset=[
                "exp_gt05_ensemble"
            ]
        )
        .sort_values(
            "exp_gt05_ensemble",
            ascending=False,
        )
        .head(6)
    )


    if len(z) == 0:
        return


    iax = ax.inset_axes(
        [
            0.045,
            0.075,
            0.29,
            0.34,
        ]
    )


    names = (
        z["lga"]
        .astype(str)
        .tolist()
    )[::-1]


    vals = (
        z["exp_gt05_ensemble"]
        .to_numpy(
            dtype=float
        )
    )[::-1]


    # thousands of persons
    vals_k = (
        vals
        / 1000.0
    )


    y = np.arange(
        len(names)
    )


    iax.barh(
        y,
        vals_k,

        height=0.54,

        color=PROFILE_COLOR,

        alpha=0.78,

        edgecolor="none",
    )


    iax.set_yticks(
        y
    )

    iax.set_yticklabels(
        names,

        fontsize=4.4,
    )


    iax.tick_params(
        axis="y",

        length=0,

        pad=1,
    )


    iax.tick_params(
        axis="x",

        labelsize=4.2,

        length=1.5,

        pad=1,
    )


    iax.set_xlabel(
        "Population in S ≥ 0.5 (thousands)",

        fontsize=4.3,

        labelpad=1,
    )


    iax.set_facecolor(
        (
            1,
            1,
            1,
            0.82,
        )
    )


    for spine in iax.spines.values():

        spine.set_linewidth(
            0.35
        )

        spine.set_color(
            "#777777"
        )


# ============================================================
# DRAW ONE PANEL
# ============================================================

def draw_panel(
    fig,
    spec,
    zone,
    letter,
):

    tif = (
        RESULTS
        / zone
        / "susceptibility_mean.tif"
    )


    if not tif.exists():

        raise FileNotFoundError(
            tif
        )


    arr, extent = (
        read_reprojected(
            tif
        )
    )


    # clip obviously invalid values
    valid = np.isfinite(
        arr
    )

    arr[
        valid
    ] = np.clip(
        arr[
            valid
        ],
        0,
        1,
    )


    inner = (
        spec.subgridspec(
            2,
            2,

            width_ratios=[
                0.095,
                0.905,
            ],

            height_ratios=[
                0.80,
                0.20,
            ],

            wspace=0.045,
            hspace=0.045,
        )
    )


    ax_lat = fig.add_subplot(
        inner[
            0,
            0,
        ]
    )


    ax_map = fig.add_subplot(
        inner[
            0,
            1,
        ],

        projection=(
            ccrs.PlateCarree()
        ),
    )


    ax_blank = fig.add_subplot(
        inner[
            1,
            0,
        ]
    )


    ax_lon = fig.add_subplot(
        inner[
            1,
            1,
        ]
    )


    ax_blank.axis(
        "off"
    )


    # --------------------------------------------------------
    # MAP
    # --------------------------------------------------------

    west, east, south, north = (
        extent
    )


    pad_x = (
        east - west
    ) * 0.03

    pad_y = (
        north - south
    ) * 0.03


    ax_map.set_extent(
        [
            west - pad_x,
            east + pad_x,
            south - pad_y,
            north + pad_y,
        ],

        crs=(
            ccrs.PlateCarree()
        ),
    )


    mesh = ax_map.imshow(
        arr,

        origin="upper",

        extent=extent,

        transform=(
            ccrs.PlateCarree()
        ),

        cmap=CMAP,

        vmin=0,
        vmax=1,

        interpolation="nearest",

        zorder=1,
    )


    # state outline
    geoms = (
        nigeria_state_geometry(
            zone
        )
    )


    if geoms:

        ax_map.add_geometries(
            geoms,

            crs=(
                ccrs.PlateCarree()
            ),

            facecolor="none",

            edgecolor="#222222",

            linewidth=0.9,

            zorder=4,
        )


    gl = ax_map.gridlines(
        draw_labels=True,

        linewidth=0.25,

        color="#BBBBBB",

        alpha=0.55,

        linestyle="-",
    )


    gl.top_labels = False
    gl.right_labels = False

    gl.xlabel_style = {
        "size": 5.0,
    }

    gl.ylabel_style = {
        "size": 5.0,
    }

    gl.xpadding = 2
    gl.ypadding = 2


    # title
    ax_map.text(
        0.012,
        0.985,

        zone,

        transform=ax_map.transAxes,

        ha="left",
        va="top",

        fontsize=7.8,

        bbox=dict(
            boxstyle="square,pad=0.16",

            facecolor="white",

            edgecolor="none",

            alpha=0.82,
        ),
    )


    # LGA inset
    add_lga_inset(
        ax_map,
        zone,
    )


    # colorbar
    cax = ax_map.inset_axes(
        [
            0.43,
            0.055,
            0.34,
            0.037,
        ]
    )


    cb = plt.colorbar(
        mesh,

        cax=cax,

        orientation="horizontal",
    )


    cb.set_ticks(
        [
            0,
            0.2,
            0.4,
            0.6,
            0.8,
            1.0,
        ]
    )


    cb.ax.tick_params(
        labelsize=4.2,

        length=1.5,

        pad=1,
    )


    cb.outline.set_visible(
        False
    )


    cax.text(
        0,
        1.65,

        "Ensemble susceptibility S",

        transform=cax.transAxes,

        fontsize=4.8,

        ha="left",
        va="bottom",
    )


    # --------------------------------------------------------
    # LATITUDE PROFILE
    # --------------------------------------------------------

    lat_profile = np.nanmean(
        arr,
        axis=1,
    )


    lat_profile = smooth(
        lat_profile,
        7,
    )


    lat_values = np.linspace(
        north,
        south,
        arr.shape[0],
    )


    ax_lat.plot(
        lat_profile,
        lat_values,

        color=PROFILE_COLOR,

        linewidth=0.75,
    )


    ax_lat.set_ylim(
        south,
        north,
    )


    ax_lat.set_xlim(
        0,
        1,
    )


    ax_lat.set_xticks(
        [
            0,
            0.5,
            1.0,
        ]
    )


    ax_lat.set_xticklabels(
        [
            "0",
            "0.5",
            "1",
        ],

        fontsize=4.7,
    )


    ax_lat.set_yticks([])


    ax_lat.tick_params(
        axis="x",

        length=1.5,

        pad=1,
    )


    for side in [
        "top",
        "right",
    ]:

        ax_lat.spines[
            side
        ].set_visible(
            False
        )


    # --------------------------------------------------------
    # LONGITUDE PROFILE
    # --------------------------------------------------------

    lon_profile = np.nanmean(
        arr,
        axis=0,
    )


    lon_profile = smooth(
        lon_profile,
        7,
    )


    lon_values = np.linspace(
        west,
        east,
        arr.shape[1],
    )


    ax_lon.plot(
        lon_values,
        lon_profile,

        color=PROFILE_COLOR,

        linewidth=0.75,
    )


    ax_lon.set_xlim(
        west,
        east,
    )


    ax_lon.set_ylim(
        0,
        1,
    )


    ax_lon.set_yticks(
        [
            0,
            0.5,
            1.0,
        ]
    )


    ax_lon.set_yticklabels(
        [
            "0",
            "0.5",
            "1",
        ],

        fontsize=4.7,
    )


    ax_lon.set_xticks([])


    ax_lon.tick_params(
        axis="y",

        length=1.5,

        pad=1,
    )


    for side in [
        "right",
        "bottom",
    ]:

        ax_lon.spines[
            side
        ].set_visible(
            False
        )


    # --------------------------------------------------------
    # PANEL LETTER
    # --------------------------------------------------------

    ax_lat.text(
        -0.48,
        1.02,

        letter,

        transform=ax_lat.transAxes,

        fontsize=9.2,

        ha="left",
        va="top",
    )


    print()
    print(
        zone
    )

    print(
        "  raster:",
        tif
    )

    print(
        "  shape:",
        arr.shape
    )

    print(
        "  extent:",
        extent
    )

    print(
        "  S min/max:",
        float(
            np.nanmin(
                arr
            )
        ),
        float(
            np.nanmax(
                arr
            )
        )
    )


# ============================================================
# FIGURE
# ============================================================

fig = plt.figure(
    figsize=(
        7.7,
        8.8,
    ),

    facecolor="white",
)


outer = fig.add_gridspec(
    3,
    1,

    left=0.075,
    right=0.985,

    top=0.985,
    bottom=0.035,

    hspace=0.075,
)


for spec, zone, letter in zip(
    outer,
    ZONES,
    LETTERS,
):

    draw_panel(
        fig,
        spec,
        zone,
        letter,
    )


# ============================================================
# SAVE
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
print("REAL SUSCEPTIBILITY FIGURE COMPLETE")
print("=" * 88)

print(
    "PNG:",
    PNG
)

print(
    "PDF:",
    PDF
)

print(
    "SVG:",
    SVG
)
