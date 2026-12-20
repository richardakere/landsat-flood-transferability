from pathlib import Path
import os
import shutil

import rasterio
from rasterio.merge import merge

BASE = Path("/data/workzone/akere/Project/terrain_v4")
RAW = BASE / "raw_export" / "AKERE_V4_Terrain"

print("=" * 90)
print("AKERE V4 TERRAIN PREPARATION")
print("=" * 90)

# ============================================================
# 1. KOGI — MOSAIC TWO EARTH ENGINE TILES
# ============================================================

kogi_tiles = sorted(
    RAW.glob("Kogi_terrain_v4-*.tif")
)

if len(kogi_tiles) != 2:
    raise RuntimeError(
        f"Expected exactly 2 Kogi tiles, found {len(kogi_tiles)}: "
        f"{kogi_tiles}"
    )

print("\nKogi source tiles:")
for p in kogi_tiles:
    print(" ", p)

srcs = [
    rasterio.open(p)
    for p in kogi_tiles
]

# Basic consistency checks
ref = srcs[0]

for i, src in enumerate(srcs[1:], 2):
    if src.crs != ref.crs:
        raise RuntimeError(
            f"Kogi tile {i} CRS mismatch: "
            f"{src.crs} != {ref.crs}"
        )

    if src.count != ref.count:
        raise RuntimeError(
            f"Kogi tile {i} band-count mismatch"
        )

    if src.dtypes != ref.dtypes:
        raise RuntimeError(
            f"Kogi tile {i} dtype mismatch"
        )

print("\nMerging Kogi...")

mosaic, transform = merge(srcs)

profile = ref.profile.copy()

profile.update(
    driver="GTiff",
    height=mosaic.shape[1],
    width=mosaic.shape[2],
    transform=transform,
    count=mosaic.shape[0],
    tiled=True,
    compress="deflate",
    predictor=3,
    BIGTIFF="YES",
)

kogi_out = BASE / "Kogi_terrain_v4.tif"

with rasterio.open(
    kogi_out,
    "w",
    **profile,
) as dst:
    dst.write(mosaic)

    # Preserve / assign final band names
    names = [
        "elevation",
        "slope",
        "sin_aspect",
        "cos_aspect",
    ]

    for b, name in enumerate(names, 1):
        dst.set_band_description(
            b,
            name
        )

for src in srcs:
    src.close()

print(
    "Kogi written:",
    kogi_out
)

# ============================================================
# 2. ANAMBRA / SOKOTO / BORNO
#    Hardlink where possible so we do not duplicate GBs.
# ============================================================

for zone in [
    "Anambra",
    "Sokoto",
    "Borno",
]:

    src = RAW / f"{zone}_terrain_v4.tif"
    dst = BASE / f"{zone}_terrain_v4.tif"

    if not src.exists():
        raise FileNotFoundError(src)

    if dst.exists() or dst.is_symlink():
        dst.unlink()

    try:
        os.link(
            src,
            dst
        )

        print(
            f"{zone}: hardlink created"
        )

    except OSError:
        shutil.copy2(
            src,
            dst
        )

        print(
            f"{zone}: copied"
        )

# ============================================================
# 3. FINAL BASIC AUDIT
# ============================================================

EXPECTED = {
    "Kogi": "EPSG:32632",
    "Anambra": "EPSG:32632",
    "Sokoto": "EPSG:32631",
    "Borno": "EPSG:32633",
}

print("\n" + "=" * 90)
print("FINAL FILE SUMMARY")
print("=" * 90)

for zone, expected_crs in EXPECTED.items():

    path = (
        BASE
        / f"{zone}_terrain_v4.tif"
    )

    with rasterio.open(path) as src:

        print(f"\n{zone}")
        print(" path       :", path)
        print(" size       :", f"{path.stat().st_size/1e9:.3f} GB")
        print(" CRS        :", src.crs)
        print(" expected   :", expected_crs)
        print(" resolution :", src.res)
        print(" shape      :", src.height, "x", src.width)
        print(" bands      :", src.count)
        print(" dtype      :", src.dtypes)
        print(" descriptions:", src.descriptions)

        if str(src.crs) != expected_crs:
            raise RuntimeError(
                f"{zone}: CRS mismatch"
            )

        if src.count != 4:
            raise RuntimeError(
                f"{zone}: expected 4 bands"
            )

        if (
            abs(abs(src.res[0]) - 30) > 0.1
            or abs(abs(src.res[1]) - 30) > 0.1
        ):
            raise RuntimeError(
                f"{zone}: expected approximately 30 m resolution"
            )

print("\n" + "=" * 90)
print("TERRAIN PREPARATION PASSED")
print("=" * 90)
