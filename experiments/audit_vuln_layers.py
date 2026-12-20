#!/usr/bin/env python3

from pathlib import Path
import json

BASE = Path("/data/workzone/akere/Project")
ROOT = BASE / "vuln_layers"

RASTER_EXT = {
    ".tif", ".tiff", ".img", ".vrt"
}

VECTOR_EXT = {
    ".shp", ".gpkg", ".geojson", ".json"
}

print("=" * 120)
print("VULNERABILITY / EXPOSURE LAYER AUDIT")
print("=" * 120)

files = sorted(
    p for p in ROOT.rglob("*")
    if p.is_file()
)

print(f"\nTotal files: {len(files)}")

# ============================================================
# RASTERS
# ============================================================

rasters = [
    p for p in files
    if p.suffix.lower() in RASTER_EXT
]

print(f"Raster candidates: {len(rasters)}")

if rasters:
    import numpy as np
    import rasterio

    print("\n" + "=" * 120)
    print("RASTERS")
    print("=" * 120)

    for p in rasters:
        print(f"\nFILE: {p}")

        try:
            with rasterio.open(p) as src:
                print("  driver   :", src.driver)
                print("  size     :", src.width, "x", src.height)
                print("  bands    :", src.count)
                print("  dtype    :", src.dtypes)
                print("  CRS      :", src.crs)
                print("  nodata   :", src.nodata)
                print("  transform:", src.transform)
                print("  bounds   :", src.bounds)

                for b in range(1, src.count + 1):
                    try:
                        # Decimated read: enough for audit,
                        # avoids pulling very large rasters.
                        h = min(src.height, 1024)
                        w = min(src.width, 1024)

                        a = src.read(
                            b,
                            out_shape=(h, w),
                            masked=True
                        )

                        x = np.asarray(
                            a.compressed(),
                            dtype=float
                        )

                        if len(x) == 0:
                            print(
                                f"  band {b}: NO VALID DATA"
                            )
                            continue

                        print(
                            f"  band {b}: "
                            f"valid_sample={len(x):,} "
                            f"min={np.nanmin(x):.6g} "
                            f"p01={np.nanpercentile(x,1):.6g} "
                            f"median={np.nanmedian(x):.6g} "
                            f"mean={np.nanmean(x):.6g} "
                            f"p99={np.nanpercentile(x,99):.6g} "
                            f"max={np.nanmax(x):.6g}"
                        )

                    except Exception as e:
                        print(
                            f"  band {b}: STAT ERROR: {e}"
                        )

        except Exception as e:
            print("  OPEN ERROR:", repr(e))


# ============================================================
# VECTORS
# ============================================================

vectors = [
    p for p in files
    if p.suffix.lower() in VECTOR_EXT
]

print("\n" + "=" * 120)
print("VECTOR CANDIDATES")
print("=" * 120)

print("Count:", len(vectors))

try:
    import geopandas as gpd
except Exception as e:
    gpd = None
    print("geopandas unavailable:", e)

if gpd is not None:

    for p in vectors:
        print(f"\nFILE: {p}")

        try:
            g = gpd.read_file(p)

            print("  rows    :", len(g))
            print("  CRS     :", g.crs)
            print("  geometry:", sorted(
                set(
                    str(x)
                    for x in g.geometry.geom_type.dropna().unique()
                )
            ))

            print(
                "  columns :",
                list(g.columns)
            )

            for c in g.columns:
                if c == g.geometry.name:
                    continue

                s = g[c]

                print(
                    f"    {c}: "
                    f"dtype={s.dtype} "
                    f"non-null={int(s.notna().sum())} "
                    f"unique={int(s.nunique(dropna=True))}"
                )

                if (
                    str(s.dtype).startswith(("int", "float"))
                    and s.notna().any()
                ):
                    x = s.dropna().astype(float)

                    print(
                        f"      min={x.min():.6g} "
                        f"median={x.median():.6g} "
                        f"mean={x.mean():.6g} "
                        f"max={x.max():.6g}"
                    )

        except Exception as e:
            print("  READ ERROR:", repr(e))


# ============================================================
# TABULAR FILES
# ============================================================

tabs = [
    p for p in files
    if p.suffix.lower()
    in {".csv", ".xlsx", ".xls"}
]

print("\n" + "=" * 120)
print("TABULAR CANDIDATES")
print("=" * 120)

print("Count:", len(tabs))

import pandas as pd

for p in tabs:

    print(f"\nFILE: {p}")

    try:
        if p.suffix.lower() == ".csv":
            d = pd.read_csv(p)
        else:
            d = pd.read_excel(p)

        print("  shape  :", d.shape)
        print("  columns:", list(d.columns))

        print(
            d.head(3)
             .to_string(index=False)
        )

    except Exception as e:
        print("  READ ERROR:", repr(e))


# ============================================================
# OTHER FILES
# ============================================================

known = (
    RASTER_EXT
    | VECTOR_EXT
    | {".csv", ".xlsx", ".xls"}
)

other = [
    p for p in files
    if p.suffix.lower() not in known
]

print("\n" + "=" * 120)
print("OTHER FILES")
print("=" * 120)

for p in other:
    print(
        p,
        f"({p.stat().st_size:,} bytes)"
    )

print("\nRESULT: INVENTORY/AUDIT COMPLETE")
