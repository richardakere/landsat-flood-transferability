from pathlib import Path
import glob
import os
import rasterio
import numpy as np

BASE = Path("/data/workzone/akere/Project")
YEARS = list(range(2000, 2025))

def find_file(zone, year):
    if zone == "Kogi":
        p = BASE / "merged" / f"Kogi_{year}_merged.tif"
        return str(p) if p.exists() else None

    if zone == "Anambra":
        hits = sorted(glob.glob(
            str(BASE / "Anambra LandSat Dataset" /
                f"Anambra_{year}_15band*.tif")
        ))
        return hits[0] if hits else None

    if zone == "Sokoto":
        p = BASE / "Sokoto Dataset" / f"Sokoto_{year}_15band.tif"
        return str(p) if p.exists() else None

    if zone == "Borno":
        p = BASE / "Borno" / f"Borno_{year}_15band.tif"
        return str(p) if p.exists() else None

ZONES = ["Kogi", "Anambra", "Sokoto", "Borno"]

print("="*110)
print("V4 INPUT INVENTORY — 2000 TO 2024")
print("="*110)

all_ok = True

for zone in ZONES:
    print("\n" + "="*110)
    print(zone)
    print("="*110)

    found = []
    missing = []

    for year in YEARS:
        p = find_file(zone, year)

        if p is None:
            missing.append(year)
            print(f"{year}: MISSING")
            all_ok = False
            continue

        try:
            with rasterio.open(p) as src:
                status = "OK"

                if src.count < 12:
                    status = f"BAD_BANDS({src.count})"
                    all_ok = False

                print(
                    f"{year}: {status:14s} "
                    f"bands={src.count:2d} "
                    f"shape={src.height}x{src.width} "
                    f"crs={src.crs} "
                    f"res={src.res}"
                )

                found.append(year)

        except Exception as e:
            print(f"{year}: READ ERROR: {e}")
            all_ok = False

    print()
    print("found  :", len(found), found)
    print("missing:", len(missing), missing)

print("\n" + "="*110)
print("TERRAIN V4 FILES")
print("="*110)

EXPECTED_TERRAIN = {
    "Kogi": "EPSG:32632",
    "Anambra": "EPSG:32632",
    "Sokoto": "EPSG:32631",
    "Borno": "EPSG:32633",
}

for zone, expected_crs in EXPECTED_TERRAIN.items():
    p = BASE / "terrain_v4" / f"{zone}_terrain_v4.tif"

    if not p.exists():
        print(zone, ": MISSING")
        all_ok = False
        continue

    with rasterio.open(p) as src:
        print(
            f"{zone:8s}: "
            f"bands={src.count} "
            f"shape={src.height}x{src.width} "
            f"crs={src.crs} "
            f"res={src.res}"
        )

        if str(src.crs) != expected_crs:
            print(
                f"  FAIL expected {expected_crs}"
            )
            all_ok = False

print("\n" + "="*110)
print("LABEL INVENTORY")
print("="*110)

for zone in ZONES:
    hits = sorted(glob.glob(
        str(BASE / "labels" / f"{zone}*.tif")
    ))

    print(f"\n{zone}:")

    if not hits:
        print("  NO LABEL TIFF FOUND")
        all_ok = False
        continue

    for p in hits:
        try:
            with rasterio.open(p) as src:
                print(
                    f"  {os.path.basename(p)} | "
                    f"bands={src.count} "
                    f"shape={src.height}x{src.width} "
                    f"crs={src.crs} "
                    f"res={src.res}"
                )
        except Exception as e:
            print("  READ ERROR:", p, e)

print("\n" + "="*110)

if all_ok:
    print("FINAL RESULT: CORE V4 INPUT INVENTORY PASSES")
else:
    print("FINAL RESULT: INVENTORY HAS MISSING/INVALID ITEMS")

print("="*110)
