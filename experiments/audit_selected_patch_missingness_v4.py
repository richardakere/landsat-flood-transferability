from pathlib import Path
import csv
import numpy as np
import rasterio
from rasterio.windows import Window

BASE = Path("/data/workzone/akere/Project")
IDX  = BASE / "patch_index_v4"
DATA = BASE / "data_v4_clean"
TERR = BASE / "terrain_v4"

PATCH = 32
HALF = 16
NODATA = -9999.0
YEARS = list(range(2000, 2025))

def load_centres(zone):
    p = IDX / f"static_centres_{zone}.csv"
    with p.open() as f:
        return list(csv.DictReader(f))

def open_year(zone, year, ref_transform):
    paths = sorted((DATA / zone).glob(
        f"{zone}_{year}_bands16_v4clean*.tif"
    ))
    srcs = []

    for p in paths:
        s = rasterio.open(p)

        coloff = int(round(
            (s.transform.c - ref_transform.c) / ref_transform.a
        ))
        rowoff = int(round(
            (s.transform.f - ref_transform.f) / ref_transform.e
        ))

        srcs.append((s, rowoff, coloff))

    return srcs

def read_patch(srcs, r, c):
    out = np.full(
        (16, PATCH, PATCH),
        NODATA,
        dtype=np.float32
    )

    R0, R1 = r-HALF, r+HALF
    C0, C1 = c-HALF, c+HALF

    for src, roff, coff in srcs:
        sr0, sr1 = roff, roff + src.height
        sc0, sc1 = coff, coff + src.width

        ir0 = max(R0, sr0)
        ir1 = min(R1, sr1)
        ic0 = max(C0, sc0)
        ic1 = min(C1, sc1)

        if ir1 <= ir0 or ic1 <= ic0:
            continue

        sw = Window(
            ic0 - sc0,
            ir0 - sr0,
            ic1 - ic0,
            ir1 - ir0
        )

        arr = src.read(window=sw)

        dr0 = ir0 - R0
        dc0 = ic0 - C0

        out[
            :,
            dr0:dr0 + arr.shape[1],
            dc0:dc0 + arr.shape[2]
        ] = arr

    return out

for zone in ["Kogi", "Anambra", "Sokoto", "Borno"]:
    print("\n" + "="*100)
    print(zone)
    print("="*100)

    centres = load_centres(zone)

    with rasterio.open(TERR / f"{zone}_terrain_v4.tif") as ref:
        ref_transform = ref.transform

    worst = []
    total_patch_years = 0
    below_95 = 0
    below_75 = 0
    below_50 = 0
    zero_optical = 0

    for year in YEARS:
        srcs = open_year(zone, year, ref_transform)

        year_vals = []

        for row in centres:
            r = int(row["row"])
            c = int(row["col"])

            x = read_patch(srcs, r, c)

            optical = x[:10]

            valid = (
                np.isfinite(optical) &
                (optical != NODATA)
            )

            pct = 100.0 * valid.mean()
            year_vals.append(pct)

            total_patch_years += 1
            below_95 += pct < 95
            below_75 += pct < 75
            below_50 += pct < 50
            zero_optical += pct == 0

        for s,_,_ in srcs:
            s.close()

        a = np.asarray(year_vals)

        print(
            f"{year}: "
            f"min={a.min():7.2f}% "
            f"p05={np.percentile(a,5):7.2f}% "
            f"median={np.median(a):7.2f}% "
            f"<50%={(a<50).sum():4d} "
            f"zero={(a==0).sum():4d}"
        )

        worst.append((a.min(), year))

    print("\nSUMMARY")
    print("patch-years :", f"{total_patch_years:,}")
    print("<95% valid  :", f"{below_95:,}")
    print("<75% valid  :", f"{below_75:,}")
    print("<50% valid  :", f"{below_50:,}")
    print("0% valid    :", f"{zero_optical:,}")
    print("worst year  :", min(worst))
