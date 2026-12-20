import os
import glob
import numpy as np
import rasterio

ROOT = "/data/workzone/akere/Project"

KEYWORDS = (
    "dem", "elevation", "elev", "copernicus",
    "glo30", "glo_30", "terrain", "srtm"
)

def sample_stats(src):
    h, w = src.height, src.width

    scale = max(
        1,
        int(np.sqrt((h*w)/500000))
    )

    oh = max(1, h//scale)
    ow = max(1, w//scale)

    try:
        x = src.read(
            1,
            out_shape=(oh, ow),
            resampling=rasterio.enums.Resampling.nearest,
            masked=True,
        )

        x = np.asarray(
            x.filled(np.nan)
            if np.ma.isMaskedArray(x)
            else x,
            dtype=np.float64,
        )

        x = x[np.isfinite(x)]

        if len(x) == 0:
            return None

        q = np.percentile(
            x,
            [0, 1, 50, 99, 100],
        )

        return {
            "min": q[0],
            "p1": q[1],
            "median": q[2],
            "p99": q[3],
            "max": q[4],
            "std": np.std(x),
            "unique": len(
                np.unique(
                    np.round(x, 2)
                )
            ),
        }

    except Exception:
        return None


files = glob.glob(
    ROOT + "/**/*.tif",
    recursive=True,
)

print("=" * 120)
print("SEARCHING FOR FULL-RESOLUTION DEM / ELEVATION RASTERS")
print("=" * 120)
print("TIFF files found:", len(files))

strong = []
possible = []

for path in files:

    name = os.path.basename(
        path
    ).lower()

    try:
        with rasterio.open(path) as src:

            # DEM normally single-band.
            if src.count != 1:
                continue

            resx = abs(src.res[0])
            resy = abs(src.res[1])

            stats = sample_stats(src)

            if stats is None:
                continue

            record = {
                "path": path,
                "crs": str(src.crs),
                "res": (resx, resy),
                "shape": (
                    src.height,
                    src.width,
                ),
                "stats": stats,
                "desc": src.descriptions,
            }

            if any(
                k in name
                for k in KEYWORDS
            ):
                strong.append(record)

            # Generic continuous single-band raster
            # that looks elevation-like.
            elif (
                stats["unique"] > 100
                and stats["std"] > 1
                and stats["max"] > 20
                and stats["max"] < 10000
                and stats["min"] > -1000
            ):
                possible.append(record)

    except Exception:
        pass


def show(title, records):

    print("\n" + "=" * 120)
    print(title)
    print("=" * 120)

    if not records:
        print("NONE FOUND")
        return

    for i, r in enumerate(
        records,
        1,
    ):

        s = r["stats"]

        print(
            f"\n[{i}] {r['path']}"
        )

        print(
            f"    CRS        : {r['crs']}"
        )

        print(
            f"    resolution : {r['res']}"
        )

        print(
            f"    shape      : {r['shape']}"
        )

        print(
            "    values     : "
            f"min={s['min']:.3f}, "
            f"p1={s['p1']:.3f}, "
            f"median={s['median']:.3f}, "
            f"p99={s['p99']:.3f}, "
            f"max={s['max']:.3f}"
        )

        print(
            f"    std        : "
            f"{s['std']:.3f}"
        )

        print(
            f"    unique@2dp : "
            f"{s['unique']:,}"
        )


show(
    "STRONG DEM FILENAME MATCHES",
    strong,
)

show(
    "OTHER POSSIBLE ELEVATION RASTERS",
    possible[:100],
)

print("\n" + "=" * 120)

if strong:
    print(
        "GOOD: one or more likely DEMs exist."
    )
else:
    print(
        "NO OBVIOUS DEM FOUND."
    )

print("=" * 120)
