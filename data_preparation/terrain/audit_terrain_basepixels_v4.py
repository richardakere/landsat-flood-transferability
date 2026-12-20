from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window

BASE = Path("/data/workzone/akere/Project/terrain_v4")

ZONES = ["Kogi", "Anambra", "Sokoto", "Borno"]
NAMES = ["elevation", "slope", "sin_aspect", "cos_aspect"]

SEED = 42
N_WINDOWS = 120
WIN = 256

rng = np.random.default_rng(SEED)

overall_pass = True

print("=" * 110)
print("V4 TERRAIN — TRUE BASE-RESOLUTION PIXEL AUDIT")
print("=" * 110)

for zone in ZONES:

    path = BASE / f"{zone}_terrain_v4.tif"

    print("\n" + "=" * 110)
    print(zone)
    print("=" * 110)

    with rasterio.open(path) as src:

        print("CRS       :", src.crs)
        print("resolution:", src.res)
        print("shape     :", src.height, "x", src.width)

        for b in range(1, 5):
            print(
                f"Band {b} {NAMES[b-1]} overviews:",
                src.overviews(b)
            )

        collected = [[] for _ in range(4)]

        max_r = max(1, src.height - WIN)
        max_c = max(1, src.width - WIN)

        for _ in range(N_WINDOWS):

            r = int(
                rng.integers(
                    0,
                    max_r
                )
            )

            c = int(
                rng.integers(
                    0,
                    max_c
                )
            )

            w = Window(
                c,
                r,
                min(WIN, src.width - c),
                min(WIN, src.height - r)
            )

            # IMPORTANT:
            # No out_shape.
            # No resampling.
            # This reads the real base raster.
            arr = src.read(
                indexes=[1, 2, 3, 4],
                window=w,
                masked=False
            ).astype(np.float64)

            for bi in range(4):
                x = arr[bi].ravel()
                x = x[np.isfinite(x)]

                if len(x):
                    collected[bi].append(x)

        vals = []

        for bi in range(4):

            if not collected[bi]:
                print(
                    f"FAIL: no finite data for {NAMES[bi]}"
                )
                overall_pass = False
                vals.append(None)
                continue

            x = np.concatenate(
                collected[bi]
            )

            vals.append(x)

            q = np.percentile(
                x,
                [0, 1, 50, 99, 100]
            )

            uniq = len(
                np.unique(
                    np.round(x, 6)
                )
            )

            print(
                f"\n{NAMES[bi]:12s}"
                f" min={q[0]:10.6f}"
                f" p1={q[1]:10.6f}"
                f" median={q[2]:10.6f}"
                f" p99={q[3]:10.6f}"
                f" max={q[4]:10.6f}"
                f" std={np.std(x):10.6f}"
                f" unique={uniq:,}"
            )

            if bi == 0:
                if np.std(x) <= 0:
                    print("  FAIL: elevation constant")
                    overall_pass = False

            elif bi == 1:
                neg = np.mean(x < -1e-6)
                over = np.mean(x > 90.0001)

                print(
                    f"  slope negative = {100*neg:.8f}%"
                )

                print(
                    f"  slope >90      = {100*over:.8f}%"
                )

                if neg > 0 or over > 0:
                    print(
                        "  FAIL: invalid base-resolution slope"
                    )
                    overall_pass = False

            else:
                bad = np.mean(
                    (x < -1.00001)
                    |
                    (x > 1.00001)
                )

                print(
                    f"  outside [-1,1] = {100*bad:.8f}%"
                )

                if bad > 0:
                    print(
                        "  FAIL: invalid base-resolution aspect encoding"
                    )
                    overall_pass = False

        # ----------------------------------------------------
        # SIN/COS IDENTITY
        # ----------------------------------------------------

        if vals[2] is not None and vals[3] is not None:

            n = min(
                len(vals[2]),
                len(vals[3])
            )

            s = vals[2][:n]
            c = vals[3][:n]

            good = (
                np.isfinite(s)
                &
                np.isfinite(c)
            )

            mag = (
                s[good] ** 2
                +
                c[good] ** 2
            )

            err = np.abs(
                mag - 1.0
            )

            print(
                "\n|sin² + cos² - 1|"
            )

            print(
                f"  mean = {np.mean(err):.10f}"
            )

            print(
                f"  p99  = {np.percentile(err,99):.10f}"
            )

            print(
                f"  max  = {np.max(err):.10f}"
            )

            if np.percentile(err, 99) > 1e-5:
                print(
                    "  FAIL: base-resolution sin/cos identity broken"
                )
                overall_pass = False


print("\n" + "=" * 110)

if overall_pass:
    print(
        "FINAL RESULT: TRUE BASE-RESOLUTION TERRAIN PASSES"
    )
else:
    print(
        "FINAL RESULT: BASE-RESOLUTION TERRAIN FAILED"
    )

print("=" * 110)
