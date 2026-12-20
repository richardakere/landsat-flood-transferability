from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling

BASE = Path("/data/workzone/akere/Project/terrain_v4")

EXPECTED = {
    "Kogi": "EPSG:32632",
    "Anambra": "EPSG:32632",
    "Sokoto": "EPSG:32631",
    "Borno": "EPSG:32633",
}

EXPECTED_NAMES = [
    "elevation",
    "slope",
    "sin_aspect",
    "cos_aspect",
]

passed = True

print("=" * 120)
print("AKERE V4 FINAL TERRAIN PHYSICAL AUDIT")
print("=" * 120)

for zone, expected_crs in EXPECTED.items():

    path = BASE / f"{zone}_terrain_v4.tif"

    print("\n" + "=" * 120)
    print(zone)
    print("=" * 120)

    if not path.exists():
        print("FAIL: missing", path)
        passed = False
        continue

    with rasterio.open(path) as src:

        print("file        :", path)
        print("CRS         :", src.crs)
        print("resolution  :", src.res)
        print("shape       :", src.height, "x", src.width)
        print("bands       :", src.count)
        print("dtype       :", src.dtypes)
        print("nodata      :", src.nodata)
        print("descriptions:", src.descriptions)
        print("bounds      :", src.bounds)

        if str(src.crs) != expected_crs:
            print(
                f"FAIL: expected {expected_crs}, got {src.crs}"
            )
            passed = False

        if src.count != 4:
            print(
                f"FAIL: expected 4 bands, got {src.count}"
            )
            passed = False

        if (
            abs(abs(src.res[0]) - 30) > 0.1
            or
            abs(abs(src.res[1]) - 30) > 0.1
        ):
            print("FAIL: resolution is not ~30 m")
            passed = False

        desc = list(src.descriptions)

        if desc != EXPECTED_NAMES:
            print(
                "WARNING: band descriptions differ from expected:",
                desc
            )

        print()
        print(
            f"{'BAND':<14s}"
            f"{'MIN':>12s}"
            f"{'P1':>12s}"
            f"{'MEDIAN':>12s}"
            f"{'P99':>12s}"
            f"{'MAX':>12s}"
            f"{'STD':>12s}"
            f"{'UNIQUE':>12s}"
        )

        for b in range(1, 5):

            # Sample approximately 1 million pixels maximum.
            scale = max(
                1,
                int(
                    np.sqrt(
                        (src.height * src.width)
                        / 1_000_000
                    )
                )
            )

            out_h = max(
                1,
                src.height // scale
            )

            out_w = max(
                1,
                src.width // scale
            )

            arr = src.read(
                b,
                out_shape=(out_h, out_w),
                resampling=Resampling.nearest,
                masked=True,
            )

            if np.ma.isMaskedArray(arr):
                arr = arr.filled(np.nan)

            arr = np.asarray(
                arr,
                dtype=np.float64
            ).ravel()

            finite = np.isfinite(arr)

            finite_pct = (
                100.0 * finite.mean()
            )

            arr = arr[finite]

            if len(arr) == 0:
                print(
                    f"{EXPECTED_NAMES[b-1]:<14s} EMPTY"
                )
                passed = False
                continue

            q = np.percentile(
                arr,
                [0, 1, 50, 99, 100]
            )

            sd = float(
                np.std(arr)
            )

            uniq = len(
                np.unique(
                    np.round(arr, 5)
                )
            )

            print(
                f"{EXPECTED_NAMES[b-1]:<14s}"
                f"{q[0]:12.4f}"
                f"{q[1]:12.4f}"
                f"{q[2]:12.4f}"
                f"{q[3]:12.4f}"
                f"{q[4]:12.4f}"
                f"{sd:12.4f}"
                f"{uniq:12,d}"
            )

            print(
                f"  finite pixels sampled: "
                f"{finite_pct:.4f}%"
            )

            # ------------------------------------------
            # PHYSICAL CHECKS
            # ------------------------------------------

            if b == 1:
                # Elevation
                if sd <= 0:
                    print(
                        "  FAIL: elevation constant"
                    )
                    passed = False

                if q[0] < -500 or q[4] > 4000:
                    print(
                        "  WARNING: unusual Nigerian elevation range"
                    )

            elif b == 2:
                # Slope
                if q[0] < -0.001:
                    print(
                        "  FAIL: negative slope"
                    )
                    passed = False

                if q[4] > 90.001:
                    print(
                        "  FAIL: slope > 90 degrees"
                    )
                    passed = False

                if sd <= 0:
                    print(
                        "  FAIL: slope constant"
                    )
                    passed = False

                if uniq < 10:
                    print(
                        "  FAIL: suspiciously few slope values"
                    )
                    passed = False

            else:
                # sin/cos aspect
                if q[0] < -1.001 or q[4] > 1.001:
                    print(
                        "  FAIL: aspect encoding outside [-1,1]"
                    )
                    passed = False

                if sd <= 0:
                    print(
                        "  FAIL: aspect encoding constant"
                    )
                    passed = False

                if uniq < 20:
                    print(
                        "  FAIL: suspiciously few aspect values"
                    )
                    passed = False

        # ----------------------------------------------
        # CHECK SIN^2 + COS^2 ≈ 1
        # ----------------------------------------------

        scale = max(
            1,
            int(
                np.sqrt(
                    (src.height * src.width)
                    / 500_000
                )
            )
        )

        out_h = max(
            1,
            src.height // scale
        )

        out_w = max(
            1,
            src.width // scale
        )

        s = src.read(
            3,
            out_shape=(out_h, out_w),
            resampling=Resampling.nearest,
        ).astype(np.float64)

        c = src.read(
            4,
            out_shape=(out_h, out_w),
            resampling=Resampling.nearest,
        ).astype(np.float64)

        mag = (
            s ** 2
            + c ** 2
        )

        finite = np.isfinite(mag)

        mag = mag[finite]

        if len(mag):
            err = np.abs(
                mag - 1.0
            )

            print()
            print(
                "aspect identity |sin²+cos²-1|:"
            )

            print(
                f"  mean error = "
                f"{np.mean(err):.8f}"
            )

            print(
                f"  p99 error  = "
                f"{np.percentile(err,99):.8f}"
            )

            print(
                f"  max error  = "
                f"{np.max(err):.8f}"
            )

            if np.percentile(err, 99) > 1e-3:
                print(
                    "  WARNING: sin/cos identity larger than expected"
                )

print("\n" + "=" * 120)

if passed:
    print(
        "FINAL RESULT: ALL FOUR V4 TERRAIN DATASETS PASS"
    )
else:
    print(
        "FINAL RESULT: AUDIT FAILED — DO NOT BUILD V4 YET"
    )

print("=" * 120)
