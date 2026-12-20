from pathlib import Path
import csv
import math
import numpy as np
import rasterio
from rasterio.windows import Window

BASE = Path("/data/workzone/akere/Project")
NEW = BASE / "terrain_v4"
OLD = BASE / "merged"

YEARS = [2000, 2005, 2010, 2015, 2020]

BANDS = [
    "Blue",
    "Green",
    "Red",
    "NIR",
    "SWIR1",
    "SWIR2",
    "NDVI",
    "NDWI",
    "NDBI",
    "BSI",
    "P_annual",
    "P_95",
]

CHUNK = 512
SAMPLE_STEP = 32

OUTCSV = BASE / "terrain_v4" / "kogi_anchor_comparison_v4.csv"


class Stats:
    def __init__(self):
        self.n = 0
        self.sx = 0.0
        self.sy = 0.0
        self.sxx = 0.0
        self.syy = 0.0
        self.sxy = 0.0
        self.sabs = 0.0
        self.ssq = 0.0
        self.sdiff = 0.0

        self.total = 0
        self.old_nonzero = 0
        self.new_nonzero = 0
        self.joint_nonzero = 0

        self.old_sample = []
        self.new_sample = []

    def update(self, old, new):
        old = np.asarray(old, dtype=np.float64)
        new = np.asarray(new, dtype=np.float64)

        finite = np.isfinite(old) & np.isfinite(new)

        self.total += int(finite.sum())

        self.old_nonzero += int(
            (finite & (old != 0)).sum()
        )

        self.new_nonzero += int(
            (finite & (new != 0)).sum()
        )

        joint = (
            finite
            & (old != 0)
            & (new != 0)
        )

        self.joint_nonzero += int(
            joint.sum()
        )

        x = old[joint]
        y = new[joint]

        if len(x):
            self.n += len(x)
            self.sx += float(x.sum())
            self.sy += float(y.sum())
            self.sxx += float(np.dot(x, x))
            self.syy += float(np.dot(y, y))
            self.sxy += float(np.dot(x, y))

            d = y - x

            self.sabs += float(
                np.abs(d).sum()
            )

            self.ssq += float(
                np.dot(d, d)
            )

            self.sdiff += float(
                d.sum()
            )

        # Deterministic spatial sample for quantiles.
        so = old[::SAMPLE_STEP, ::SAMPLE_STEP]
        sn = new[::SAMPLE_STEP, ::SAMPLE_STEP]

        sm = (
            np.isfinite(so)
            & np.isfinite(sn)
            & (so != 0)
            & (sn != 0)
        )

        if np.any(sm):
            self.old_sample.append(
                so[sm].astype(np.float32)
            )
            self.new_sample.append(
                sn[sm].astype(np.float32)
            )

    def result(self):
        if self.n < 2:
            return None

        n = float(self.n)

        mx = self.sx / n
        my = self.sy / n

        vx = (
            self.sxx
            - self.sx * self.sx / n
        )

        vy = (
            self.syy
            - self.sy * self.sy / n
        )

        cov = (
            self.sxy
            - self.sx * self.sy / n
        )

        if vx > 0 and vy > 0:
            corr = cov / math.sqrt(
                vx * vy
            )
        else:
            corr = np.nan

        mae = self.sabs / n
        rmse = math.sqrt(
            self.ssq / n
        )

        bias = self.sdiff / n

        old_sd = math.sqrt(
            max(vx / n, 0)
        )

        new_sd = math.sqrt(
            max(vy / n, 0)
        )

        # Scale-free RMSE relative to old SD.
        nrmse_sd = (
            rmse / old_sd
            if old_sd > 0
            else np.nan
        )

        if self.old_sample:
            osamp = np.concatenate(
                self.old_sample
            )

            nsamp = np.concatenate(
                self.new_sample
            )

            oq = np.percentile(
                osamp,
                [1, 50, 99]
            )

            nq = np.percentile(
                nsamp,
                [1, 50, 99]
            )
        else:
            oq = [np.nan] * 3
            nq = [np.nan] * 3

        return {
            "n_joint": self.n,
            "corr": corr,
            "old_mean": mx,
            "new_mean": my,
            "old_sd": old_sd,
            "new_sd": new_sd,
            "bias_new_minus_old": bias,
            "mae": mae,
            "rmse": rmse,
            "nrmse_by_old_sd": nrmse_sd,
            "old_p1": oq[0],
            "old_p50": oq[1],
            "old_p99": oq[2],
            "new_p1": nq[0],
            "new_p50": nq[1],
            "new_p99": nq[2],
            "old_nonzero_pct": (
                100 * self.old_nonzero
                / max(self.total, 1)
            ),
            "new_nonzero_pct": (
                100 * self.new_nonzero
                / max(self.total, 1)
            ),
            "joint_nonzero_pct": (
                100 * self.joint_nonzero
                / max(self.total, 1)
            ),
        }


def aligned_offset(old_src, new_src):
    if old_src.crs != new_src.crs:
        raise RuntimeError(
            f"CRS mismatch: "
            f"{old_src.crs} vs {new_src.crs}"
        )

    if (
        abs(old_src.res[0] - new_src.res[0]) > 1e-6
        or
        abs(old_src.res[1] - new_src.res[1]) > 1e-6
    ):
        raise RuntimeError(
            f"Resolution mismatch: "
            f"{old_src.res} vs {new_src.res}"
        )

    ot = old_src.transform
    nt = new_src.transform

    col_float = (
        nt.c - ot.c
    ) / ot.a

    row_float = (
        nt.f - ot.f
    ) / ot.e

    col_off = int(round(col_float))
    row_off = int(round(row_float))

    if abs(col_float - col_off) > 1e-6:
        raise RuntimeError(
            f"Non-integer column alignment: "
            f"{col_float}"
        )

    if abs(row_float - row_off) > 1e-6:
        raise RuntimeError(
            f"Non-integer row alignment: "
            f"{row_float}"
        )

    # Confirm reconstructed origin.
    expected_x = (
        ot.c + col_off * ot.a
    )

    expected_y = (
        ot.f + row_off * ot.e
    )

    if (
        abs(expected_x - nt.c) > 1e-5
        or
        abs(expected_y - nt.f) > 1e-5
    ):
        raise RuntimeError(
            "Transform alignment check failed"
        )

    return row_off, col_off


rows = []

print("=" * 125)
print("KOGI V4 RECONSTRUCTION — FIVE-ANCHOR AUDIT")
print("=" * 125)

for year in YEARS:

    old_path = (
        OLD / f"Kogi_{year}_merged.tif"
    )

    new_tiles = sorted(
        NEW.glob(
            f"Kogi_{year}_bands12_v4-*.tif"
        )
    )

    print("\n" + "=" * 125)
    print(f"YEAR {year}")
    print("=" * 125)

    if not old_path.exists():
        raise FileNotFoundError(
            old_path
        )

    if len(new_tiles) != 2:
        raise RuntimeError(
            f"{year}: expected 2 new tiles, "
            f"found {len(new_tiles)}: "
            f"{new_tiles}"
        )

    stats = [
        Stats()
        for _ in range(12)
    ]

    covered_pixels = 0

    with rasterio.open(
        old_path
    ) as old:

        print(
            "OLD:",
            old_path.name,
            f"shape={old.height}x{old.width}",
            f"crs={old.crs}",
            f"res={old.res}",
            f"bands={old.count}",
        )

        if old.count < 12:
            raise RuntimeError(
                f"{year}: old raster "
                f"has only {old.count} bands"
            )

        for tile_path in new_tiles:

            with rasterio.open(
                tile_path
            ) as new:

                if new.count != 12:
                    raise RuntimeError(
                        f"{tile_path}: expected "
                        f"12 bands, got {new.count}"
                    )

                roff, coff = (
                    aligned_offset(
                        old,
                        new
                    )
                )

                print(
                    "NEW:",
                    tile_path.name,
                    f"shape={new.height}x{new.width}",
                    f"offset=(row {roff}, col {coff})",
                    f"crs={new.crs}",
                    f"res={new.res}",
                )

                if (
                    roff < 0
                    or coff < 0
                    or roff + new.height > old.height
                    or coff + new.width > old.width
                ):
                    raise RuntimeError(
                        f"{tile_path}: new tile "
                        f"extends outside old raster"
                    )

                covered_pixels += (
                    new.height
                    * new.width
                )

                for r0 in range(
                    0,
                    new.height,
                    CHUNK
                ):

                    h = min(
                        CHUNK,
                        new.height - r0
                    )

                    for c0 in range(
                        0,
                        new.width,
                        CHUNK
                    ):

                        w = min(
                            CHUNK,
                            new.width - c0
                        )

                        nw = Window(
                            c0,
                            r0,
                            w,
                            h
                        )

                        ow = Window(
                            coff + c0,
                            roff + r0,
                            w,
                            h
                        )

                        # No out_shape:
                        # reads true base pixels.
                        new_arr = new.read(
                            list(range(1, 13)),
                            window=nw,
                            masked=True
                        )

                        old_arr = old.read(
                            list(range(1, 13)),
                            window=ow,
                            masked=True
                        )

                        if np.ma.isMaskedArray(
                            new_arr
                        ):
                            new_arr = (
                                new_arr.filled(
                                    np.nan
                                )
                            )

                        if np.ma.isMaskedArray(
                            old_arr
                        ):
                            old_arr = (
                                old_arr.filled(
                                    np.nan
                                )
                            )

                        for b in range(12):
                            stats[b].update(
                                old_arr[b],
                                new_arr[b]
                            )

        old_pixels = (
            old.height * old.width
        )

        print(
            f"\nTile coverage: "
            f"{covered_pixels:,} / "
            f"{old_pixels:,} pixels "
            f"({100*covered_pixels/old_pixels:.4f}%)"
        )

    print()
    print(
        f"{'BAND':<11s}"
        f"{'CORR':>9s}"
        f"{'NRMSE':>9s}"
        f"{'BIAS':>12s}"
        f"{'MAE':>12s}"
        f"{'OLDmean':>12s}"
        f"{'NEWmean':>12s}"
        f"{'OLDnz%':>10s}"
        f"{'NEWnz%':>10s}"
        f"{'JOINT%':>10s}"
    )

    for b, name in enumerate(
        BANDS
    ):

        result = stats[b].result()

        if result is None:
            raise RuntimeError(
                f"{year} {name}: "
                f"insufficient joint data"
            )

        print(
            f"{name:<11s}"
            f"{result['corr']:9.4f}"
            f"{result['nrmse_by_old_sd']:9.4f}"
            f"{result['bias_new_minus_old']:12.5f}"
            f"{result['mae']:12.5f}"
            f"{result['old_mean']:12.5f}"
            f"{result['new_mean']:12.5f}"
            f"{result['old_nonzero_pct']:10.2f}"
            f"{result['new_nonzero_pct']:10.2f}"
            f"{result['joint_nonzero_pct']:10.2f}"
        )

        row = {
            "year": year,
            "band": b + 1,
            "name": name,
            **result,
        }

        rows.append(row)


with open(
    OUTCSV,
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            rows[0].keys()
        )
    )

    writer.writeheader()
    writer.writerows(rows)


print("\n" + "=" * 125)
print("ANCHOR DISTRIBUTION DETAILS")
print("=" * 125)

for row in rows:
    print(
        f"{row['year']} "
        f"{row['name']:10s} "
        f"corr={row['corr']:.4f} | "
        f"OLD p1/p50/p99="
        f"{row['old_p1']:.4f}/"
        f"{row['old_p50']:.4f}/"
        f"{row['old_p99']:.4f} | "
        f"NEW="
        f"{row['new_p1']:.4f}/"
        f"{row['new_p50']:.4f}/"
        f"{row['new_p99']:.4f}"
    )


print("\n" + "=" * 125)
print("FIVE-ANCHOR RECONSTRUCTION AUDIT COMPLETE")
print("CSV:", OUTCSV)
print("=" * 125)
