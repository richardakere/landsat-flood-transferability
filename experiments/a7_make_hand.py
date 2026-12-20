#!/usr/bin/env python3
"""Compute Height Above Nearest Drainage (HAND) on each zone's terrain_v4 grid (CPU, pysheds).

  pip install pysheds
  python a7_make_hand.py --elev-band 1 --stream-km2 1.0

The elevation band of terrain_v4/{zone}_terrain_v4.tif is used (check --elev-band against the
band descriptions printed first). Streams are cells draining at least --stream-km2 km^2.
Output: hand_v4/{zone}_HAND.tif on the identical grid (float32, metres, nodata -9999).
Report the stream threshold in the manuscript (Section 2.2).
"""
import argparse

import numpy as np
import rasterio

if not hasattr(np, "in1d"):          # pysheds still calls np.in1d, removed in recent NumPy
    np.in1d = np.isin
from pysheds.grid import Grid  # noqa: E402

from rev_common import BASE, TERRAIN, ZONES


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--elev-band", type=int, default=1)
    p.add_argument("--stream-km2", type=float, default=1.0)
    p.add_argument("--zones", default=",".join(ZONES))
    a = p.parse_args()
    od = BASE / "hand_v4"
    od.mkdir(exist_ok=True)
    for z in a.zones.split(","):
        src = TERRAIN / f"{z}_terrain_v4.tif"
        with rasterio.open(src) as r:
            print(z, "bands:", r.descriptions)
            elev = r.read(a.elev_band).astype(np.float64)
            prof = r.profile.copy()
            nod = r.nodata
            cell_km2 = abs(r.transform.a * r.transform.e) / 1e6
        tmp = od / f"{z}_elev_tmp.tif"
        prof1 = prof.copy(); prof1.update(count=1, dtype="float64", nodata=-9999.0)
        e = elev.copy()
        if nod is not None:
            e[elev == nod] = -9999.0
        with rasterio.open(tmp, "w", **prof1) as w:
            w.write(e, 1)
        grid = Grid.from_raster(str(tmp))
        dem = grid.read_raster(str(tmp))
        dem = grid.resolve_flats(grid.fill_depressions(grid.fill_pits(dem)))
        fdir = grid.flowdir(dem)
        acc = grid.accumulation(fdir)
        streams = acc > (a.stream_km2 / cell_km2)
        hand = np.asarray(grid.compute_hand(fdir, dem, streams), dtype=np.float32)
        hand[~np.isfinite(hand)] = -9999.0
        prof2 = prof.copy(); prof2.update(count=1, dtype="float32", nodata=-9999.0, compress="DEFLATE")
        with rasterio.open(od / f"{z}_HAND.tif", "w", **prof2) as w:
            w.write(hand, 1)
        tmp.unlink()
        v = hand[hand > -9999]
        print(f"{z}: HAND median {np.median(v):.1f} m, P90 {np.percentile(v, 90):.1f} m, stream cells {int(streams.sum()):,}")


if __name__ == "__main__":
    main()
