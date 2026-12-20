#!/usr/bin/env python3
"""Package the small spatial layers needed to draw the map figures (CPU, a few minutes).

Writes fig_data/ and fig_data.zip in the project folder:
  {zone}_elev_240m.tif        Copernicus elevation (band 1 of terrain_v4), averaged to 240 m, int16
  {zone}_gfd_120m.tif         GFD event-union label, percent flooded in 120 m cells, uint8 (255 = nodata)
  {zone}_blocks.geojson       4 x 4 block polygons (EPSG:4326) with id (1-16) and role train/val/test
  maps/{model}/{src}_to_{tgt}/susceptibility_mean.tif (+ seed SD)  every lattice map that exists:
        prithvi home maps, CNN-LSTM home maps (Richard), GFD fraction maps, results_fig_maps/*
  zone_climatology.csv        per zone and year: mean NDVI, NDWI, annual rain, rain P95, elevation, slope (all patches)
  admin/                      nga_admin2 shapefile; any Natural Earth admin-0 file found in the project
  iom/                        lga_exposure tables for prithvi, cnnlstm, gfd
Usage: python -u export_fig_data.py
"""
import json
import shutil
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_geom

from bench_common import BASE, ZONES, YEARS, load_split
from rev_common import make_blocks, split_blocks

OUT = BASE / "fig_data"
MAPSRC = {
    ("prithvi", "home"): BASE / "results_external_impact_prithvi",
    ("cnnlstm_richard", "home"): BASE / "results_external_impact_v4",
    ("gfd", "home"): BASE / "results_external_impact_gfd",
}


def downsample(src_path, dst_path, factor, how, dtype, nodata):
    with rasterio.open(src_path) as r:
        h, w = r.height // factor, r.width // factor
        a = r.read(1, out_shape=(h, w), resampling=how, masked=True)
        prof = r.profile.copy()
        desc = r.descriptions
        prof.update(height=h, width=w, count=1, dtype=dtype, nodata=nodata, compress="deflate",
                    transform=r.transform * r.transform.scale(r.width / w, r.height / h))
        prof.pop("blockxsize", None); prof.pop("blockysize", None); prof.pop("tiled", None)
    out = np.where(np.ma.getmaskarray(a), nodata, a.filled(nodata)).astype(dtype)
    with rasterio.open(dst_path, "w", **prof) as d:
        d.write(out, 1)
    print("wrote", dst_path.name, out.shape, "band descriptions:", desc,
          "range:", float(out[out != nodata].min()) if (out != nodata).any() else None, float(out[out != nodata].max()) if (out != nodata).any() else None)


def gfd_fraction(src_path, dst_path, f):
    """Percent of GFD flood pixels in each f x f cell (0-100); 255 where the whole cell is NoData."""
    with rasterio.open(src_path) as r:
        a = r.read(1); nd = r.nodata; prof = r.profile.copy(); tr = r.transform
    h, w = a.shape[0] // f, a.shape[1] // f
    a = a[:h * f, :w * f].reshape(h, f, w, f)
    valid = (a != nd) if nd is not None else np.ones_like(a, bool)
    nv = valid.sum(axis=(1, 3))
    pct = np.where(nv > 0, 100.0 * ((a == 1) & valid).sum(axis=(1, 3)) / np.maximum(nv, 1), 255).round().astype(np.uint8)
    prof.update(height=h, width=w, count=1, dtype="uint8", nodata=255, compress="deflate", transform=tr * tr.scale(f, f))
    for k in ("blockxsize", "blockysize", "tiled"):
        prof.pop(k, None)
    with rasterio.open(dst_path, "w", **prof) as d:
        d.write(pct, 1)
    print("wrote", dst_path.name, pct.shape, "flooded cells:", int(((pct > 0) & (pct < 255)).sum()))


def blocks_geojson(zone):
    with rasterio.open(BASE / "terrain_v4" / f"{zone}_terrain_v4.tif") as r:
        H, W, tr, crs = r.height, r.width, r.transform, r.crs
    B = make_blocks(H, W)
    roles = {}
    for role, ids in split_blocks(zone).items():
        for i in ids:
            roles[int(i)] = role
    feats = []
    for bid, b in B.items():
        xs = [tr * (c, rr) for rr, c in ((b["r0"], b["c0"]), (b["r0"], b["c1"]), (b["r1"], b["c1"]), (b["r1"], b["c0"]), (b["r0"], b["c0"]))]
        geom = transform_geom(crs, "EPSG:4326", {"type": "Polygon", "coordinates": [xs]})
        feats.append({"type": "Feature", "geometry": geom,
                      "properties": {"block": bid + 1, "role": roles.get(bid, "unused")}})
    (OUT / f"{zone}_blocks.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    print("wrote", zone, "blocks", {k: sum(f["properties"]["role"] == k for f in feats) for k in ("train", "val", "test")})


def copy_maps():
    n = 0
    for (model, _), root in MAPSRC.items():
        for z in ZONES:
            f = root / z / "susceptibility_mean.tif"
            if f.exists():
                d = OUT / "maps" / model / f"{z}_to_{z}"; d.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, d); seed_sd(root / z, d); n += 1
    for f in (BASE / "results_fig_maps").glob("*/*/susceptibility_mean.tif"):
        d = OUT / "maps" / f.parent.parent.name / f.parent.name; d.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, d); seed_sd(f.parent, d); n += 1
    print("copied", n, "maps")


def seed_sd(src_dir, dst_dir):
    fs = sorted(src_dir.glob("susceptibility_seed*.tif"))
    if len(fs) < 2:
        return
    arrs = []
    for f in fs:
        with rasterio.open(f) as r:
            arrs.append(r.read(1)); prof = r.profile
    a = np.stack(arrs); nd = prof.get("nodata", -9999.0)
    sd = np.where(np.any(a == nd, 0), nd, a.std(0, ddof=1)).astype(np.float32)
    with rasterio.open(dst_dir / "susceptibility_seed_sd.tif", "w", **prof) as d:
        d.write(sd, 1)


def climatology():
    lines = ["zone,year,ndvi,ndwi,rain_annual,rain_p95,elevation,slope,n_patches"]
    for z in ZONES:
        acc = None; n = 0
        for split in ("train", "val", "test"):
            x = load_split(z, split)[0]
            for i in range(0, len(x), 128):
                a = np.asarray(x[i:i + 128], dtype=np.float32)          # (B, 25, 16, 32, 32)
                m = np.nanmean(a, axis=(3, 4))                           # (B, 25, 16)
                s = np.nansum(m, 0); c = np.sum(np.isfinite(m), 0)
                acc = (s, c) if acc is None else (acc[0] + s, acc[1] + c)
                n += len(a)
        mean = acc[0] / np.maximum(acc[1], 1)
        for k, y in enumerate(YEARS):
            v = mean[k]
            lines.append(f"{z},{y},{v[6]:.4f},{v[7]:.4f},{v[10]:.2f},{v[11]:.3f},{v[12]:.2f},{v[13]:.3f},{n}")
        print("climatology", z, n, "patches")
    (OUT / "zone_climatology.csv").write_text("\n".join(lines) + "\n")


def admin_and_iom():
    (OUT / "admin").mkdir(exist_ok=True)
    for f in (BASE / "admin").glob("nga_admin2.*"):
        shutil.copy(f, OUT / "admin")
    found = [p for pat in ("naturalearth_admin0.geojson", "ne_*admin_0_countries*") for p in BASE.rglob(pat)][:4]
    for p in found:
        if p.is_file() and p.stat().st_size < 30e6:
            shutil.copy(p, OUT / "admin")
    print("admin files:", sorted(x.name for x in (OUT / "admin").iterdir()))
    (OUT / "iom").mkdir(exist_ok=True)
    for name in ("prithvi", "cnnlstm", "gfd"):
        f = BASE / "results_iom_revision" / name / "lga_exposure_all_matched_v4.csv"
        if f.exists():
            shutil.copy(f, OUT / "iom" / f"{name}_lga_exposure.csv")


def main():
    OUT.mkdir(exist_ok=True)
    for z in ZONES:
        downsample(BASE / "terrain_v4" / f"{z}_terrain_v4.tif", OUT / f"{z}_elev_240m.tif", 8, Resampling.average, "int16", -32768)
        gfd_fraction(BASE / "labels_v4" / f"{z}_GFD_flood_label.tif", OUT / f"{z}_gfd_120m.tif", 4)
        blocks_geojson(z)
    copy_maps()
    admin_and_iom()
    climatology()
    zp = shutil.make_archive(str(BASE / "fig_data"), "zip", OUT)
    print("\nwrote", zp, f"{Path(zp).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
