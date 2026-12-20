from pathlib import Path
import shutil
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

ROOT = Path("/data/workzone/akere/Project")

ZONES = ["Kogi", "Anambra", "Sokoto", "Borno"]

terrain = {
    z: ROOT / "terrain_v4" / f"{z}_terrain_v4.tif"
    for z in ZONES
}

static_src = {
    z: ROOT / "labels" / f"{z}_GFD_flood_label.tif"
    for z in ZONES
}

pre_src = {
    z: ROOT / "labels_temporal" / "GFD_labels" / f"{z}_GFD_pre2012.tif"
    for z in ZONES
}

post_src = {
    z: ROOT / "labels_temporal" / "GFD_labels" / f"{z}_GFD_post2012.tif"
    for z in ZONES
}

out_static = ROOT / "labels_v4"
out_temp = ROOT / "labels_temporal_v4" / "GFD_labels"

out_static.mkdir(parents=True, exist_ok=True)
out_temp.mkdir(parents=True, exist_ok=True)

NODATA = 255

def same_grid(src, ref):
    return (
        src.crs == ref.crs and
        src.width == ref.width and
        src.height == ref.height and
        src.transform.almost_equals(ref.transform)
    )

def align_one(src_path, ref_path, out_path, coverage=None):
    with rasterio.open(ref_path) as ref, rasterio.open(src_path) as src:

        if src.count != 1:
            raise RuntimeError(f"{src_path}: expected 1 band")

        src_arr = src.read(1)

        vals = set(np.unique(src_arr).tolist())
        if not vals.issubset({0, 1}):
            raise RuntimeError(f"{src_path}: non-binary values {vals}")

        if coverage is None:
            coverage = np.zeros((ref.height, ref.width), dtype=np.uint8)

            src_cov = np.ones((src.height, src.width), dtype=np.uint8)

            reproject(
                source=src_cov,
                destination=coverage,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=ref.transform,
                dst_crs=ref.crs,
                src_nodata=0,
                dst_nodata=0,
                resampling=Resampling.nearest,
            )

        dst = np.full((ref.height, ref.width), NODATA, dtype=np.uint8)

        if same_grid(src, ref):
            dst[:, :] = src_arr
            coverage[:, :] = 1
        else:
            tmp = np.zeros((ref.height, ref.width), dtype=np.uint8)

            reproject(
                source=src_arr,
                destination=tmp,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=ref.transform,
                dst_crs=ref.crs,
                src_nodata=None,
                dst_nodata=0,
                resampling=Resampling.nearest,
            )

            dst[coverage == 1] = tmp[coverage == 1]

        profile = ref.profile.copy()
        profile.update(
            driver="GTiff",
            count=1,
            dtype="uint8",
            nodata=NODATA,
            compress="DEFLATE",
            predictor=2,
            tiled=True,
            blockxsize=512,
            blockysize=512,
        )

        with rasterio.open(out_path, "w", **profile) as out:
            out.write(dst, 1)

        valid = dst != NODATA
        positives = int((dst == 1).sum())

        print(
            f"{out_path.name}: "
            f"CRS={ref.crs} "
            f"shape={ref.height}x{ref.width} "
            f"coverage={valid.mean()*100:.6f}% "
            f"positive={positives:,}"
        )

        return coverage

for z in ZONES:
    print("\n" + "=" * 100)
    print(z)
    print("=" * 100)

    ref = terrain[z]

    # Compute coverage once from static source and reuse for temporal rasters.
    coverage = align_one(
        static_src[z],
        ref,
        out_static / f"{z}_GFD_flood_label.tif",
    )

    align_one(
        pre_src[z],
        ref,
        out_temp / f"{z}_GFD_pre2012.tif",
        coverage=coverage,
    )

    align_one(
        post_src[z],
        ref,
        out_temp / f"{z}_GFD_post2012.tif",
        coverage=coverage,
    )

    # Save coverage mask explicitly.
    with rasterio.open(ref) as r:
        profile = r.profile.copy()
        profile.update(
            count=1,
            dtype="uint8",
            nodata=0,
            compress="DEFLATE",
            predictor=2,
            tiled=True,
            blockxsize=512,
            blockysize=512,
        )

        cov_path = out_static / f"{z}_label_coverage_mask.tif"
        with rasterio.open(cov_path, "w", **profile) as out:
            out.write(coverage.astype(np.uint8), 1)

print("\nDONE")
print("Static labels :", out_static)
print("Temporal labels:", out_temp)
