from pathlib import Path
import rasterio
import numpy as np

ROOT = Path("/data/workzone/akere/Project")
ZONES = ["Kogi", "Anambra", "Sokoto", "Borno"]

for z in ZONES:
    paths = {
        "static": ROOT/"labels_v4"/f"{z}_GFD_flood_label.tif",
        "pre": ROOT/"labels_temporal_v4/GFD_labels"/f"{z}_GFD_pre2012.tif",
        "post": ROOT/"labels_temporal_v4/GFD_labels"/f"{z}_GFD_post2012.tif",
    }

    arrays = {}

    print("\n" + "="*100)
    print(z)
    print("="*100)

    for name, p in paths.items():
        with rasterio.open(p) as s:
            a = s.read(1)
            arrays[name] = a

            valid = a != 255
            vals = np.unique(a[valid])

            print(
                f"{name:7s} "
                f"CRS={s.crs} "
                f"shape={s.height}x{s.width} "
                f"valid={valid.mean()*100:.6f}% "
                f"positive={(a==1).sum():,} "
                f"values={vals.tolist()}"
            )

    valid = (
        (arrays["static"] != 255) &
        (arrays["pre"] != 255) &
        (arrays["post"] != 255)
    )

    static = arrays["static"][valid] == 1
    pre = arrays["pre"][valid] == 1
    post = arrays["post"][valid] == 1

    union = pre | post
    inter = pre & post

    print("pre ∩ post        :", f"{inter.sum():,}")
    print("pre ∪ post        :", f"{union.sum():,}")
    print("static == union   :", np.array_equal(static, union))
    print("static XOR union  :", f"{np.count_nonzero(static ^ union):,}")

    if not np.array_equal(static, union):
        raise SystemExit(f"FAIL: {z} static != pre|post")

print("\nFINAL RESULT: ALL V4 LABELS PASS")
