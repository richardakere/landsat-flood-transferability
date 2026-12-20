"""Read-only environment and input-layout inventory; no training, hashing large rasters or downloads."""
import argparse
import importlib.metadata as md
import json
import platform
from pathlib import Path

ZONES=("Anambra","Borno","Kogi","Sokoto")
DISTS=("torch","numpy","scikit-learn","scipy","rasterio","affine","geopandas","pandas","cartopy",
       "matplotlib","pysheds","xgboost","huggingface-hub","threadpoolctl","timm","einops")
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--project",type=Path,default=Path("/data/workzone/akere/Project"))
args=p.parse_args()
root=args.project
versions={}
for n in DISTS:
    try:versions[n]=md.version(n)
    except md.PackageNotFoundError:versions[n]=None
data={}
for z in ZONES:
    counts={str(y):len(list((root/"data_v4_clean"/z).glob(f"{z}_{y}_bands16_v4clean*.tif"))) for y in range(2000,2025)}
    expected=2 if z=="Kogi" else 1
    data[z]={
        "annual_years_complete":sum(v==expected for v in counts.values()),
        "expected_years":25,
        "static_patch_index":(root/"patch_index_v4"/f"static_centres_{z}.csv").is_file(),
        "aligned_terrain":(root/"terrain_v4"/f"{z}_terrain_v4.tif").is_file(),
        "aligned_static_labels":(root/"labels_v4"/f"{z}_GFD_flood_label.tif").is_file(),
        "complete_cache_splits":sum(all((root/"bench_cache"/f"{z}_{s}{suffix}.npy").is_file() for suffix in ("","_y","_dist_km")) for s in ("train","val","test")),
    }
print(json.dumps({"python":platform.python_version(),"packages":versions,
                  "project_exists":root.is_dir(),"inputs":data},indent=2))
