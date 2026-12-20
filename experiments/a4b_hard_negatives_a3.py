import numpy as np
from rev_common import ZONES, SEEDS, LABELS, OUT, load_rows, check_alignment, auc, summarise, outdir, dump
from a4_hard_negatives_and_distance import dist_to_flood
CONDS = ["zeroshot", "target_scale", "adabn", "both"]
od = outdir("A4b_hard_negatives_A3"); out = {}
for t in ZONES:
    D = dist_to_flood(LABELS / f"{t}_GFD_flood_label.tif")
    rows = load_rows(t, "test")
    d = np.array([D[r["row"], r["col"]] for r in rows]); lab = np.array([r["label"] for r in rows])
    keep = (lab == 1) | (d <= 2)
    for s in ZONES:
        if s == t:
            continue
        for c in CONDS:
            v = []
            for seed in SEEDS:
                z = np.load(OUT / "A3_label_free" / f"pred_{c}_{s}_to_{t}_seed{seed}.npz")
                check_alignment(rows, z["y"].astype(int), f"{c} {s}->{t}")
                v.append(auc(z["y"][keep], z["p"][keep]))
            out.setdefault(f"{s}->{t}", {})[c] = summarise(v)
        print(f"{s:8s}->{t:8s}", "  ".join(f"{c}={out[f'{s}->{t}'][c]['mean']:.4f}" for c in CONDS))
    del D
dump(out, od / "summary.json")
