import json
from pathlib import Path
import numpy as np
import csv

BASE = Path("results_static_v4")
OUT = Path("frozen_results_v4/static_transfer")
OUT.mkdir(parents=True, exist_ok=True)

ZONES = ["Kogi","Anambra","Sokoto","Borno"]

metrics = {
    "auc": "AUC",
    "ap": "AP",
    "f1_at_0p5": "F1@0.5",
    "brier": "Brier",
    "ece10": "ECE10",
}

R = {}

for src in ZONES:
    p = BASE/src/"results.json"
    x = json.load(open(p))

    R[src] = {}

    for tgt in ZONES:
        seeds = x["targets"][tgt]

        R[src][tgt] = {}

        for key in metrics:
            vals = np.array(
                [
                    float(m[key])
                    for m in seeds.values()
                ],
                dtype=float
            )

            R[src][tgt][key] = {
                "mean": float(vals.mean()),
                "sd": float(vals.std(ddof=1)),
                "values": vals.tolist(),
            }


print("="*112)
print("STATIC V4 — DIRECTIONAL TRANSFER SUMMARY")
print("="*112)

diag_auc = np.array([
    R[z][z]["auc"]["mean"]
    for z in ZONES
])

cross_auc = np.array([
    R[s][t]["auc"]["mean"]
    for s in ZONES
    for t in ZONES
    if s != t
])

print(
    f"\nMean in-domain AUC : "
    f"{diag_auc.mean():.4f}"
)

print(
    f"Mean cross-zone AUC: "
    f"{cross_auc.mean():.4f}"
)

print(
    f"Mean transfer gap  : "
    f"{diag_auc.mean()-cross_auc.mean():.4f}"
)

print("\nSOURCE-LEVEL ZERO-SHOT MEANS")
print("-"*65)

for s in ZONES:
    vals = [
        R[s][t]["auc"]["mean"]
        for t in ZONES
        if t != s
    ]

    print(
        f"{s:10s} "
        f"AUC={np.mean(vals):.4f}"
    )


print("\nTARGET-LEVEL INCOMING ZERO-SHOT MEANS")
print("-"*65)

for t in ZONES:
    vals = [
        R[s][t]["auc"]["mean"]
        for s in ZONES
        if s != t
    ]

    print(
        f"{t:10s} "
        f"AUC={np.mean(vals):.4f}"
    )


print("\nPAIRWISE DIRECTIONAL ASYMMETRY")
print("-"*85)

pairs = []

for i,a in enumerate(ZONES):
    for b in ZONES[i+1:]:

        ab = R[a][b]["auc"]["mean"]
        ba = R[b][a]["auc"]["mean"]

        d = ab-ba

        pairs.append(
            {
                "zone_a": a,
                "zone_b": b,
                "auc_a_to_b": ab,
                "auc_b_to_a": ba,
                "signed_difference": d,
                "absolute_asymmetry": abs(d),
            }
        )

        print(
            f"{a:8s} -> {b:8s}: {ab:.4f}   "
            f"{b:8s} -> {a:8s}: {ba:.4f}   "
            f"|Δ|={abs(d):.4f}"
        )


print("\nSOURCE-IN-DOMAIN → TARGET TRANSFER AUC CHANGE")
print("-"*90)

transfer_rows = []

for s in ZONES:

    own = R[s][s]["auc"]["mean"]

    for t in ZONES:

        if s == t:
            continue

        cross = R[s][t]["auc"]["mean"]
        delta = cross-own

        row = {
            "source": s,
            "target": t,
            "source_in_domain_auc": own,
            "zero_shot_auc": cross,
            "delta_auc": delta,
        }

        transfer_rows.append(row)

        print(
            f"{s:8s} -> {t:8s}: "
            f"{own:.4f} -> {cross:.4f} "
            f"Δ={delta:+.4f}"
        )


with (
    OUT/"directional_asymmetry.csv"
).open("w", newline="") as f:

    w = csv.DictWriter(
        f,
        fieldnames=pairs[0].keys()
    )

    w.writeheader()
    w.writerows(pairs)


with (
    OUT/"transfer_auc_changes.csv"
).open("w", newline="") as f:

    w = csv.DictWriter(
        f,
        fieldnames=transfer_rows[0].keys()
    )

    w.writeheader()
    w.writerows(transfer_rows)


summary = {
    "mean_in_domain_auc":
        float(diag_auc.mean()),

    "mean_cross_zone_auc":
        float(cross_auc.mean()),

    "mean_auc_transfer_gap":
        float(
            diag_auc.mean()
            - cross_auc.mean()
        ),

    "source_cross_zone_mean_auc": {
        s: float(
            np.mean([
                R[s][t]["auc"]["mean"]
                for t in ZONES
                if t != s
            ])
        )
        for s in ZONES
    },

    "target_incoming_mean_auc": {
        t: float(
            np.mean([
                R[s][t]["auc"]["mean"]
                for s in ZONES
                if s != t
            ])
        )
        for t in ZONES
    },
}

json.dump(
    summary,
    open(
        OUT/"static_v4_summary.json",
        "w"
    ),
    indent=2
)

print("\nSaved:")
print(
    OUT/"static_v4_summary.json"
)
print(
    OUT/"directional_asymmetry.csv"
)
print(
    OUT/"transfer_auc_changes.csv"
)
