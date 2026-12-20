"""Replay the archived comparisons and optionally render all 20 figures."""
import argparse
import csv
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def select(table, **where):
    matches = [r for r in rows(table) if all(r[k] == v for k, v in where.items())]
    if len(matches) != 1:
        raise ValueError(f"{table} {where} yielded {len(matches)} rows")
    return matches[0]


def close(actual, expected):
    if not math.isclose(float(actual), float(expected), abs_tol=1e-9, rel_tol=1e-9):
        raise ValueError(f"Mismatch {actual} vs {expected}")


def replay():
    for script in ["analysis/contrasts.py", "analysis/spatial.py", "figures/audit.py"]:
        subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, check=True)
    for pair, overall, near in [("S", .0376157693467, .0219028838255),
                                ("fixed", .0347430773968, .00509361442184),
                                ("source", .0034077260498, .00239042232427)]:
        row = select("outputs/sensitivity.csv", pair=pair, subset="all")
        close(row["gap_auc"], overall)
        close(row["gap_hard2km"], near)
        print(f"{pair:8s}  AUC gap {overall:.6f}    within 2 km {near:.6f}")
    summary = rows("outputs/spatial/joint_deletion.csv")
    for row in summary:
        plotted = select("figures/data/F10_sensitivity.csv", metric=row["metric"],
                         target=row["target"], block=row["block"])
        for col in ["removed_positive", "removed_negative", "macro_before","macro_after"]:
            if row[col] or plotted[col]:
                close(row[col], plotted[col])
    for period in ("original", "historical"):
        a = select("figures/data/follow/sensitivity.csv", period=period,
                   rule="selected", omit_target="none")
        b = select("figures/data/follow/"+period+"_summary.csv", model="vit_S", rule="local_F1_50")
        print(f"{period:10s}  AUC gap {float(a['gap_auc']):.6f}    local F1 {float(b['f1']):.6f}")
    # Validate the final ISPRS distance analysis using the archived run-level data.
    distance = ROOT/"analysis/distance"
    subprocess.run([sys.executable, "verify_tables.py"], cwd=distance, check=True)
    # Cross-check the scores supplying the final manuscript's Figure 5.
    import pandas as pd
    for name in ("means.csv","intervals.csv","by_seed.csv","elevation_means.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(distance/"results"/name),
                                      pd.read_csv(ROOT/"figures/data/distance"/name))
    for name in ("directions.csv", "sensitivity.csv", "seed_means.csv"):
        # The separate final Table S22/S23 export uses identical aggregation.
        expected = pd.read_csv(ROOT/"analysis/sensitivity"/name)
        actual = pd.read_csv(ROOT/"outputs"/name)
        pd.testing.assert_frame_equal(actual.sort_index(axis=1), expected.sort_index(axis=1),
                                      check_exact=False, atol=1e-10, rtol=1e-10)
    print("Replay passed. See outputs/ for contrasts and spatial checks.")



if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all validation checks execute.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true", help="also rebuild the gallery and 20 figures")
    parser.add_argument("--inputs",type=Path,help="recompute the distance analysis with an unpacked private test export")
    parser.add_argument("--distance-output",type=Path,default=ROOT/"outputs/distance_recomputed")
    args = parser.parse_args()
    replay()
    if args.inputs:
        cwd=ROOT/"analysis/distance"
        inputs=args.inputs.resolve()
        output=args.distance_output.resolve()
        subprocess.run([sys.executable,"run_analysis.py",str(inputs),str(output)],cwd=cwd,check=True)
        subprocess.run([sys.executable,"verify_tables.py",str(output)],cwd=cwd,check=True)
        import pandas as pd
        for reference in sorted((cwd/"results").glob("*.csv")):
            pd.testing.assert_frame_equal(pd.read_csv(output/reference.name),pd.read_csv(reference),
                                          check_exact=False,rtol=1e-10,atol=1e-10)
        print("All 14 distance output CSVs match the archived results.")
    if args.figures:
        subprocess.run([sys.executable, str(ROOT/"figures/make_figures.py")], cwd=ROOT, check=True)
        subprocess.run([sys.executable,str(ROOT/"figures/graphical_abstract.py")],cwd=ROOT/"figures",check=True)
