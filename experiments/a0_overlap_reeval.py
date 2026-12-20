#!/usr/bin/env python3
"""A0 - Kogi/Anambra footprint overlap: re-score cross-zone transfer without shared ground.

CPU only, uses the saved zero-shot predictions (no retraining, no GPU).

For every source->target pair whose rasters overlap (same CRS), each target TEST
patch footprint (32x32 px) is tested against
  (a) the source zone's TRAINING blocks   -> 'drop_source_train'
  (b) any part of the source raster       -> 'drop_source_any'
and AUC/AP are recomputed per seed on the remaining patches.

Output: results_revision/A0_overlap/overlap_reeval.json
"""
import numpy as np
from rev_common import (ZONES, SEEDS, HALF, load_rows, split_blocks, raster_profile, make_blocks,
                        load_pred, check_alignment, auc, ap, summarise, outdir, dump)


def patch_boxes(rows, prof):
    """Projected (xmin, xmax, ymin, ymax) of each 32x32 patch footprint."""
    t = prof["transform"]
    out = []
    for r in rows:
        x0 = t.c + (r["col"] - HALF) * t.a
        x1 = t.c + (r["col"] + HALF) * t.a
        y_top = t.f + (r["row"] - HALF) * t.e
        y_bot = t.f + (r["row"] + HALF) * t.e
        out.append((min(x0, x1), max(x0, x1), min(y_top, y_bot), max(y_top, y_bot)))
    return np.array(out)


def block_boxes(zone, prof, ids):
    t = prof["transform"]
    B = make_blocks(prof["H"], prof["W"])
    boxes = []
    for b in ids:
        g = B[b]
        xa, xb = t.c + g["c0"] * t.a, t.c + g["c1"] * t.a
        ya, yb = t.f + g["r0"] * t.e, t.f + g["r1"] * t.e
        boxes.append((min(xa, xb), max(xa, xb), min(ya, yb), max(ya, yb)))
    return np.array(boxes)


def intersects(p, boxes):
    if len(boxes) == 0:
        return np.zeros(len(p), bool)
    hit = np.zeros(len(p), bool)
    for bx in boxes:
        hit |= (p[:, 0] < bx[1]) & (p[:, 1] > bx[0]) & (p[:, 2] < bx[3]) & (p[:, 3] > bx[2])
    return hit


def main():
    prof = {z: raster_profile(z) for z in ZONES}
    od = outdir("A0_overlap")
    res = {}
    for s in ZONES:
        for t in ZONES:
            if s == t or prof[s]["crs"] != prof[t]["crs"]:
                continue
            rows = load_rows(t, "test")
            pb = patch_boxes(rows, prof[t])
            train_boxes = block_boxes(s, prof[s], split_blocks(s)["train"])
            all_boxes = block_boxes(s, prof[s], range(16))
            m_train = intersects(pb, train_boxes)
            m_any = intersects(pb, all_boxes)
            if not m_any.any():
                continue
            lab = np.array([r["label"] for r in rows])
            entry = dict(
                n_test=int(len(rows)),
                n_in_source_train=int(m_train.sum()), pos_in_source_train=int(lab[m_train].sum()),
                n_in_source_any=int(m_any.sum()), pos_in_source_any=int(lab[m_any].sum()),
                by_target_block={int(b): int(sum(1 for r, h in zip(rows, m_any) if h and r["block"] == b))
                                 for b in sorted({r["block"] for r in rows})},
            )
            for name, mask in [("all", np.zeros(len(rows), bool)), ("drop_source_train", m_train), ("drop_source_any", m_any)]:
                keep = ~mask
                aucs, aps = [], []
                for seed in SEEDS:
                    y, p = load_pred(s, t, seed)
                    check_alignment(rows, y, f"{s}->{t} seed {seed}")
                    aucs.append(auc(y[keep], p[keep]))
                    aps.append(ap(y[keep], p[keep]))
                entry[name] = dict(n=int(keep.sum()), n_pos=int(lab[keep].sum()), auc=summarise(aucs), ap=summarise(aps))
            res[f"{s}->{t}"] = entry
            print(f"{s}->{t}: {m_train.sum()} test patches on source-train ground "
                  f"({lab[m_train].sum()} positive); AUC all={entry['all']['auc']['mean']:.4f} "
                  f"drop_train={entry['drop_source_train']['auc']['mean']:.4f} "
                  f"drop_any={entry['drop_source_any']['auc']['mean']:.4f}")
    dump(res, od / "overlap_reeval.json")


if __name__ == "__main__":
    main()
