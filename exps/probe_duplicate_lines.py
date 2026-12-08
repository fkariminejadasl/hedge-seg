"""
How much do duplicate lines inflate the scores, and does suppressing them help?

exps/probe_redundancy.py found that about a third of the length exp 9 draws
lies within 5 m of other drawn length, against 1% for the labels: the model
often draws two lines on one hedge. buffered_length_pr counts both as precise,
and a sum of line length per parcel would count the hedge twice.

This applies line non-maximum suppression, the usual post-processing of DETR
style detectors: lines are taken by score, highest first, and a line is
dropped when at least `nms_cover` of its length lies within `nms_radius_m` of
a line already kept. Then it scores the kept lines like exps/probe_polyline_pr.py
and reports the self-overlap and the drawn length per crop against the
labelled length.

    PYTHONPATH=. /home/fatemeh/miniconda3/envs/hedge/bin/python \\
        exps/probe_duplicate_lines.py

Results (2026-12-08, all 3,098 val crops, t=0.90, NMS at 5 m and 0.5 cover).
F1 at 5 / 10 m, P and R at 10 m, lines per crop, self-overlap within 5 m,
median drawn over labelled length per crop:

- exp 9 raw: 0.581 / 0.721, P 0.710 R 0.733, 3.33, 0.328, 1.36
- exp 9 NMS: 0.562 / 0.704, P 0.696 R 0.711, 2.77, 0.062, 1.04
- exp 11 raw: 0.641 / 0.737, P 0.755 R 0.720, 2.40, 0.355, 1.33
- exp 11 NMS: 0.630 / 0.728, P 0.750 R 0.708, 1.96, 0.175, 1.11
- exp 2 raw: 0.553 / 0.699, P 0.701 R 0.696, 3.23, 0.342, 1.36
- exp 2 NMS: 0.535 / 0.682, P 0.690 R 0.675, 2.70, 0.077, 1.03

So raw, the model draws a third more length than the labels hold, mostly
as a second line on the same hedge. Suppressing those costs about 0.017 F1
at 10 m and brings the drawn length to the labelled length. It cannot fix
the folds of exp 11, which lie within one line: its self-overlap stays at
0.175 and its drawn length at 1.11 times the labels.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exps"))

from probe_polyline_pr import BUFFERS_M, load_run, report  # noqa: E402

from hedge_seg.metrics import (  # noqa: E402
    PDOK_PIXEL_SIZE_M,
    buffered_length_pr,
    densify,
    meters_to_px,
    polyline_length,
    self_overlap,
)
from hedge_seg.paths import DATA_ROOT  # noqa: E402


def line_nms_indices(lines, scores, radius_px, cover):
    """
    Indices of the lines kept, in their original order. Lines are taken by
    score, highest first; one is dropped if `cover` of it lies within
    radius_px of the lines already kept.
    """
    kept, kept_points = [], np.zeros((0, 2))
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        points = densify([lines[i]])
        if len(kept_points):
            d, _ = cKDTree(kept_points).query(points)
            if np.mean(d <= radius_px) >= cover:
                continue
        kept.append(int(i))
        kept_points = np.concatenate([kept_points, points])
    return sorted(kept)


def line_nms(lines, scores, radius_px, cover):
    """The lines kept by line_nms_indices."""
    return [lines[i] for i in line_nms_indices(lines, scores, radius_px, cover)]


def evaluate(items, thresh, nms, cfg):
    rows, overlaps, ratios, n_lines = [], [], [], []
    for item in items:
        keep = item["scores"] >= thresh
        lines, scores = list(item["pred"][keep]), item["scores"][keep]
        if nms and lines:
            lines = line_nms(
                lines, scores, meters_to_px(cfg["nms_radius_m"]), cfg["nms_cover"]
            )
        gt = list(item["gt"])
        row = {"stem": item["stem"], "n_pred": len(lines), "n_gt": len(gt)}
        for buf in BUFFERS_M:
            precision, recall = buffered_length_pr(lines, gt, meters_to_px(buf))
            row[f"p{buf}"] = precision
            row[f"r{buf}"] = recall
        rows.append(row)
        value = self_overlap(lines, meters_to_px(cfg["overlap_m"]))
        if value is not None:
            overlaps.append(value)
        gt_len = sum(polyline_length(g) for g in gt)
        if gt_len > 0:
            ratios.append(sum(polyline_length(x) for x in lines) / gt_len)
        n_lines.append(len(lines))
    return rows, float(np.mean(overlaps)), float(np.median(ratios)), np.mean(n_lines)


def main(cfg):
    for name, (run_dir, thresh) in cfg["runs"].items():
        items = load_run(run_dir)
        for nms in (False, True):
            rows, overlap, ratio, n = evaluate(items, thresh, nms, cfg)
            label = f"{name}, t={thresh}, {'NMS' if nms else 'raw'}"
            print(
                f"=== {label}: {n:.2f} lines/crop, self-overlap {overlap:.3f}, "
                f"drawn/labelled length median {ratio:.2f}"
            )
            report(rows, label)
    print(f"(pixel size {PDOK_PIXEL_SIZE_M} m)")


if __name__ == "__main__":
    root = DATA_ROOT / "pdok_dataset3_polylines"
    cfg = dict(
        runs={
            "exp 9": (root / "inference/9_val_cluster_t0.05", 0.90),
            "exp 11": (root / "inference/best_11_val_t0.05", 0.90),
            "exp 2": (root / "inference/best_2_val_cluster_t0.05", 0.90),
        },
        nms_radius_m=5,
        nms_cover=0.5,
        overlap_m=5,
    )
    main(cfg)
