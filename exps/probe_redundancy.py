"""
How much of the matched line length is drawn twice?

buffered_length_pr scores length within r of a label, so a line that folds
back over a hedge, or two lines on one hedge, count as precise. Exp 11 (the
box loss) raised F1 that way (exp 11 entry of docs/experiments_log.md). This
probe reports the redundancy of Wiedemann et al. (1998),
`buffered_length_redundancy` in hedge_seg/metrics.py, for every run of the
paper's tables, at the threshold the tables use, averaged over the crops where
any predicted length is matched.

As a check, the labels scored against themselves must give 0.

    PYTHONPATH=. /home/fatemeh/miniconda3/envs/hedge/bin/python \\
        exps/probe_redundancy.py

Results (2026-12-08, all 3,098 val crops). Redundancy at 5 / 10 m,
self-overlap within 5 m, lines per crop:

- labels against themselves: 0 / 0 (the check), self-overlap 0.010, 2.14
- thinned mask: -0.128 / -0.235, 0.238, 15.7
- exp 1: 0.105 / 0.102, 0.168, 2.26 (t=0.95)
- exp 2: 0.213 / 0.225, 0.342, 3.23; exps 4 to 8 alike, 0.195 to 0.215 at
  10 m and 0.278 to 0.322 self-overlap
- exp 3 (focal): -0.002 / -0.040, 0.022, 1.58 (t=0.40)
- exp 9: 0.200 / 0.199, 0.328, 3.33
- exp 11 (box loss): 0.229 / 0.248, 0.355, 2.40

Redundancy is not clean here. A line that ends in the middle of a hedge
leaves up to r of label matched beyond its end, so many short lines push it
below 0 (the thinned mask) and fewer, longer lines push it up (exp 11).
Self-overlap needs no labels and reads directly: a third of what exp 9 draws
lies within 5 m of other drawn length, against 1% for the labels. Most of it
is two lines on one hedge (exps/probe_duplicate_lines.py).
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exps"))

from probe_polyline_pr import load_run  # noqa: E402

from hedge_seg.metrics import (  # noqa: E402
    buffered_length_redundancy,
    meters_to_px,
    self_overlap,
)
from hedge_seg.paths import DATA_ROOT  # noqa: E402


def redundancy_rows(pairs, buffers_m):
    """pairs: (pred lines, gt lines) per crop. Mean over crops with a match."""
    out = {}
    for buf in buffers_m:
        values = [
            buffered_length_redundancy(pred, gt, meters_to_px(buf))
            for pred, gt in pairs
        ]
        values = [v for v in values if v is not None]
        out[buf] = (float(np.mean(values)), len(values))
    return out


def run_pairs(run_dir, thresh, class_id):
    pairs = []
    for item in load_run(run_dir):
        keep = item["scores"] >= thresh
        gt = item["gt"]
        if class_id is not None:
            keep &= item["pred_labels"] == class_id
            gt = gt[item["gt_labels"] == class_id]
        pairs.append((list(item["pred"][keep]), list(gt)))
    return pairs


def mask_pairs(cfg):
    pairs = []
    key = cfg["mask_setting"]
    for path in sorted(Path(cfg["mask_lines_dir"]).glob("*.npz")):
        data = np.load(path)
        points, offsets = data[f"{key}_points"], data[f"{key}_offsets"]
        lines = [points[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
        gt = np.load(Path(cfg["gt_dir"]) / path.name)["polylines"]
        pairs.append((lines, list(gt)))
    return pairs


def overlap_and_count(pairs, radius_m):
    """Mean self_overlap of the drawn lines, and lines per crop."""
    values = [self_overlap(pred, meters_to_px(radius_m)) for pred, _ in pairs]
    values = [v for v in values if v is not None]
    return float(np.mean(values)), float(np.mean([len(p) for p, _ in pairs]))


def report(name, result, overlap):
    cells = "  ".join(
        f"red. {buf} m {value:+.3f} (n={n})" for buf, (value, n) in result.items()
    )
    print(f"  {name:<34} {cells}  overlap {overlap[0]:.3f}  lines {overlap[1]:.2f}")


def main(cfg):
    buffers = cfg["buffers_m"]
    r = cfg["overlap_m"]
    print(
        "redundancy (mean over crops with matched length), self-overlap within "
        f"{r} m (mean over crops with drawn length), lines per crop"
    )
    gt_pairs = [(list(gt), list(gt)) for _, gt in mask_pairs(cfg)]
    report(
        "labels against themselves (check)",
        redundancy_rows(gt_pairs, buffers),
        overlap_and_count(gt_pairs, r),
    )
    pairs = mask_pairs(cfg)
    report(
        "thinned mask (best setting)",
        redundancy_rows(pairs, buffers),
        overlap_and_count(pairs, r),
    )
    for name, (run_dir, thresh, class_id) in cfg["runs"].items():
        pairs = run_pairs(run_dir, thresh, class_id)
        report(
            f"{name}, t={thresh}",
            redundancy_rows(pairs, buffers),
            overlap_and_count(pairs, r),
        )


if __name__ == "__main__":
    root = DATA_ROOT / "pdok_dataset3_polylines"
    tree = DATA_ROOT / "pdok_dataset3_tree_polylines"
    cfg = dict(
        buffers_m=(5, 10),
        overlap_m=5,  # self_overlap radius; min_gap is 3 times it, 15 m
        gt_dir=root / "polylines/val",
        mask_lines_dir=root / "inference/semseg4_val/lines",
        mask_setting="t0.1_m0",  # best of exps/probe_semseg_baseline.py
        # name: (inference run, threshold of the paper's table, class or None).
        # The two-class runs are scored hedge against hedge, as in Tab. 2.
        runs={
            "exp 1, 5k crops": (root / "inference/1_150_val_cluster_t0.05", 0.95, None),
            "exp 2, frozen": (root / "inference/best_2_val_cluster_t0.05", 0.90, None),
            "exp 3, focal": (root / "inference/3_val_cluster_t0.05", 0.40, None),
            "exp 4, trees + lidar": (tree / "inference/best_4_val_t0.05", 0.90, 0),
            "exp 5, trees": (tree / "inference/best_5_val_t0.05", 0.90, 0),
            "exp 6, lidar": (root / "inference/best_6_val_cluster_t0.05", 0.90, None),
            "exp 7, seed": (root / "inference/best_7_val_cluster_t0.05", 0.90, None),
            "exp 8, 90 epochs": (root / "inference/8_val_cluster_t0.05", 0.90, None),
            "exp 9, ours": (root / "inference/9_val_cluster_t0.05", 0.90, None),
            "exp 11, box loss": (root / "inference/best_11_val_t0.05", 0.90, None),
        },
    )
    main(cfg)
