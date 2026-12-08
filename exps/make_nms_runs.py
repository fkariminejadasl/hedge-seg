"""
Write a copy of each inference run with duplicate lines suppressed.

From 2026-12-08 line non-maximum suppression is part of the model's output:
exps/probe_duplicate_lines.py found that a third of what the model draws is a
second line on the same hedge. This writes `<run>_nms` next to each run, in the
same format (`polylines/` with polylines, scores and labels, `gt/` links to the
same labels), so every probe that reads an inference run works on it as is.

Lines are taken by score, highest first, per class. A line is dropped when at
least `cover` of its length lies within `radius_m` of a line of its class
already kept (`line_nms_indices` in exps/probe_duplicate_lines.py). Applying it to a
run inferred at t=0.05 and thresholding later gives the same lines as
thresholding first: a line above the cut-off can only be suppressed by a line
with a higher score, which is above the cut-off too.

    PYTHONPATH=. /home/fatemeh/miniconda3/envs/hedge/bin/python \\
        exps/make_nms_runs.py
"""

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exps"))

from probe_duplicate_lines import line_nms_indices  # noqa: E402

from hedge_seg.metrics import meters_to_px  # noqa: E402
from hedge_seg.paths import DATA_ROOT  # noqa: E402


def nms_indices(polylines, scores, labels, radius_px, cover):
    keep = []
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        kept = line_nms_indices(polylines[idx], scores[idx], radius_px, cover)
        keep.extend(idx[kept])
    return np.array(sorted(keep), dtype=np.int64)


def make_nms_run(run_dir, cfg):
    run_dir = Path(run_dir)
    out = run_dir.with_name(run_dir.name + "_nms")
    (out / "polylines").mkdir(parents=True, exist_ok=True)
    (out / "gt").mkdir(exist_ok=True)
    radius = meters_to_px(cfg["radius_m"])
    n_in = n_out = 0
    for path in sorted((run_dir / "polylines").glob("*.npz")):
        data = dict(np.load(path))
        polylines = data["polylines"]
        labels = data.get("labels", np.zeros(len(polylines), dtype=np.int64))
        if len(polylines):
            keep = nms_indices(polylines, data["scores"], labels, radius, cfg["cover"])
            for key, value in data.items():
                if hasattr(value, "__len__") and len(value) == len(polylines):
                    data[key] = value[keep]
        n_in += len(polylines)
        n_out += len(data["polylines"])
        np.savez(out / "polylines" / path.name, **data)
        gt = run_dir / "gt" / path.name
        link = out / "gt" / path.name
        if not link.exists():
            target = os.readlink(gt) if gt.is_symlink() else gt.resolve()
            link.symlink_to(target)
    print(f"{run_dir.name}: {n_in} lines -> {n_out} after NMS, written to {out}")


def main(cfg):
    for run_dir in cfg["run_dirs"]:
        make_nms_run(run_dir, cfg)


if __name__ == "__main__":
    root = DATA_ROOT / "pdok_dataset3_polylines/inference"
    tree = DATA_ROOT / "pdok_dataset3_tree_polylines/inference"
    cfg = dict(
        run_dirs=[
            root / "1_150_val_cluster_t0.05",
            root / "best_2_val_cluster_t0.05",
            root / "3_val_cluster_t0.05",
            root / "best_6_val_cluster_t0.05",
            root / "best_7_val_cluster_t0.05",
            root / "8_val_cluster_t0.05",
            root / "9_val_cluster_t0.05",
            root / "best_11_val_t0.05",
            tree / "best_4_val_t0.05",
            tree / "best_5_val_t0.05",
            tree / "9_val_t0.05",
            tree / "10_val_t0.05",
        ],
        radius_m=5,
        cover=0.5,
    )
    main(cfg)
