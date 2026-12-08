"""
Every number of the paper's tables and analyses, with line NMS, in one run.

From 2026-12-08 the model's output includes line non-maximum suppression
(exps/make_nms_runs.py writes `<run>_nms` next to each inference run). This
scores those runs as the paper reports them:

- Tab. 1: the thinned-mask baseline, raw and with the same NMS ranked by line
  length, exp 1 and exp 9
- Tab. 2: the ablations, exps 1 to 9 and 11, hedge against hedge
- Tab. 3: woody lines, every line against both label layers, exps 9, 5, 10
- Sec. 4.2 and 4.4: the recall null model (exps/probe_recall_null_model.py)
- Sec. 4.3: lines per crop and coverage at t=0.05, exp 2 against exp 9
- Sec. 4.5: crowding and campsites, tree rows (exps/probe_treeline_overlap.py),
  the score (exps/probe_score_quality.py) and the label year
  (exps/probe_label_year.py), all on exp 9

Each run is scored at its own best threshold at 10 m, from the sweep of
exps/probe_polyline_pr.py, and also gets the self-overlap within 5 m and the
median drawn over labelled length per crop (exps/probe_duplicate_lines.py).

    PYTHONPATH=. /home/fatemeh/miniconda3/envs/hedge/bin/python \\
        exps/paper_tables.py

Results: in the probe output kept as
`pdok_dataset3_polylines/paper_tables_nms.txt`, summarised in
docs/status.md.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exps"))

import probe_label_year  # noqa: E402
import probe_recall_null_model  # noqa: E402
import probe_score_quality  # noqa: E402
import probe_treeline_overlap  # noqa: E402
from probe_duplicate_lines import line_nms  # noqa: E402
from probe_polyline_pr import (  # noqa: E402
    BUFFERS_M,
    GT_BUCKETS,
    SWEEP,
    load_run,
    score,
)

from hedge_seg.metrics import (  # noqa: E402
    buffered_length_pr,
    f1,
    macro_average,
    meters_to_px,
    polyline_length,
    self_overlap,
)
from hedge_seg.paths import DATA_ROOT  # noqa: E402


def f1_at(rows, buf):
    return f1(macro_average(rows, f"p{buf}"), macro_average(rows, f"r{buf}"))


def best_threshold(items, class_id):
    return max(SWEEP, key=lambda t: f1_at(score(items, t, class_id=class_id), 10))


def shape_stats(pairs, overlap_m):
    """Mean self-overlap of the drawn lines, median drawn/labelled length."""
    overlaps = [self_overlap(p, meters_to_px(overlap_m)) for p, _ in pairs]
    overlaps = [v for v in overlaps if v is not None]
    ratios = []
    for pred, gt in pairs:
        gt_len = sum(polyline_length(g) for g in gt)
        if gt_len > 0:
            ratios.append(sum(polyline_length(p) for p in pred) / gt_len)
    return float(np.mean(overlaps)), float(np.median(ratios))


def pairs_of(items, t, class_id):
    out = []
    for item in items:
        keep = item["scores"] >= t
        gt = item["gt"]
        if class_id is not None:
            keep &= item["pred_labels"] == class_id
            gt = gt[item["gt_labels"] == class_id]
        out.append((list(item["pred"][keep]), list(gt)))
    return out


def print_row(name, t, rows, pairs, cfg):
    overlap, ratio = shape_stats(pairs, cfg["overlap_m"])
    n = np.mean([r["n_pred"] for r in rows])
    p10, r10 = macro_average(rows, "p10"), macro_average(rows, "r10")
    f1s = " / ".join(f"{f1_at(rows, b):.3f}" for b in BUFFERS_M)
    print(
        f"  {name:<28} t={t:<5} P {p10:.3f} R {r10:.3f} F1 5/10/15 {f1s}  "
        f"lines {n:.2f}  overlap {overlap:.3f}  drawn/labelled {ratio:.2f}"
    )


def score_run(name, run_dir, class_id, cfg, t=None):
    items = load_run(run_dir)
    t = best_threshold(items, class_id) if t is None else t
    rows = score(items, t, class_id=class_id)
    print_row(name, t, rows, pairs_of(items, t, class_id), cfg)
    return items, rows, t


def score_lines(pairs):
    rows = []
    for k, (pred, gt) in enumerate(pairs):
        row = {"stem": str(k), "n_pred": len(pred), "n_gt": len(gt)}
        for buf in BUFFERS_M:
            precision, recall = buffered_length_pr(pred, gt, meters_to_px(buf))
            row[f"p{buf}"] = precision
            row[f"r{buf}"] = recall
        rows.append(row)
    return rows


def mask_baseline(cfg):
    key = cfg["mask_setting"]
    raw, nms = [], []
    for path in sorted(Path(cfg["mask_lines_dir"]).glob("*.npz")):
        data = np.load(path)
        points, offsets = data[f"{key}_points"], data[f"{key}_offsets"]
        lines = [points[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
        gt = list(np.load(Path(cfg["gt_dir"]) / path.name)["polylines"])
        raw.append((lines, gt))
        lengths = np.array([polyline_length(x) for x in lines])
        kept = (
            line_nms(lines, lengths, meters_to_px(cfg["nms_radius_m"]), 0.5)
            if lines
            else []
        )
        nms.append((kept, gt))
    for name, pairs in (("thinned mask, raw", raw), ("thinned mask, NMS", nms)):
        print_row(name, cfg["mask_setting"], score_lines(pairs), pairs, cfg)


def main(cfg):
    root, tree = cfg["root"], cfg["tree"]
    hedge = lambda name: root / f"inference/{name}_nms"  # noqa: E731
    woody = lambda name: tree / f"inference/{name}_nms"  # noqa: E731

    print("=== Tab. 1, hedge map, 10 m")
    mask_baseline(cfg)
    score_run("exp 1, frozen, 5k", hedge("1_150_val_cluster_t0.05"), None, cfg)
    items9, rows9, t9 = score_run(
        "exp 9, ours", hedge("9_val_cluster_t0.05"), None, cfg
    )

    print("=== Tab. 2, ablations, hedge against hedge")
    ablations = [
        ("(a) exp 2, frozen", hedge("best_2_val_cluster_t0.05"), None),
        ("(b) exp 7, seed", hedge("best_7_val_cluster_t0.05"), None),
        ("(c) exp 1, 5k, 150 ep", hedge("1_150_val_cluster_t0.05"), None),
        ("(d) exp 8, 90 epochs", hedge("8_val_cluster_t0.05"), None),
        ("(e) exp 3, focal", hedge("3_val_cluster_t0.05"), None),
        ("(f) exp 5, tree rows", woody("best_5_val_t0.05"), 0),
        ("(g) exp 6, lidar", hedge("best_6_val_cluster_t0.05"), None),
        ("(h) exp 4, trees + lidar", woody("best_4_val_t0.05"), 0),
        ("(i) exp 9, ours", hedge("9_val_cluster_t0.05"), None),
        ("(j) exp 11, box loss", hedge("best_11_val_t0.05"), None),
    ]
    for name, run_dir, class_id in ablations:
        score_run(name, run_dir, class_id, cfg)

    print("=== data size at t=0.95, exp 1 against exp 2")
    score_run("exp 1, 5k", hedge("1_150_val_cluster_t0.05"), None, cfg, t=0.95)
    score_run("exp 2, 27k", hedge("best_2_val_cluster_t0.05"), None, cfg, t=0.95)

    print("=== Sec. 4.3, lines per crop and coverage at t=0.05")
    score_run("exp 2", hedge("best_2_val_cluster_t0.05"), None, cfg, t=0.05)
    score_run("exp 9", hedge("9_val_cluster_t0.05"), None, cfg, t=0.05)

    print("=== Tab. 3, woody lines, every line against both layers")
    score_run("exp 9, hedges only", woody("9_val_t0.05"), None, cfg)
    score_run("exp 5, two classes pooled", woody("best_5_val_t0.05"), None, cfg)
    score_run("exp 10, one woody class", woody("10_val_t0.05"), None, cfg)

    print(f"=== Sec. 4.5, exp 9 at t={t9}, by labelled lines per crop, 10 m")
    for lo, hi in GT_BUCKETS:
        sub = [r for r in rows9 if lo <= r["n_gt"] <= hi]
        print(
            f"  gt {lo}-{hi if hi < 1000 else '+'}: n={len(sub)} "
            f"P {macro_average(sub, 'p10'):.3f} R {macro_average(sub, 'r10'):.3f} "
            f"F1 {f1_at(sub, 10):.3f}"
        )
    camps = set(Path(cfg["campsite_stems"]).read_text().split())
    for name, keep in (("campsites", True), ("the rest", False)):
        sub = [r for r in rows9 if (r["stem"] in camps) == keep]
        print(f"  {name}: n={len(sub)} F1 10 m {f1_at(sub, 10):.3f}")

    print(f"=== null model, t=0.05 and t={t9}")
    probe_recall_null_model.main(
        dict(
            run_dirs=[woody("9_val_t0.05"), woody("10_val_t0.05")],
            classes={0: "hedge"},
            buffer_m=10,
            thresholds=sorted({0.05, t9}),
            seed=0,
        )
    )

    print("=== tree rows")
    probe_treeline_overlap.main(
        dict(
            run_dir=hedge("9_val_cluster_t0.05"),
            hedge_shp="Hedges_polylines/Top10NL2023_inrichtingselementen_lijn_heg.shp",
            treeline_shp="Treelines_polylines/"
            "Top10NL2023_inrichtingselementen_lijn_bomenrij.shp",
            score_thresh=t9,
            buffer_m=10,
            n_crops=None,
            seed=0,
            n_ids=40,
            out_path=root / "treeline_crops_exp9_nms.txt",
        )
    )

    print("=== score quality")
    probe_score_quality.main(
        dict(
            run_dirs=[hedge("9_val_cluster_t0.05")],
            buffer_m=10,
            min_cov=0.8,
            thresholds=[0.05, 0.50, 0.80, 0.90, 0.95, 0.98],
        )
    )

    print("=== label year")
    hedge_dir = Path("/home/fatemeh/Downloads/hedge")
    probe_label_year.main(
        dict(
            run_dir=hedge("9_val_cluster_t0.05"),
            thresh=t9,
            val_dir=root / "polylines/val",
            label_json_dir=DATA_ROOT / "pdok_dataset3/labels",
            shp_2023=hedge_dir / "Topo10NL2023/Hedges_polylines/"
            "Top10NL2023_inrichtingselementen_lijn_heg.shp",
            shp_2025=hedge_dir
            / "Top10NL2025/Top10NL2025_inrichtingselementen_lijn_heg.shp",
            out_dir=root / "labels_top10nl2025/val",
            num_points=20,
            min_length_px=40.0,
            closed_eps_px=2.0,
        )
    )


if __name__ == "__main__":
    root = DATA_ROOT / "pdok_dataset3_polylines"
    cfg = dict(
        root=root,
        tree=DATA_ROOT / "pdok_dataset3_tree_polylines",
        gt_dir=root / "polylines/val",
        mask_lines_dir=root / "inference/semseg4_val/lines",
        mask_setting="t0.1_m0",  # best of exps/probe_semseg_baseline.py
        campsite_stems=root / "recreation_crops_val_cluster.txt",
        nms_radius_m=5,
        overlap_m=5,
    )
    main(cfg)
