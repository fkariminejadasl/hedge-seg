"""
How much does the age of the labels hold the score down?

The crops are 2025 photos, but the hedge labels come from Top10NL2023, which
was revised on 2022 photos (exps/probe_image_label_dates.py). Top10NL2025 was
revised on 2024 and 2025 photos. This probe clips the 2025 hedge layer to the
same val crops, with the same functions and cleaning that made the 2023
labels, and scores the same predictions against both years. Nothing is
retrained, so the only change is the label year.

As a check it first rebuilds the 2023 labels from the 2023 shapefile the same
way and compares them with the stored val labels. If they differ, the 2025
labels are not built like the stored ones and the comparison means nothing.

Also reports how much the map itself changed on these crops: hedge length in
each year, and the share of each year's length within 10 m of the other's.

The 2025 labels are written to out_dir, one NPZ per val crop, in the format of
the stored labels (polylines (N, 20, 2), labels, image_size).

    PYTHONPATH=. /home/fatemeh/miniconda3/envs/hedge/bin/python \\
        exps/probe_label_year.py

Results (2026-12-07, exp 9 ep 45, all 3,098 val crops, t=0.90):

- Check: the 2023 labels rebuilt from the shapefile equal the stored val
  labels on all 3,098 crops.
- The map hardly changed. On these crops 2023 holds 6,643 lines, 847.3 km,
  and 2025 holds 6,511 lines, 832.6 km (-1.7%). Per crop, 97.8% of the 2025
  length lies within 10 m of a 2023 line and 99.7% of the 2023 length within
  10 m of a 2025 line. 36 crops have no 2025 hedge.
- Scores do not move. F1 at 5 / 10 / 15 m against 2023: 0.581 / 0.721 /
  0.779; against 2025: 0.578 / 0.716 / 0.773 (P 0.698, R 0.735 at 10 m).

So newer labels would not raise the score: on these crops Top10NL 2025 is
nearly the 2023 map. This does not show that the map matches the ground in
2025, only that a newer edition of it would not change the numbers.
"""

import sys
from pathlib import Path

import numpy as np
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/data"))
sys.path.insert(0, str(ROOT / "exps"))

from convert_pdok_polylines_to_detr_polyline import (  # noqa: E402
    _clean_polylines,
    load_json,
)
from probe_polyline_pr import BUFFERS_M, load_run, report  # noqa: E402

from hedge_seg.metrics import (  # noqa: E402
    PDOK_PIXEL_SIZE_M,
    buffered_length_pr,
    meters_to_px,
    polyline_length,
)
from hedge_seg.paths import DATA_ROOT  # noqa: E402
from hedge_seg.pdok_training_data import (  # noqa: E402
    make_polylines_for_chip,
    prepare_hedge_gdf,
)
from hedge_seg.training_data import lines_in_bbox  # noqa: E402


def build_labels(gdf, label_json, cfg):
    """Clip one layer to one crop and clean it as the stored labels were."""
    data = load_json(label_json)
    size = int(data["chip_size_px"])
    bbox_geom = box(*data["bbox_world"])
    hits = lines_in_bbox(gdf, gdf.sindex, bbox_geom)
    raw = (
        make_polylines_for_chip(hits, bbox_geom, out_size_px=size, min_len_px=10.0)
        if len(hits)
        else []
    )
    kept, _, _ = _clean_polylines(
        raw, cfg["num_points"], cfg["min_length_px"], cfg["closed_eps_px"]
    )
    if not kept:
        return np.zeros((0, cfg["num_points"], 2), dtype=np.float32), size
    polylines = np.asarray(kept, dtype=np.float32)
    polylines[..., 0] = polylines[..., 0].clip(0, size - 1)
    polylines[..., 1] = polylines[..., 1].clip(0, size - 1)
    return polylines, size


def total_length_m(lines):
    return sum(polyline_length(line) for line in lines) * PDOK_PIXEL_SIZE_M


def score_against(items, gts, thresh):
    rows = []
    for item in items:
        pred = item["pred"][item["scores"] >= thresh]
        gt = list(gts[item["stem"]])
        row = {"stem": item["stem"], "n_pred": len(pred), "n_gt": len(gt)}
        for buf in BUFFERS_M:
            precision, recall = buffered_length_pr(pred, gt, meters_to_px(buf))
            row[f"p{buf}"] = precision
            row[f"r{buf}"] = recall
        rows.append(row)
    return rows


def main(cfg):
    items = load_run(cfg["run_dir"])
    stems = [item["stem"] for item in items]
    print(f"{len(stems)} crops from {Path(cfg['run_dir']).name}")

    stored = {s: np.load(Path(cfg["val_dir"]) / f"{s}.npz")["polylines"] for s in stems}
    jsons = {s: Path(cfg["label_json_dir"]) / f"{s}.json" for s in stems}

    print("rebuilding 2023 labels as a check")
    gdf23 = prepare_hedge_gdf(cfg["shp_2023"], "EPSG:28992")
    rebuilt = {s: build_labels(gdf23, jsons[s], cfg)[0] for s in stems}
    same = sum(
        rebuilt[s].shape == stored[s].shape
        and np.allclose(rebuilt[s], stored[s], atol=0.05)
        for s in stems
    )
    print(f"  2023 rebuilt equals stored on {same} of {len(stems)} crops")

    print("building 2025 labels")
    gdf25 = prepare_hedge_gdf(cfg["shp_2025"], "EPSG:28992")
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    labels25 = {}
    for s in stems:
        polylines, size = build_labels(gdf25, jsons[s], cfg)
        labels25[s] = polylines
        np.savez(
            out_dir / f"{s}.npz",
            polylines=polylines,
            labels=np.zeros(len(polylines), dtype=np.int64),
            image_size=np.asarray([size, size], dtype=np.int32),
        )

    len23 = sum(total_length_m(stored[s]) for s in stems)
    len25 = sum(total_length_m(labels25[s]) for s in stems)
    n23 = sum(len(stored[s]) for s in stems)
    n25 = sum(len(labels25[s]) for s in stems)
    print("map change on these crops")
    print(f"  2023: {n23} lines, {len23 / 1000:.1f} km")
    print(f"  2025: {n25} lines, {len25 / 1000:.1f} km ({len25 / len23 - 1:+.1%})")
    radius = meters_to_px(10)
    kept23 = [buffered_length_pr(stored[s], labels25[s], radius) for s in stems]
    print(
        "  per crop, averaged: share of 2025 length within 10 m of 2023 "
        f"{np.mean([p for p, _ in kept23]):.3f}, "
        f"share of 2023 length within 10 m of 2025 "
        f"{np.mean([r for _, r in kept23]):.3f}"
    )
    print(f"  crops with no 2025 hedge: {sum(len(labels25[s]) == 0 for s in stems)}")

    print(f"the same predictions at t={cfg['thresh']}")
    report(score_against(items, stored, cfg["thresh"]), "labels 2023")
    report(score_against(items, labels25, cfg["thresh"]), "labels 2025")


if __name__ == "__main__":
    root = DATA_ROOT / "pdok_dataset3_polylines"
    hedge = Path("/home/fatemeh/Downloads/hedge")
    cfg = dict(
        run_dir=root / "inference/9_val_cluster_t0.05",  # exp 9 ep 45
        thresh=0.90,  # exp 9's operating point
        val_dir=root / "polylines/val",  # the stored 2023 val labels
        label_json_dir=DATA_ROOT / "pdok_dataset3/labels",  # bbox_world per crop
        shp_2023=hedge
        / "Topo10NL2023/Hedges_polylines/Top10NL2023_inrichtingselementen_lijn_heg.shp",
        shp_2025=hedge / "Top10NL2025/Top10NL2025_inrichtingselementen_lijn_heg.shp",
        out_dir=root / "labels_top10nl2025/val",
        # The cleaning of scripts/data/convert_pdok_polylines_to_detr_polyline.py.
        num_points=20,
        min_length_px=40.0,
        closed_eps_px=2.0,
    )
    main(cfg)
