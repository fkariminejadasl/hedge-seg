"""
How does the best model do in Germany, on land it never saw, against labels
someone else made?

Scores inference runs of scripts/train_detr_unet_polyline.py on the German
trees outside forests (TOF) dataset, built by
scripts/data/build_tof_germany_dataset.py. The labels are the centre lines of
the TOF Linear class: hedgerows and tree lines, woody, at least 3 m tall. That
is closest to the woody line class of exp 10 (Top10NL hedges and tree rows).

The measure is the one of docs/status.md: buffered length precision, recall
and F1, per crop, then averaged over crops (exps/probe_polyline_pr.py). Two
differences from the Dutch val score, both needed:

- Only crops with at least one Linear line are scored. The Dutch crops were
  cut around a hedge, so every val crop has one. These crops are a regular
  grid, and a crop with no line and no drawing would score a perfect 1.0.
  Crops with no line are reported apart, by how much is drawn on them.
- A label line is a piece of a Linear centre line, at most 100 m long, so
  lines per crop counts pieces, not hedges.

Also reports where the drawn length goes, at 10 m: on a label centre line, on
a Linear strip but more than 10 m from its centre line, near another woody
class (forest, patch, single tree), or near nothing labelled. TOF leaves out
woody growth under 3 m, so a low clipped hedge falls in the last group.

Run on the cluster, where the data is, about 35 minutes on one CPU:

    PYTHONPATH=. python exps/probe_tof_germany.py

Results (2026-11-23), 10 m, on the 4,319 crops with a line, each run inferred
at t=0.05 on all 6,400 crops (jobs 29623721 and 29623762):

- Exp 10 (10.pt, one woody class): best F1 0.429 at t=0.60 and 0.70 (t=0.70:
  P 0.305, R 0.726). At the Dutch cut-off t=0.90: P 0.304, R 0.580, F1
  0.399, and F1 0.261 / 0.468 at 5 / 15 m. On the Dutch val crops it scores
  F1 0.722 (P 0.683, R 0.765).
- Exp 9 (9.pt, hedges only): best F1 0.348 at t=0.05 (P 0.247, R 0.592),
  0.197 at t=0.90. It was never taught tree lines, which most of the Linear
  class is.
- The finding carries over, the precision does not. Exp 10 recall skill (real
  minus null) is 0.518 at t=0.70 and peaks at 0.531 at t=0.40, against 0.501
  on the Dutch val crops at t=0.90 (exps/probe_recall_null_model.py). At
  t=0.90 it is 0.426, because fewer lines pass that cut-off here. Exp 9 peaks
  at 0.398 (t=0.05).
- Where exp 10's drawn length lies at t=0.90, all 6,400 crops: 24.9% on a
  label centre line, 5.9% on a Linear strip but off its centre line, 18.2%
  near forest, 3.5% near a patch, 12.6% near a single tree, 35.0% near
  nothing labelled. Against the Linear polygons instead of their centre
  lines, precision is 0.378.
- On the 2,081 crops with no line, exp 10 draws something on every crop,
  464 m per crop on average at t=0.90.
- By region, exp 10 F1 at t=0.90: SH 0.465, NRW_S 0.404, BB 0.375,
  NRW_N 0.333.
- In figures of 6 random crops (exps/probe_tof_germany_figures.py): lines
  across bare harvested fields, along roads and village streets, along forest
  edges, and two lines on one wide strip. Where a tree line is labelled the
  drawn lines sit on it, so the prediction and label frames agree.
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exps"))

from probe_polyline_pr import SWEEP, load_run, report, score  # noqa: E402
from probe_recall_null_model import recall_precision  # noqa: E402

from hedge_seg.metrics import (  # noqa: E402
    PDOK_PIXEL_SIZE_M,
    densify,
    f1,
    macro_average,
    meters_to_px,
    polyline_length,
)
from hedge_seg.paths import DATA_ROOT  # noqa: E402

LINEAR = 3
CLASS_NAMES = {1: "forest", 2: "patch", 3: "linear", 4: "tree"}
PLACES = ("on a centre line", "on a Linear strip", "forest", "patch", "tree")


def kept_lines(item, thresh):
    """The drawn lines of one crop at score cut-off thresh."""
    pred = item["pred"]
    if thresh is not None and item["scores"] is not None:
        pred = pred[item["scores"] >= thresh]
    return pred


def where_drawn(items, run_dir: Path, thresh: float, radius_m: float = 10.0):
    """
    Share of the drawn length that lies in each place, pooled over crops, and
    the per crop precision against the Linear polygons instead of their
    centre lines. Each drawn point stands for the same length, because
    densify spaces the points evenly.
    """
    radius = meters_to_px(radius_m)
    counts = dict.fromkeys(PLACES + ("nothing labelled",), 0)
    polygon_precision = []
    for item in items:
        pred = kept_lines(item, thresh)
        if len(pred) == 0:
            continue
        pts = densify(pred)
        mask = np.load(run_dir / "gt" / f"{item['stem']}.npz")["class_mask"]
        rows = np.clip(np.rint(pts[:, 1]).astype(int), 0, mask.shape[0] - 1)
        cols = np.clip(np.rint(pts[:, 0]).astype(int), 0, mask.shape[1] - 1)

        d_line = np.full(len(pts), np.inf)
        if len(item["gt"]):
            d_line = cKDTree(densify(item["gt"])).query(pts)[0]
        d_strip = np.full(len(pts), np.inf)
        if (mask == LINEAR).any():
            d_strip = ndimage.distance_transform_edt(mask != LINEAR)[rows, cols]
        d_woody = np.full(len(pts), np.inf)
        nearest = np.zeros(len(pts), dtype=np.uint8)
        if (mask > 0).any():
            dist, (ii, jj) = ndimage.distance_transform_edt(
                mask == 0, return_indices=True
            )
            d_woody = dist[rows, cols]
            nearest = mask[ii[rows, cols], jj[rows, cols]]

        on_line = d_line <= radius
        on_strip = ~on_line & (d_strip <= radius)
        near_woody = ~on_line & ~on_strip & (d_woody <= radius)
        counts["on a centre line"] += int(on_line.sum())
        counts["on a Linear strip"] += int(on_strip.sum())
        for k in (1, 2, 4):
            counts[CLASS_NAMES[k]] += int((near_woody & (nearest == k)).sum())
        counts["nothing labelled"] += int((~on_line & ~on_strip & ~near_woody).sum())
        if len(item["gt"]):
            polygon_precision.append(float((d_strip <= radius).mean()))

    total = sum(counts.values())
    shares = {k: v / total for k, v in counts.items()} if total else {}
    return shares, polygon_precision


def null_model(with_line, thresholds, radius_m: float = 10.0, seed: int = 0):
    """
    Recall against each crop's own labels and against another crop's labels,
    as in exps/probe_recall_null_model.py. The lines stay the same, only their
    link to the image is broken, so the gap is the part of the recall that is
    skill rather than luck from drawing many lines. The shuffle stays among
    crops with a line, as the Dutch val crops all have a hedge.
    """
    radius = meters_to_px(radius_m)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(with_line))
    while np.any(order == np.arange(len(with_line))):
        order = rng.permutation(len(with_line))
    gts = [it["gt"] for it in with_line]
    print("    t   pred/img   real R   null R   skill (R - null)")
    for thresh in thresholds:
        preds = [kept_lines(it, thresh) for it in with_line]
        _, real = recall_precision(preds, gts, radius)
        _, null = recall_precision([preds[i] for i in order], gts, radius)
        n_pred = np.mean([len(p) for p in preds])
        print(
            f"  {thresh:4.2f}   {n_pred:7.2f}   {real:6.3f}   {null:6.3f}   "
            f"{real - null:6.3f}"
        )


def drawn_length_m(item, thresh) -> float:
    return sum(polyline_length(line) for line in kept_lines(item, thresh)) * (
        PDOK_PIXEL_SIZE_M
    )


def main(cfg):
    with open(cfg["dataset_root"] / "crops.csv") as f:
        region = {r["stem"]: r["region"] for r in csv.DictReader(f)}
    thresh = cfg["report_thresh"]

    for run_dir in cfg["run_dirs"]:
        run_dir = Path(run_dir)
        items = load_run(run_dir)
        with_line = [it for it in items if len(it["gt"])]
        empty = [it for it in items if not len(it["gt"])]
        print(
            f"=== {run_dir.name}: {len(items)} crops, {len(with_line)} with a "
            f"Linear line, {len(empty)} without; reported at t={thresh} ==="
        )

        rows = score(with_line, score_thresh=thresh)
        n_pred = np.mean([r["n_pred"] for r in rows])
        n_gt = np.mean([r["n_gt"] for r in rows])
        print(f" crops with a line ({n_pred:.2f} pred/img, {n_gt:.2f} gt pieces/img)")
        report(rows, "buffered")

        print(" score threshold sweep, 10 m, crops with a line")
        for swept_thresh in SWEEP:
            swept = score(with_line, score_thresh=swept_thresh)
            swept_pred = np.mean([r["n_pred"] for r in swept])
            report(swept, f"t={swept_thresh:<5} {swept_pred:.2f} pred/img", (10,))

        print(" null model, 10 m, crops with a line")
        null_model(with_line, cfg["null_thresholds"])

        print(" per region, 10 m, crops with a line")
        for name in cfg["regions"]:
            report([r for r in rows if region[r["stem"]] == name], name, (10,))

        drawn = np.array([drawn_length_m(it, thresh) for it in empty])
        print(
            f" crops with no line: something drawn on {(drawn > 0).mean():.1%}, "
            f"{drawn.mean():.0f} m per crop on average"
        )

        shares, polygon_precision = where_drawn(items, run_dir, thresh)
        print(" where the drawn length lies, 10 m, all crops")
        for place, share in shares.items():
            print(f"  {place:<20} {share:.3f}")
        precision = np.mean(polygon_precision)
        recall = macro_average(rows, "r10")
        print(
            f" precision against the Linear polygons instead of their centre "
            f"lines, 10 m: P={precision:.3f} (R={recall:.3f}, "
            f"F1={f1(precision, recall):.3f})"
        )
        print()


if __name__ == "__main__":
    root = DATA_ROOT / "tof_germany"
    cfg = dict(
        dataset_root=root,
        # Inferred at t=0.05 on polylines/all, so the cut-off can be swept.
        run_dirs=[
            root / "inference/10_all_t0.05",  # exp 10, one woody line class
            root / "inference/9_all_t0.05",  # exp 9, hedges only
        ],
        regions=["BB", "NRW_N", "NRW_S", "SH"],
        # The cut-off of both runs on the Dutch val crops. The sweep shows
        # whether it moves in Germany.
        report_thresh=0.90,
        null_thresholds=[0.05, 0.4, 0.7, 0.9],
    )
    main(cfg)
