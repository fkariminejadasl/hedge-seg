"""
Qualitative figure of the paper: labels, thinned mask and exp 9 on the same
val crops.

The four columns are picked by rule, not by eye, so the figure shows the usual
case rather than the best one:

- typical: the crop whose exp 9 F1 at 10 m is closest to the median of all
  val crops
- crowded: the same rule among crops with 7 or more labelled hedges
- tree row: the first crop of the list written by
  exps/probe_treeline_overlap.py, the most unmatched length on a tree row
- campsite: the median rule among the campsite crops of
  exps/probe_recreation_crops.py

Rows: the Top10NL labels, the thinned UNet mask at the best setting of
exps/probe_semseg_baseline.py, and exp 9 at t=0.90. The F1 at 10 m of each
crop is printed in its panel. Writes a JPEG into the paper repository.

    PYTHONPATH=. /home/fatemeh/miniconda3/envs/hedge/bin/python \\
        exps/paper_figure_qualitative.py

Crops chosen (2026-12-08, exp 9 after line NMS at t=0.95), F1 at 10 m of the
thinned mask and of exp 9:

- typical pos_023580: 1 labelled line, mask 33 lines F1 0.00, exp 9 2 lines
  F1 0.69
- crowded pos_020385: 9 labelled, mask 56 lines F1 0.49, exp 9 5 lines F1
  0.49
- tree row pos_027152: 3 labelled, mask 37 lines F1 0.50, exp 9 3 lines F1
  0.38
- campsite pos_015370: 3 labelled, mask 26 lines F1 0.59, exp 9 2 lines F1
  0.55

The 2026-12-07 version, on exp 9 without NMS at t=0.90, chose pos_012092,
pos_006763, pos_012833 and pos_028656.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exps"))

from probe_polyline_pr import load_run, score  # noqa: E402

from hedge_seg.metrics import buffered_length_pr, f1, meters_to_px  # noqa: E402
from hedge_seg.paths import DATA_ROOT  # noqa: E402
from hedge_seg.visualization import CLASS_COLORS  # noqa: E402


def crop_f1(precision, recall):
    return f1(precision, recall) if precision + recall > 0 else 0.0


def closest_to_median(rows):
    values = np.array([r["f1"] for r in rows])
    return rows[int(np.argmin(np.abs(values - np.median(values))))]["stem"]


def pick_crops(rows, cfg):
    by_stem = {r["stem"]: r for r in rows}
    camps = set(Path(cfg["campsite_stems"]).read_text().split())
    tree_ids = Path(cfg["treeline_ids"]).read_text().split()
    tree = next(f"pos_{int(i):06d}" for i in tree_ids if f"pos_{int(i):06d}" in by_stem)
    picks = {
        "Typical": closest_to_median(rows),
        "Crowded": closest_to_median([r for r in rows if r["n_gt"] >= 7]),
        "Tree row": tree,
        "Campsite": closest_to_median([r for r in rows if r["stem"] in camps]),
    }
    assert len(set(picks.values())) == len(picks), picks
    return picks


def mask_lines(stem, cfg):
    data = np.load(Path(cfg["mask_lines_dir"]) / f"{stem}.npz")
    points = data[f"{cfg['mask_setting']}_points"]
    offsets = data[f"{cfg['mask_setting']}_offsets"]
    return [points[a:b] for a, b in zip(offsets[:-1], offsets[1:])]


def main(cfg):
    items = {it["stem"]: it for it in load_run(cfg["run_dir"])}
    rows = score(items.values(), score_thresh=cfg["thresh"])
    for r in rows:
        r["f1"] = crop_f1(r["p10"], r["r10"])
    picks = pick_crops(rows, cfg)
    by_stem = {r["stem"]: r for r in rows}

    radius = meters_to_px(10)
    color = CLASS_COLORS[0]
    row_names = ["Labels (Top10NL)", "Thinned mask", "Ours"]
    fig, axes = plt.subplots(3, len(picks), figsize=cfg["figsize"])
    for col, (name, stem) in enumerate(picks.items()):
        image = np.asarray(Image.open(Path(cfg["image_dir"]) / f"{stem}.png"))
        item = items[stem]
        ours = item["pred"][item["scores"] >= cfg["thresh"]]
        mask = mask_lines(stem, cfg)
        mask_f1 = crop_f1(*buffered_length_pr(mask, list(item["gt"]), radius))
        panels = [
            (list(item["gt"]), None),
            (mask, mask_f1),
            (list(ours), by_stem[stem]["f1"]),
        ]
        print(
            f"{name:<9} {stem}  labels {len(item['gt'])}  mask {len(mask)} lines "
            f"F1 {mask_f1:.2f}  ours {len(ours)} lines F1 {by_stem[stem]['f1']:.2f}"
        )
        for row, (lines, score_f1) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(image)
            for line in lines:
                line = np.asarray(line)
                ax.plot(line[:, 0], line[:, 1], color=color, linewidth=1.4)
            ax.set_xlim(0, image.shape[1])
            ax.set_ylim(image.shape[0], 0)
            ax.set_xticks([])
            ax.set_yticks([])
            if score_f1 is not None:
                ax.text(
                    0.03,
                    0.97,
                    f"F1 {score_f1:.2f}",
                    transform=ax.transAxes,
                    va="top",
                    fontsize=7,
                    bbox=dict(facecolor="white", alpha=0.8, pad=1.5, linewidth=0),
                )
            if row == 0:
                ax.set_title(name, fontsize=9)
            if col == 0:
                ax.set_ylabel(row_names[row], fontsize=9)
    fig.tight_layout(pad=0.3, h_pad=0.3, w_pad=0.3)
    out = Path(cfg["out_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=cfg["dpi"], pil_kwargs={"quality": 90})
    print(f"written {out}")


if __name__ == "__main__":
    root = DATA_ROOT / "pdok_dataset3_polylines"
    cfg = dict(
        # exp 9 ep 45 after line NMS (exps/make_nms_runs.py), at its best cut-off.
        run_dir=root / "inference/9_val_cluster_t0.05_nms",
        thresh=0.95,
        image_dir=DATA_ROOT / "pdok_dataset3/images",
        mask_lines_dir=root / "inference/semseg4_val/lines",
        mask_setting="t0.1_m0",  # best of exps/probe_semseg_baseline.py
        campsite_stems=root / "recreation_crops_val_cluster.txt",
        treeline_ids=root / "treeline_crops_exp9_nms.txt",
        out_path=Path("/home/fatemeh/dev/hedge-geom-paper/fig/qualitative.jpg"),
        figsize=(7.0, 5.5),  # inches; the ICCV text width is about 6.9
        dpi=300,
    )
    main(cfg)
