"""
Qualitative figure of the paper: labels, thinned mask and exp 9 on the same
val crops.

The four columns are picked by rule, not by eye: in each group, the crop at
the `percentile`-th percentile of exp 9's F1 at 10 m (75 since 2026-12-09, so
better than typical but not the best):

- rural: all crops outside campsites
- bent hedges: rural crops with a label of straightness under `bent_below`
- crowded: crops with 7 or more labelled hedges
- campsite: the campsite crops of exps/probe_recreation_crops.py

Rows: the Top10NL labels, the thinned UNet mask at the best setting of
exps/probe_semseg_baseline.py, and exp 9 after line NMS at t=0.95. The F1 at
10 m of each crop is printed in its panel. Writes a JPEG into the paper
repository. exps/figure_exp9_vs_exp11.py uses the same rule.

    PYTHONPATH=. /home/fatemeh/miniconda3/envs/hedge/bin/python \
        exps/paper_figure_qualitative.py

Crops chosen (2026-12-09, 75th percentile), F1 at 10 m of the thinned mask
and of exp 9:

- rural pos_007606: 1 labelled line, mask 7 lines F1 0.36, exp 9 2 lines
  F1 0.88
- bent hedges pos_027617: 2 labelled, mask 20 lines F1 0.61, exp 9 1 line
  F1 0.73
- crowded pos_006471: 8 labelled, mask 31 lines F1 0.73, exp 9 5 lines F1
  0.64
- campsite pos_015507: 6 labelled, mask 35 lines F1 0.45, exp 9 6 lines F1
  0.72

Earlier versions used the median crop of each group and a tree row column:
on 2026-12-08 (after NMS) pos_023580, pos_020385, pos_027152, pos_015370; on
2026-12-07 (without NMS) pos_012092, pos_006763, pos_012833, pos_028656.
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

from hedge_seg.metrics import (  # noqa: E402
    buffered_length_pr,
    f1,
    meters_to_px,
    straightness,
)
from hedge_seg.paths import DATA_ROOT  # noqa: E402
from hedge_seg.visualization import CLASS_COLORS  # noqa: E402


def crop_f1(precision, recall):
    return f1(precision, recall) if precision + recall > 0 else 0.0


def at_percentile(rows, q, taken):
    """The crop whose F1 is closest to the q-th percentile of rows, not taken."""
    values = np.array([r["f1"] for r in rows])
    target = np.percentile(values, q)
    for i in np.argsort(np.abs(values - target), kind="stable"):
        if rows[i]["stem"] not in taken:
            return rows[i]["stem"]
    raise ValueError("no crop left")


def add_bent(rows, items, cfg):
    """Mark the crops whose labels hold a clearly bent hedge."""
    for r in rows:
        gt = items[r["stem"]]["gt"]
        r["bent"] = any(straightness(g) < cfg["bent_below"] for g in gt)


def pick_crops(rows, cfg):
    """One crop per group, at the q-th percentile of our F1 in that group."""
    camps = set(Path(cfg["campsite_stems"]).read_text().split())
    groups = {
        "Rural": [r for r in rows if r["stem"] not in camps],
        "Bent hedges": [r for r in rows if r["bent"] and r["stem"] not in camps],
        "Crowded": [r for r in rows if r["n_gt"] >= 7],
        "Campsite": [r for r in rows if r["stem"] in camps],
    }
    picks = {}
    for name, group in groups.items():
        picks[name] = at_percentile(group, cfg["percentile"], set(picks.values()))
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
    add_bent(rows, items, cfg)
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
        # One crop per group at this percentile of our F1: better than typical,
        # not the single best. Bent: a label with straightness under bent_below.
        percentile=75,
        bent_below=0.85,
        out_path=Path("/home/fatemeh/dev/hedge-geom-paper/fig/qualitative.jpg"),
        figsize=(7.0, 5.5),  # inches; the ICCV text width is about 6.9
        dpi=300,
    )
    main(cfg)
