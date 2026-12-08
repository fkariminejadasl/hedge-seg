"""
Figure: what the box loss does to the lines, exp 9 against exp 11.

Exp 11 is exp 9 with the box loss on (`best_11.pt`, epoch 40). It scores a
higher length F1 than exp 9 but its lines are far more bent than the labels
(exp 11 entry of docs/experiments_log.md). This draws the labels, exp 9 and
exp 11 at t=0.90 on the four val crops of exps/paper_figure_qualitative.py,
picked by the same rule, with every predicted point marked, so a line that
folds back on itself shows.

    PYTHONPATH=. /home/fatemeh/miniconda3/envs/hedge/bin/python \\
        exps/figure_exp9_vs_exp11.py

Seen (2026-12-08, after line NMS, exp 9 at t=0.95 and exp 11 at t=0.90, on
the crops the qualitative figure picks from the NMS run): exp 11 zigzags and
runs back and forth over the same hedge on the crowded crop pos_020385 and
the campsite crop pos_015370. Per crop F1 at 10 m, exp 9 against exp 11:
0.69 / 0.86, 0.49 / 0.44, 0.38 / 0.71, 0.55 / 0.39. Before NMS, on the
earlier crops, the folds showed most on the tree row crop pos_012833. Writes
the paper's supplementary figure, fig/box_loss.jpg.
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

from paper_figure_qualitative import crop_f1, pick_crops  # noqa: E402
from probe_polyline_pr import load_run, score  # noqa: E402

from hedge_seg.paths import DATA_ROOT  # noqa: E402
from hedge_seg.visualization import CLASS_COLORS  # noqa: E402


def main(cfg):
    runs = {name: load_run(path) for name, (path, _) in cfg["runs"].items()}
    thresh = {name: t for name, (_, t) in cfg["runs"].items()}
    by_name = {name: {it["stem"]: it for it in items} for name, items in runs.items()}
    rows_by_name = {}
    for name, items in runs.items():
        rows = score(items, score_thresh=thresh[name])
        for r in rows:
            r["f1"] = crop_f1(r["p10"], r["r10"])
        rows_by_name[name] = {r["stem"]: r for r in rows}
    first = next(iter(runs))
    picks = pick_crops(list(rows_by_name[first].values()), cfg)

    color = CLASS_COLORS[0]
    names = ["Labels (Top10NL)"] + list(runs)
    fig, axes = plt.subplots(len(names), len(picks), figsize=cfg["figsize"])
    for col, (title, stem) in enumerate(picks.items()):
        image = np.asarray(Image.open(Path(cfg["image_dir"]) / f"{stem}.png"))
        panels = [(by_name[first][stem]["gt"], None)]
        for name in runs:
            item = by_name[name][stem]
            lines = item["pred"][item["scores"] >= thresh[name]]
            panels.append((lines, rows_by_name[name][stem]["f1"]))
        for row, (lines, f1_value) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(image)
            for line in lines:
                ax.plot(line[:, 0], line[:, 1], "-o", color=color, lw=1.2, ms=1.8)
            ax.set_xlim(0, image.shape[1])
            ax.set_ylim(image.shape[0], 0)
            ax.set_xticks([])
            ax.set_yticks([])
            if f1_value is not None:
                ax.text(
                    0.03,
                    0.97,
                    f"F1 {f1_value:.2f}, {len(lines)} lines",
                    transform=ax.transAxes,
                    va="top",
                    fontsize=7,
                    bbox=dict(facecolor="white", alpha=0.8, pad=1.5, linewidth=0),
                )
            if row == 0:
                ax.set_title(f"{title} ({stem})", fontsize=9)
            if col == 0:
                ax.set_ylabel(names[row], fontsize=9)
    fig.tight_layout(pad=0.3, h_pad=0.3, w_pad=0.3)
    out = Path(cfg["out_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=cfg["dpi"], pil_kwargs={"quality": 90})
    print(f"crops: {picks}\nwritten {out}")


if __name__ == "__main__":
    root = DATA_ROOT / "pdok_dataset3_polylines"
    cfg = dict(
        # After line NMS (exps/make_nms_runs.py), each at its best cut-off
        # (exps/paper_tables.py).
        runs={
            "Ours": (root / "inference/9_val_cluster_t0.05_nms", 0.95),
            "Ours + box loss": (root / "inference/best_11_val_t0.05_nms", 0.90),
        },
        image_dir=DATA_ROOT / "pdok_dataset3/images",
        # The crop rule of exps/paper_figure_qualitative.py, on the first run.
        campsite_stems=root / "recreation_crops_val_cluster.txt",
        treeline_ids=root / "treeline_crops_exp9_nms.txt",
        out_path=Path("/home/fatemeh/dev/hedge-geom-paper/fig/box_loss.jpg"),
        figsize=(7.0, 5.5),  # inches; the ICCV text width is about 6.9
        dpi=300,
    )
    main(cfg)
