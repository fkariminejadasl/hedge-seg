"""
What do the lines drawn on German farmland look like, next to the labels?

Draws 6 random German TOF crops that have a Linear line: the photo, the
Linear polygons (green), the other woody classes (grey), the label centre
lines (blue) and the drawn lines at one score cut-off (red). Data from
scripts/data/build_tof_germany_dataset.py, scores in exps/probe_tof_germany.py.

Seen on 2026-11-23, seed 1, exp 10 at t=0.70 and exp 9 at t=0.90:

- Where a tree line is labelled, the drawn lines sit on it, so the prediction
  and label frames agree (no flip or shift).
- The wrong lines run across bare harvested fields, often as zigzags, along
  roads and village streets with no trees, and along forest and tree group
  edges. A wide strip sometimes gets two lines.
- Exp 9 draws fewer lines; its surest ones often lie in fields or a few
  metres beside a tree line, along the field edge.

Run on the cluster, a few seconds:

    PYTHONPATH=. python exps/probe_tof_germany_figures.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hedge_seg.paths import DATA_ROOT  # noqa: E402

LINEAR = 3


def pick_crops(label_dir: Path, n: int, seed: int) -> list:
    """n random crops that have at least one label line."""
    stems = sorted(p.stem for p in label_dir.glob("*.npz"))
    picked = []
    for stem in np.random.default_rng(seed).permutation(stems):
        if len(np.load(label_dir / f"{stem}.npz")["polylines"]):
            picked.append(stem)
        if len(picked) == n:
            break
    return picked


def draw(root: Path, run: str, thresh: float, stems: list, out_path: Path):
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    for ax, stem in zip(axes.flat, stems):
        label = np.load(root / "polylines/all" / f"{stem}.npz")
        pred = np.load(root / "inference" / run / "polylines" / f"{stem}.npz")
        mask = label["class_mask"]
        ax.imshow(Image.open(root / "images" / f"{stem}.png"))
        ax.contour(mask == LINEAR, levels=[0.5], colors="lime", linewidths=0.6)
        other = (mask > 0) & (mask != LINEAR)
        ax.contour(other, levels=[0.5], colors="0.85", linewidths=0.5)
        for line in label["polylines"]:
            ax.plot(line[:, 0], line[:, 1], "-", color="deepskyblue", lw=2)
        keep = pred["scores"] >= thresh
        for line in pred["polylines"][keep]:
            ax.plot(line[:, 0], line[:, 1], "-", color="red", lw=1.5)
        ax.set_title(
            f"{stem}  labels {len(label['polylines'])}  drawn {keep.sum()}",
            fontsize=10,
        )
        ax.set_axis_off()
    fig.suptitle(
        f"{run} at t={thresh}: red drawn, blue label centre line, "
        f"green Linear polygon, grey other woody"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=70)
    plt.close(fig)
    print(f"saved {out_path}")


def main(cfg):
    root = cfg["root"]
    stems = pick_crops(root / "polylines/all", cfg["n_crops"], cfg["seed"])
    cfg["out_dir"].mkdir(parents=True, exist_ok=True)
    for run, thresh in cfg["runs"]:
        name = f"detr_unet_polyline_{run}_t{thresh:g}_seed{cfg['seed']}.png"
        draw(root, run, thresh, stems, cfg["out_dir"] / name)


if __name__ == "__main__":
    root = DATA_ROOT / "tof_germany"
    cfg = dict(
        root=root,
        # (inference run, score cut-off): exp 10 at its best cut-off, exp 9 at
        # the Dutch one.
        runs=[("10_all_t0.05", 0.70), ("9_all_t0.05", 0.90)],
        n_crops=6,
        seed=1,
        out_dir=root / "figures",
    )
    main(cfg)
