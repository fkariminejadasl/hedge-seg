"""
Panel (a) of the paper's overview figure: how one training sample is made.

Three panels for one val crop, the "typical" crop of the qualitative figure
(exps/paper_figure_qualitative.py), so the two figures show the same place:

1. the Top10NL hedge layer in a 1 km window, with the 250 m crop and the point
   sampled on a hedge that centres it (`center_world` of the label JSON)
2. the 2025 orthophoto crop with every hedge clipped to it, as stored by
   scripts/data/build_pdok_wms_dataset.py (`polylines_px`)
3. the training targets after scripts/data/convert_pdok_polylines_to_detr_polyline.py:
   rings opened, short lines dropped, 20 equidistant points per line

Panel (b), the model, is drawn in TikZ in the paper itself. Writes a JPEG
into the paper repository.

    PYTHONPATH=. /home/fatemeh/miniconda3/envs/hedge/bin/python \\
        exps/paper_figure_overview.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hedge_seg.paths import DATA_ROOT  # noqa: E402
from hedge_seg.visualization import CLASS_COLORS  # noqa: E402

POINT_COLOR = "#eb6834"  # the tree row orange of hedge_seg/visualization.py


def geom_lines(geom):
    """Coordinate arrays of a LineString or MultiLineString."""
    parts = geom.geoms if geom.geom_type == "MultiLineString" else [geom]
    return [np.asarray(part.coords)[:, :2] for part in parts]


def main(cfg):
    label = json.loads((Path(cfg["label_dir"]) / f"{cfg['stem']}.json").read_text())
    xmin, ymin, xmax, ymax = label["bbox_world"]
    cx, cy = label["center_world"]
    half = cfg["map_window_m"] / 2
    window = (cx - half, cy - half, cx + half, cy + half)
    hedges = gpd.read_file(cfg["hedge_shp"], bbox=window)
    image = np.asarray(Image.open(Path(cfg["image_dir"]) / f"{cfg['stem']}.png"))
    size = image.shape[0]
    targets = np.load(Path(cfg["target_dir"]) / f"{cfg['stem']}.npz")["polylines"]
    color = CLASS_COLORS[0]

    fig, axes = plt.subplots(1, 3, figsize=cfg["figsize"])

    ax = axes[0]
    ax.set_facecolor("#f4f4f0")
    for geom in hedges.geometry:
        for xy in geom_lines(geom):
            ax.plot(xy[:, 0], xy[:, 1], color=color, linewidth=0.8)
    ax.add_patch(
        Rectangle(
            (xmin, ymin), xmax - xmin, ymax - ymin, fill=False, color="k", linewidth=1.2
        )
    )
    ax.plot(cx, cy, "o", color=POINT_COLOR, markersize=4)
    ax.set_xlim(window[0], window[2])
    ax.set_ylim(window[1], window[3])
    ax.set_aspect("equal")
    ax.set_title("Top10NL hedges, 1 km", fontsize=8)

    ax = axes[1]
    ax.imshow(image)
    for line in label["polylines_px"]:
        xy = np.asarray(line)
        ax.plot(xy[:, 0], xy[:, 1], color=color, linewidth=1.4)
    ax.set_title("Orthophoto crop, 250 m", fontsize=8)

    ax = axes[2]
    ax.imshow(image, alpha=0.45)
    for line in targets:
        ax.plot(line[:, 0], line[:, 1], color=color, linewidth=1.0)
        ax.plot(line[:, 0], line[:, 1], "o", color=color, markersize=2.2)
    ax.set_title("Targets, 20 points per line", fontsize=8)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[1:]:
        ax.set_xlim(0, size)
        ax.set_ylim(size, 0)
    fig.tight_layout(pad=0.2, w_pad=0.4)
    out = Path(cfg["out_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out,
        dpi=cfg["dpi"],
        bbox_inches="tight",
        pad_inches=0.02,
        pil_kwargs={"quality": 90},
    )
    print(
        f"{cfg['stem']}: {len(hedges)} hedge features in the 1 km window, "
        f"{len(label['polylines_px'])} clipped lines, {len(targets)} targets"
    )
    print(f"written {out}")


if __name__ == "__main__":
    cfg = dict(
        stem="pos_012092",  # the "typical" crop of exps/paper_figure_qualitative.py
        label_dir=DATA_ROOT / "pdok_dataset3/labels",
        image_dir=DATA_ROOT / "pdok_dataset3/images",
        target_dir=DATA_ROOT / "pdok_dataset3_polylines/polylines/val",
        hedge_shp=Path(
            "/home/fatemeh/Downloads/hedge/Topo10NL2023/Hedges_polylines/"
            "Top10NL2023_inrichtingselementen_lijn_heg.shp"
        ),
        map_window_m=1000.0,
        out_path=Path("/home/fatemeh/dev/hedge-geom-paper/fig/overview_data.jpg"),
        figsize=(6.9, 2.4),  # inches; the ICCV text width is about 6.9
        dpi=300,
    )
    main(cfg)
