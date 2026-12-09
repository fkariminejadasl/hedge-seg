"""
More qualitative results for the paper's supplementary material.

Exp 9 after line NMS at t=0.95 on the val crops: the Top10NL labels in orange,
our lines in blue on top, and the F1 at 10 m of each crop. Three figures, the
crops drawn by rule with a fixed seed, so none is picked by eye:

- good: `n_good` crops drawn at random from the top quarter of our F1
- random: `n_random` crops drawn at random from all val crops, no selection
- failures: `n_fail` crops drawn at random from the bottom tenth of our F1,
  among the crops that hold a label

Writes three JPEGs into the paper repository.

    PYTHONPATH=. /home/fatemeh/miniconda3/envs/hedge/bin/python \\
        exps/paper_figure_more_results.py

Crops drawn (2026-12-09, seed 0). Of the val crops with a label, the top
quarter starts at F1 0.87, the bottom tenth ends at 0.36, the median is 0.69.

- good: pos_005559, pos_006116, pos_006899, pos_009393, pos_011774,
  pos_012854, pos_017795, pos_020956, pos_021310, pos_025279, pos_025918,
  pos_027958 (F1 0.90 to 1.00)
- random: pos_005068, pos_005579, pos_005790, pos_007234, pos_009600,
  pos_015054, pos_019034, pos_023193, pos_024225, pos_026087, pos_026264,
  pos_026432 (F1 0.32 to 0.98)
- failures: pos_013070, pos_015307, pos_017117, pos_018116, pos_020266,
  pos_021234, pos_024487, pos_029995 (F1 0.10 to 0.36). Seen: lines along
  forest edges and tree rows, small closed hedges around house plots left
  undrawn, a crowded campsite, and two lines that zigzag in dense vegetation.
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

from paper_figure_qualitative import crop_f1  # noqa: E402
from probe_polyline_pr import load_run, score  # noqa: E402

from hedge_seg.paths import DATA_ROOT  # noqa: E402
from hedge_seg.visualization import CLASS_COLORS  # noqa: E402

LABEL_COLOR = CLASS_COLORS[1]  # orange
OURS_COLOR = CLASS_COLORS[0]  # blue


def draw(stems, items, f1_by_stem, cfg, out_path, ncols):
    nrows = int(np.ceil(len(stems) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(cfg["width_in"], cfg["width_in"] / ncols * nrows)
    )
    for ax, stem in zip(axes.flat, stems):
        item = items[stem]
        image = np.asarray(Image.open(Path(cfg["image_dir"]) / f"{stem}.png"))
        ax.imshow(image)
        for line in item["gt"]:
            ax.plot(line[:, 0], line[:, 1], color=LABEL_COLOR, linewidth=1.6)
        for line in item["pred"][item["scores"] >= cfg["thresh"]]:
            ax.plot(line[:, 0], line[:, 1], color=OURS_COLOR, linewidth=1.2)
        ax.text(
            0.03,
            0.97,
            f"F1 {f1_by_stem[stem]:.2f}",
            transform=ax.transAxes,
            va="top",
            fontsize=7,
            bbox=dict(facecolor="white", alpha=0.8, pad=1.5, linewidth=0),
        )
    for ax in axes.flat:
        ax.set_xlim(0, 1000)
        ax.set_ylim(1000, 0)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(pad=0.2, h_pad=0.2, w_pad=0.2)
    fig.savefig(out_path, dpi=cfg["dpi"], pil_kwargs={"quality": 88})
    plt.close(fig)
    print(f"written {out_path}: {', '.join(stems)}")


def main(cfg):
    items = {it["stem"]: it for it in load_run(cfg["run_dir"])}
    rows = score(items.values(), score_thresh=cfg["thresh"])
    f1_by_stem = {r["stem"]: crop_f1(r["p10"], r["r10"]) for r in rows}
    with_label = [r["stem"] for r in rows if r["n_gt"] > 0]
    values = np.array([f1_by_stem[s] for s in with_label])
    rng = np.random.default_rng(cfg["seed"])
    out = Path(cfg["out_dir"])

    top = [s for s in with_label if f1_by_stem[s] >= np.percentile(values, 75)]
    good = sorted(rng.choice(top, cfg["n_good"], replace=False))
    draw(good, items, f1_by_stem, cfg, out / "supp_good.jpg", 4)

    anyone = sorted(rng.choice(sorted(items), cfg["n_random"], replace=False))
    draw(anyone, items, f1_by_stem, cfg, out / "supp_random.jpg", 4)

    bottom = [s for s in with_label if f1_by_stem[s] <= np.percentile(values, 10)]
    fails = sorted(rng.choice(bottom, cfg["n_fail"], replace=False))
    draw(fails, items, f1_by_stem, cfg, out / "supp_failures.jpg", 4)
    print(
        f"quartile cut {np.percentile(values, 75):.2f}, tenth cut "
        f"{np.percentile(values, 10):.2f}, median {np.median(values):.2f}"
    )


if __name__ == "__main__":
    root = DATA_ROOT / "pdok_dataset3_polylines"
    cfg = dict(
        # exp 9 ep 45 after line NMS (exps/make_nms_runs.py), at its best cut-off.
        run_dir=root / "inference/9_val_cluster_t0.05_nms",
        thresh=0.95,
        image_dir=DATA_ROOT / "pdok_dataset3/images",
        out_dir=Path("/home/fatemeh/dev/hedge-geom-paper/fig"),
        seed=0,
        n_good=12,
        n_random=12,
        n_fail=8,
        width_in=7.0,  # the ICCV text width is about 6.9 inches
        dpi=220,
    )
    main(cfg)
