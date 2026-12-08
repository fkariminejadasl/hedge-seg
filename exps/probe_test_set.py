"""
Score the paper's models once on the test set, at the settings fixed on val.

The test set, 3,000 crops that no run has seen, is built by
scripts/data/build_pdok_test_dataset.py. Every choice of the paper was made on
the 3,098 val crops; this scores the test crops once, with:

- exp 9 (ours) and exp 1 (frozen, 5k crops) after line NMS at t=0.95, exp 11
  (box loss) after line NMS at t=0.90 (exps/paper_tables.py)
- the thinned UNet mask at mask cut-off 0.1, no spur pruning
  (exps/probe_semseg_baseline.py)

Stages, set in cfg: "infer" (each checkpoint through `main` of
scripts/train_detr_unet_polyline.py in infer mode, then line NMS with
exps/make_nms_runs.py), "baseline" (the UNet masks, thinned), "score". Run the
build script first. About 10 min for all three stages.

    PYTHONPATH=. /home/fatemeh/miniconda3/envs/hedge/bin/python \
        exps/probe_test_set.py

Results (2026-12-08), F1 at 10 m on the 3,000 test crops (output kept as
pdok_test_polylines/probe_test_set.txt):

- thinned mask: P 0.484, R 0.581, F1 0.528 (5 / 15 m 0.408 / 0.582),
  self-overlap 0.235, drawn length 1.19 times the labels
- exp 1 after NMS, t=0.95: P 0.718, R 0.649, F1 0.681, self-overlap 0.059
- exp 9 after NMS, t=0.95: P 0.800, R 0.715, F1 0.755 (0.622 / 0.806),
  self-overlap 0.030, drawn length 0.91 times the labels
- exp 11 after NMS, t=0.90: P 0.761, R 0.767, F1 0.764, self-overlap 0.154,
  drawn length 1.15 times the labels

The ranking is the one of the val crops (exp 9 0.710, mask 0.542), and the
gap to the mask is larger. The test crops hold 1.37 lines per crop against
2.14 on val, so they are quieter.
"""

import sys
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "exps"))

import paper_tables  # noqa: E402
import probe_semseg_baseline  # noqa: E402
import train_detr_unet_polyline as t  # noqa: E402
from make_nms_runs import make_nms_run  # noqa: E402
from probe_polyline_pr import load_run, score  # noqa: E402

from hedge_seg.paths import CLUSTER_EXP_ROOT, DATA_ROOT, EXP_ROOT  # noqa: E402


def infer_cfg(cfg, ckpt):
    """The exp 9 cfg of scripts/train_detr_unet_polyline.py, in infer mode."""
    return OmegaConf.create(
        dict(
            mode="infer",
            exp="test",
            save_path=EXP_ROOT / "detr_unet_polyline_test",
            image_dir=Path(cfg["test_dir"]) / "images",
            train_polyline_dir=Path(cfg["polyline_dir"]),
            val_polyline_dir=Path(cfg["polyline_dir"]),
            pad_to=1024,
            lidar_path=None,
            lidar_stride=16,
            augment=False,
            n_train_subset=None,
            n_val_subset=None,
            backbone_ckpt=CLUSTER_EXP_ROOT / "semseg_unet/4/best_4.pt",
            feature_stage="up3",
            freeze_backbone=False,
            backbone_lr=1e-5,
            num_points=20,
            num_polylines=60,
            num_classes=1,
            merge_classes=False,
            d_model=256,
            nhead=8,
            num_encoder_layers=1,
            num_decoder_layers=4,
            dim_feedforward=1024,
            dropout=0.01,
            aux_loss=True,
            query_embed_mode="detr",
            with_refine=True,
            cls_loss="ce",
            eos_coef=0.05,
            focal_alpha=0.25,
            focal_gamma=2.0,
            class_cost=1.0,
            loss_ce=1.0,
            poly_cost=5.0,
            bbox_cost=0.0,
            loss_poly=5.0,
            loss_bbox=0.0,
            loss_bbox_giou=0.0,
            loss_smooth=0.0,
            loss_card=0.0,
            loss_len=0.0,
            loss_dir=0.0,
            aux_weight=0.5,
            n_epochs=45,
            batch_size=16,
            num_workers=8,
            max_lr=1e-4,
            weight_decay=1e-2,
            disable_tqdm=True,
            save_every=1000,
            eval_every=5,
            seed=42,
            resume_ckpt=None,
            preview_out_dir=Path(cfg["test_dir"]) / "preview",
            preview_n=0,
            infer_ckpt=ckpt,
            infer_polyline_dir=Path(cfg["polyline_dir"]),
            infer_out_dir=Path(cfg["inference_dir"]),
            infer_score_thresh=0.05,
            infer_topk=60,
        )
    )


def infer(cfg):
    for name, (ckpt, _) in cfg["models"].items():
        t.main(infer_cfg(cfg, ckpt))
        run = Path(cfg["inference_dir"]) / f"{Path(ckpt).stem}_test_t0.05"
        make_nms_run(run, dict(radius_m=5, cover=0.5))


def baseline(cfg):
    probe_semseg_baseline.main(
        dict(
            ckpt=CLUSTER_EXP_ROOT / "semseg_unet/4/best_4.pt",
            image_dir=Path(cfg["test_dir"]) / "images",
            gt_dir=Path(cfg["polyline_dir"]),
            out_dir=Path(cfg["inference_dir"]) / "semseg4_test",
            stage="all",
            limit=None,
            batch_size=8,
            num_workers=4,
            n_procs=16,
            mask_thresh=(0.1,),
            min_branch_m=(0,),
            simplify_px=1.0,
        )
    )


def score_all(cfg):
    n = len(list(Path(cfg["polyline_dir"]).glob("*.npz")))
    print(f"=== test set, {n} crops, settings fixed on val, 10 m")
    mask_dir = Path(cfg["inference_dir"]) / "semseg4_test/lines"
    pairs = []
    for path in sorted(mask_dir.glob("*.npz")):
        data = np.load(path)
        pts, off = data["t0.1_m0_points"], data["t0.1_m0_offsets"]
        lines = [pts[a:b] for a, b in zip(off[:-1], off[1:])]
        gt = list(np.load(Path(cfg["polyline_dir"]) / path.name)["polylines"])
        pairs.append((lines, gt))
    paper_tables.print_row(
        "thinned mask", "0.1", paper_tables.score_lines(pairs), pairs, cfg
    )
    for name, (ckpt, thresh) in cfg["models"].items():
        run = Path(cfg["inference_dir"]) / f"{Path(ckpt).stem}_test_t0.05_nms"
        items = load_run(run)
        rows = score(items, thresh)
        paper_tables.print_row(
            name, thresh, rows, paper_tables.pairs_of(items, thresh, None), cfg
        )


def main(cfg):
    stages = {"infer": infer, "baseline": baseline, "score": score_all}
    for stage in cfg["stages"]:
        stages[stage](cfg)


if __name__ == "__main__":
    cfg = dict(
        stages=["infer", "baseline", "score"],
        # Built by scripts/data/build_pdok_test_dataset.py.
        test_dir=DATA_ROOT / "pdok_test",
        polyline_dir=DATA_ROOT / "pdok_test_polylines/polylines/test",
        inference_dir=DATA_ROOT / "pdok_test_polylines/inference",
        # name: (checkpoint, cut-off fixed on val after NMS)
        models={
            "exp 9, ours": (CLUSTER_EXP_ROOT / "detr_unet_polyline/9/9.pt", 0.95),
            "exp 1, frozen, 5k": (
                CLUSTER_EXP_ROOT / "detr_unet_polyline/1/1_150.pt",
                0.95,
            ),
            "exp 11, box loss": (
                CLUSTER_EXP_ROOT / "detr_unet_polyline/11/best_11.pt",
                0.90,
            ),
        },
        overlap_m=5,  # for paper_tables.print_row
    )
    main(cfg)
