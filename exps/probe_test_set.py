"""
A fresh test set, scored once with everything fixed on the val crops.

Every choice of the paper (the cut-offs, line NMS, the baseline setting, the
model design) was made on the 3,098 val crops, so their scores are a little
optimistic. This builds new crops that no run has seen and scores the paper's
models on them once, at the settings fixed before:

- exp 9 (ours) and exp 1 (frozen, 5k crops) after line NMS at t=0.95, exp 11
  (box loss) after line NMS at t=0.90 (exps/paper_tables.py)
- the thinned UNet mask at mask cut-off 0.1, no spur pruning
  (exps/probe_semseg_baseline.py)

Crops are sampled like scripts/data/build_pdok_wms_dataset.py (a random hedge,
a random point along it, 250 m around it, PDOK layer 2025_ortho25), but only
in the 5 km blocks the split puts in val (`_tile_is_val`, seed 42, 20%), and
a candidate is dropped when its square overlaps any of the 30,000 crops of
pdok_dataset3 (which include the 5,000 the UNet learned from) or another test
crop. After the download an assert checks both again on the saved crops.

Stages, set in cfg: "build" (sample, download, convert to polyline NPZs),
"infer" (each checkpoint through `main` of scripts/train_detr_unet_polyline.py
in infer mode, then line NMS), "baseline" (the UNet masks, thinned), "score".

    PYTHONPATH=. /home/fatemeh/miniconda3/envs/hedge/bin/python \\
        exps/probe_test_set.py

Rebuilding (2026-12-08): the "build" stage alone (about 2 min) remakes
`pdok_test` and its labels. It reads the 3,000 centres from the committed
exps/probe_test_set_crops.csv and downloads them again; without the list it
samples them again from the seed. "verify" checked both ways on 2026-12-08:
sampling again gave exactly the listed centres, and 30 crops downloaded
again were identical in every pixel to the stored ones, with identical
labels. So the test set need not be backed up, as long as PDOK serves the
`2025_ortho25` layer and the Top10NL2023 hedge shapefile and the
pdok_dataset3 labels (for the overlap check) are at hand. The other stages
then remake the inference runs and the scores (about 10 min).

Results (2026-12-08). Build: 3,000 centres from 239,757 draws, all 3,000
downloaded; the checks found 0 overlaps with pdok_dataset3, 0 between test
crops and 0 crops in a train block. 4,113 lines after cleaning, 1.37 per crop
against 2.14 on the val crops: avoiding every existing crop leaves the quieter
areas. Scores at 10 m, settings fixed on val (output kept as
pdok_test_polylines/probe_test_set.txt):

- thinned mask: P 0.484, R 0.581, F1 0.528 (5 / 15 m 0.408 / 0.582),
  self-overlap 0.235, drawn length 1.19 times the labels
- exp 1 after NMS, t=0.95: P 0.718, R 0.649, F1 0.681, self-overlap 0.059
- exp 9 after NMS, t=0.95: P 0.800, R 0.715, F1 0.755 (0.622 / 0.806),
  self-overlap 0.030, drawn length 0.91 times the labels
- exp 11 after NMS, t=0.90: P 0.761, R 0.767, F1 0.764, self-overlap 0.154,
  drawn length 1.15 times the labels

The ranking is the one of the val crops (exp 9 0.710, mask 0.542), and the
gap to the mask is larger. The run that produced these numbers ran the build
stage first and the other three stages after it, with this cfg.
"""

import json
import random
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/data"))
sys.path.insert(0, str(ROOT / "exps"))

import paper_tables  # noqa: E402
import probe_semseg_baseline  # noqa: E402
import train_detr_unet_polyline as t  # noqa: E402
from convert_pdok_polylines_to_detr_polyline import (  # noqa: E402
    _tile_is_val,
    convert_label_file,
)
from make_nms_runs import make_nms_run  # noqa: E402
from probe_polyline_pr import load_run, score  # noqa: E402

from hedge_seg import pdok_training_data as pdok  # noqa: E402
from hedge_seg.paths import CLUSTER_EXP_ROOT, DATA_ROOT, EXP_ROOT  # noqa: E402
from hedge_seg.training_data import ensure_dirs, save_chip  # noqa: E402

HALF = 125.0  # half the crop side in metres


def existing_centers(label_dir):
    return np.array(
        [
            json.loads(p.read_text())["center_world"]
            for p in sorted(Path(label_dir).glob("pos_*.json"))
        ]
    )


def overlapping(tree, points):
    """True for each point whose 250 m square overlaps a square in tree."""
    d, _ = tree.query(points, p=np.inf)
    return d < 2 * HALF


def sample_centers(gdf, old_centers, cfg):
    rng = random.Random(cfg["seed"])
    old_tree = cKDTree(old_centers)
    geoms = list(gdf.geometry)
    accepted = []
    kept = np.zeros((cfg["n_crops"], 2))
    tries = 0
    while len(accepted) < cfg["n_crops"] and tries < 200 * cfg["n_crops"]:
        tries += 1
        geom = geoms[rng.randrange(len(geoms))]
        if geom.geom_type == "MultiLineString":
            parts = list(geom.geoms)
            geom = parts[rng.randrange(len(parts))]
        c = np.array(pdok.sample_point_on_linestring(geom, rng))
        ix, iy = np.floor(c / cfg["block_m"]).astype(int)
        if not _tile_is_val(int(ix), int(iy), cfg["split_seed"], cfg["val_fraction"]):
            continue
        if overlapping(old_tree, c[None])[0]:
            continue
        k = len(accepted)
        if k and np.any(np.max(np.abs(kept[:k] - c), axis=1) < 2 * HALF):
            continue
        kept[k] = c
        accepted.append(c)
    print(f"{len(accepted)} test centres accepted from {tries} draws")
    return np.array(accepted)


def build(cfg):
    out = Path(cfg["test_dir"])
    gdf = pdok.prepare_hedge_gdf(cfg["hedge_shp"], "EPSG:28992")
    old = existing_centers(cfg["old_label_dir"])
    print(f"{len(old)} existing crops to stay clear of")
    listed = Path(cfg["centres_csv"])
    if listed.exists():
        # Rebuild: the committed list pins the boxes.
        rows = [line.split(",") for line in listed.read_text().split()[1:]]
        centers = np.array([[float(x), float(y)] for _, x, y in rows])
        print(f"{len(centers)} centres read from {listed}")
    else:
        centers = sample_centers(gdf, old, cfg)

    paths = ensure_dirs(out)
    wms = OmegaConf.create(
        dict(
            chip_size_m=2 * HALF,
            out_size_px=1000,
            layer_name="2025_ortho25",
            image_format="image/jpeg",
            timeout=120,
            min_len_px=10.0,
            crs="EPSG:28992",
        )
    )
    jobs = [(f"test_{i:06d}", cx, cy, wms) for i, (cx, cy) in enumerate(centers)]
    saved = 0
    with get_context("fork").Pool(
        cfg["num_workers"], initializer=pdok.init_worker, initargs=(gdf,)
    ) as pool:
        for result in pool.imap_unordered(pdok.build_one_sample, jobs, chunksize=1):
            if result is not None:
                sample_id, img, label_obj = result
                save_chip(paths, sample_id, img, label_obj, mask=None)
                saved += 1
    print(f"{saved} of {len(jobs)} test crops downloaded")

    # The checks, on what was actually saved.
    saved_centers = np.array(
        [
            json.loads(p.read_text())["center_world"]
            for p in sorted((out / "labels").glob("test_*.json"))
        ]
    )
    n_old = int(overlapping(cKDTree(old), saved_centers).sum())
    pairs = cKDTree(saved_centers).query_pairs(2 * HALF - 1e-6, p=np.inf)
    blocks = np.floor(saved_centers / cfg["block_m"]).astype(int)
    n_train_block = sum(
        not _tile_is_val(int(a), int(b), cfg["split_seed"], cfg["val_fraction"])
        for a, b in blocks
    )
    print(
        f"check: {n_old} test crops overlap an existing crop, {len(pairs)} pairs "
        f"of test crops overlap, {n_train_block} lie in a train block"
    )
    assert n_old == 0 and len(pairs) == 0 and n_train_block == 0

    poly_dir = Path(cfg["polyline_dir"])
    poly_dir.mkdir(parents=True, exist_ok=True)
    n_lines = 0
    for json_path in sorted((out / "labels").glob("test_*.json")):
        image_path = out / "images" / f"{json_path.stem}.png"
        polylines, labels, image_size, _, _ = convert_label_file(
            json_path, image_path, 20, 0, 40.0, 2.0
        )
        np.savez(
            poly_dir / f"{json_path.stem}.npz",
            polylines=polylines,
            labels=labels,
            image_size=image_size,
        )
        n_lines += len(polylines)
    print(f"{n_lines} test polylines after cleaning, in {poly_dir}")
    write_centre_list(cfg)


def stored_centers(cfg):
    """Stem and centre of every stored test crop, from its label JSON."""
    out = []
    for path in sorted((Path(cfg["test_dir"]) / "labels").glob("test_*.json")):
        out.append((path.stem, *json.loads(path.read_text())["center_world"]))
    return out


def write_centre_list(cfg):
    """The committed list of the test crops, so the boxes stay pinned."""
    rows = stored_centers(cfg)
    lines = ["stem,x,y"] + [f"{stem},{x:.6f},{y:.6f}" for stem, x, y in rows]
    Path(cfg["centres_csv"]).write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} test crops written to {cfg['centres_csv']}")


def verify(cfg):
    """
    Can the test set be rebuilt from code? Samples the centres again and
    compares them with the committed list, then downloads `n_verify` crops
    again into a scratch folder and compares their pixels with the stored ones.
    """
    listed = [
        line.split(",") for line in Path(cfg["centres_csv"]).read_text().split()[1:]
    ]
    listed = np.array([[float(x), float(y)] for _, x, y in listed])
    gdf = pdok.prepare_hedge_gdf(cfg["hedge_shp"], "EPSG:28992")
    again = sample_centers(gdf, existing_centers(cfg["old_label_dir"]), cfg)
    same = again.shape == listed.shape and np.allclose(again, listed, atol=1e-6)
    print(f"sampling again gives the listed centres: {same}")

    scratch = Path(cfg["verify_dir"])
    paths = ensure_dirs(scratch)
    wms = OmegaConf.create(
        dict(
            chip_size_m=2 * HALF,
            out_size_px=1000,
            layer_name="2025_ortho25",
            image_format="image/jpeg",
            timeout=120,
            min_len_px=10.0,
            crs="EPSG:28992",
        )
    )
    pdok.init_worker(gdf)
    stems = stored_centers(cfg)[: cfg["n_verify"]]
    n_same, diffs = 0, []
    for stem, x, y in stems:
        result = pdok.build_one_sample((stem, x, y, wms))
        if result is None:
            print(f"  {stem}: download failed")
            continue
        _, img, label_obj = result
        save_chip(paths, stem, img, label_obj, mask=None)
        new = np.asarray(Image.open(scratch / "images" / f"{stem}.png"), dtype=float)
        old = np.asarray(
            Image.open(Path(cfg["test_dir"]) / "images" / f"{stem}.png"), dtype=float
        )
        diff = np.abs(new - old).mean()
        diffs.append(diff)
        n_same += diff == 0
        old_label = json.loads(
            (Path(cfg["test_dir"]) / "labels" / f"{stem}.json").read_text()
        )
        assert old_label["polylines_px"] == label_obj["polylines_px"], stem
    print(
        f"downloaded again: {len(diffs)} crops, {n_same} identical in every pixel, "
        f"mean abs pixel difference {np.mean(diffs):.3f}; labels identical"
    )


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
    for stage in cfg["stages"]:
        stages = {
            "build": build,
            "infer": infer,
            "baseline": baseline,
            "score": score_all,
            "list": write_centre_list,
            "verify": verify,
        }
        stages[stage](cfg)


if __name__ == "__main__":
    test_dir = DATA_ROOT / "pdok_test"
    cfg = dict(
        stages=["build", "infer", "baseline", "score"],  # all four, in order
        n_crops=3000,
        seed=2026,  # the test sampling; the split itself uses split_seed
        split_seed=42,
        block_m=5000.0,
        val_fraction=0.2,
        hedge_shp=Path(
            "/home/fatemeh/Downloads/hedge/Topo10NL2023/Hedges_polylines/"
            "Top10NL2023_inrichtingselementen_lijn_heg.shp"
        ),
        old_label_dir=DATA_ROOT / "pdok_dataset3/labels",
        test_dir=test_dir,
        polyline_dir=DATA_ROOT / "pdok_test_polylines/polylines/test",
        inference_dir=DATA_ROOT / "pdok_test_polylines/inference",
        num_workers=8,
        # The committed list of the 3,000 test crops (stem, centre in RD New),
        # written by the build stage; "verify" checks a rebuild against it.
        centres_csv=Path(__file__).resolve().parent / "probe_test_set_crops.csv",
        verify_dir=Path("/home/fatemeh/Downloads/hedge/claude/test_set_verify"),
        n_verify=30,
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
