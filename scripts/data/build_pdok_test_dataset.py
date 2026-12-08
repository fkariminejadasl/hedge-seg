"""
Build the test set: new PDOK crops that no run has seen.

Every choice of the paper (cut-offs, line NMS, the baseline setting, the model
design) was made on the 3,098 val crops. This builds 3,000 new crops for a
test that is scored once, by exps/probe_test_set.py, at the settings fixed on
val.

Crops are made like scripts/data/build_pdok_wms_dataset.py: a random hedge
feature of Top10NL2023, a random point along it, the 250 m square around it
from the PDOK WMS layer `2025_ortho25` at 1000 px, every hedge clipped to it
(`hedge_seg.pdok_training_data`). Two rules are added:

- only in the 5 km blocks the split puts in val (`_tile_is_val` of
  scripts/data/convert_pdok_polylines_to_detr_polyline.py, seed 42, 20%)
- a candidate is dropped when its square overlaps any of the 30,000 crops of
  pdok_dataset3 (which include the 5,000 of pdok_dataset2 the UNet learned
  from) or another test crop

After the download an assert checks all three on the saved crops. The labels
are then cleaned like the val labels (`convert_label_file`: rings opened,
lines under 40 px dropped, 20 points per line) into one NPZ per crop.

Stages, set in cfg: "build" writes `pdok_test/{images,labels}` and
`pdok_test_polylines/polylines/test`; "verify" checks that a rebuild gives
the same data: it samples the centres again and compares them with the stored
crops, and downloads `n_verify` crops again into a scratch folder and compares
them pixel by pixel.

    PYTHONPATH=. /home/fatemeh/miniconda3/envs/hedge/bin/python \\
        scripts/data/build_pdok_test_dataset.py

Built 2026-12-08: 3,000 centres from 239,757 draws, all downloaded, in about
2 min with 8 workers. The checks found 0 overlaps with pdok_dataset3, 0
between test crops and 0 crops in a train block. 4,113 lines after cleaning,
1.37 per crop against 2.14 on the val crops: avoiding every existing crop
leaves the quieter areas.

Verified 2026-12-08: sampling again gave exactly the 3,000 stored centres, and
30 crops downloaded again were identical in every pixel, with identical
labels. So the test set is rebuilt from code rather than backed up, as long as
PDOK serves `2025_ortho25` and the Top10NL2023 hedge shapefile and the
pdok_dataset3 labels (for the overlap rule) are at hand.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/data"))

from convert_pdok_polylines_to_detr_polyline import (  # noqa: E402
    _tile_is_val,
    convert_label_file,
)

from hedge_seg import pdok_training_data as pdok  # noqa: E402
from hedge_seg.paths import DATA_ROOT  # noqa: E402
from hedge_seg.training_data import ensure_dirs, save_chip  # noqa: E402

HALF = 125.0  # half the crop side in metres
WMS = dict(
    chip_size_m=2 * HALF,
    out_size_px=1000,
    layer_name="2025_ortho25",
    image_format="image/jpeg",
    timeout=120,
    min_len_px=10.0,
    crs="EPSG:28992",
)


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
    """Hedge-centred sampling in val blocks, clear of every other crop."""
    rng = random.Random(cfg["seed"])
    old_tree = cKDTree(old_centers)
    geoms = list(gdf.geometry)
    kept = np.zeros((cfg["n_crops"], 2))
    k, tries = 0, 0
    while k < cfg["n_crops"] and tries < 200 * cfg["n_crops"]:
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
        if k and np.any(np.max(np.abs(kept[:k] - c), axis=1) < 2 * HALF):
            continue
        kept[k] = c
        k += 1
    print(f"{k} test centres accepted from {tries} draws")
    return kept[:k]


def stored_centers(test_dir):
    """Stem and centre of every stored test crop, from its label JSON."""
    out = []
    for path in sorted((Path(test_dir) / "labels").glob("test_*.json")):
        out.append((path.stem, *json.loads(path.read_text())["center_world"]))
    return out


def build(cfg):
    out = Path(cfg["test_dir"])
    gdf = pdok.prepare_hedge_gdf(cfg["hedge_shp"], "EPSG:28992")
    old = existing_centers(cfg["old_label_dir"])
    print(f"{len(old)} existing crops to stay clear of")
    centers = sample_centers(gdf, old, cfg)

    paths = ensure_dirs(out)
    wms = OmegaConf.create(WMS)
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
    saved_centers = np.array([[x, y] for _, x, y in stored_centers(out)])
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


def verify(cfg):
    """Does a rebuild give the stored data? See the module docstring."""
    gdf = pdok.prepare_hedge_gdf(cfg["hedge_shp"], "EPSG:28992")
    stored = stored_centers(cfg["test_dir"])
    listed = np.array([[x, y] for _, x, y in stored])
    again = sample_centers(gdf, existing_centers(cfg["old_label_dir"]), cfg)
    same = again.shape == listed.shape and np.allclose(again, listed, atol=1e-6)
    print(f"sampling again gives the stored centres: {same}")

    scratch = Path(cfg["verify_dir"])
    paths = ensure_dirs(scratch)
    wms = OmegaConf.create(WMS)
    pdok.init_worker(gdf)
    n_same, diffs = 0, []
    for stem, x, y in stored[: cfg["n_verify"]]:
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
        diffs.append(np.abs(new - old).mean())
        n_same += diffs[-1] == 0
        old_label = json.loads(
            (Path(cfg["test_dir"]) / "labels" / f"{stem}.json").read_text()
        )
        assert old_label["polylines_px"] == label_obj["polylines_px"], stem
    print(
        f"downloaded again: {len(diffs)} crops, {n_same} identical in every pixel, "
        f"mean abs pixel difference {np.mean(diffs):.3f}; labels identical"
    )


def main(cfg):
    for stage in cfg["stages"]:
        {"build": build, "verify": verify}[stage](cfg)


if __name__ == "__main__":
    cfg = dict(
        stages=["build"],  # "build", "verify", or both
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
        test_dir=DATA_ROOT / "pdok_test",
        polyline_dir=DATA_ROOT / "pdok_test_polylines/polylines/test",
        num_workers=8,
        # verify: a scratch folder for the crops downloaded again
        verify_dir=Path("/home/fatemeh/Downloads/hedge/claude/test_set_verify"),
        n_verify=30,
    )
    main(cfg)
