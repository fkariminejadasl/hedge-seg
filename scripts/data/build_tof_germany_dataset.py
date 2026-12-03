"""
Turn the German trees outside forests (TOF) dataset into crops and centre line
labels, so scripts/train_detr_unet_polyline.py can infer on it and
exps/probe_tof_germany.py can score it. It tests the model outside the
Netherlands, on labels made by someone else.

Source: Lucas et al., "Mapping and classification of trees outside forests
using deep learning", Science of Remote Sensing 14, 2026 (arXiv 2510.25239).
Data: Zenodo record 17468859, CC BY 4.0, one zip per region. Code:
github.com/Moerizzy/TOFMapper.

- Four farm regions: Brandenburg (BB), North Rhine-Westphalia north and south
  (NRW_N, NRW_S) and Schleswig-Holstein (SH). 100 tiles each.
- A tile is a 1 km x 1 km RGB orthophoto, 5000 x 5000 px at 20 cm, leaf on,
  flown 14 June to 11 August, 2021 to 2023 (Table 1 of the paper). Named
  TOP_<utm zone>_<km east>_<km north>.tif.
- Labels: one polygon shapefile per region, <region>/SHP/<region>_TOF.shp,
  field classvalue: 1 Forest, 2 Patch, 3 Linear, 4 Tree. Linear holds the
  hedgerows and tree lines, any woody shape more than 3 times longer than
  wide. Woody vegetation under 3 m (nDSM) is not labelled at all.

Per tile:

1. Read the RGB bands resampled to 25 cm by averaging, 4000 x 4000 px. That
   is the pixel size of the PDOK crops the model learned from.
2. Burn the polygons into a class map on the same grid, the way TOFMapper's
   tools/create_masks.py does (all_touched=False, later polygons on top).
3. Shrink the Linear class to centre lines one pixel wide (skeletonize) and
   trace them into pixel paths. The Linear polygons have gaps where the
   canopy is open, and uneven edges, and both give false lines that would
   count as missed hedge:
   - Around a gap the centre line splits in two, and a row of gaps gives a
     ladder with short lines across the strip. So gaps up to hole_px are
     filled before shrinking.
   - Where the edge sticks out, a short side branch grows that ends in
     nothing. A side branch is cut when it is shorter than spur_px, or
     shorter than width_factor times the distance from the centre line to
     the edge where it joins.
   On 4 test tiles this took the label pieces of 64 crops from 561 to 223 and
   the label length from 11.0 to 8.5 km (exps/probe_tof_centre_lines.py).
4. Cut 16 crops of 1000 x 1000 px, 250 m, the size of a pdok_dataset3 crop.
   Clip the paths to each crop. Drop every connected line that is shorter
   than min_length_px inside the crop, as the PDOK converter drops clipped
   lines under 10 m. Split paths longer than max_piece_px, so that resampling
   to num_points points does not cut corners by more than about 2 m, and
   resample each piece.

Their test split (5 tiles per region) was drawn with an unseeded random choice
in TOFMapper's tools/data_statistics.py and is not in the zips, so every tile
is converted into one folder. Our model never saw any of them.

Input, the four zips extracted into raw_root:

    raw_root/<region>/TOP/TOP_<zone>_<E>_<N>.tif
    raw_root/<region>/SHP/<region>_TOF.shp

Output, in out_root:

    images/<stem>.png         1000 x 1000 RGB at 25 cm
    polylines/all/<stem>.npz  polylines (N, num_points, 2) float32, xy pixels
                              labels (N,) int64, all 0
                              image_size (2,) int32, (H, W)
                              class_mask (1000, 1000) uint8, 0 background,
                              1 forest, 2 patch, 3 linear, 4 tree
    crops.csv                 one row per crop: stem, region, tile, row, col,
                              x_min, y_max, crs, n_lines, linear_share
    overlays/<stem>.png       a few crops with the class map and centre lines

stem = <region>_<zone>_<E>_<N>_r<row>c<col>, row and col counted from the top
left of the tile.

Built on 2026-11-23 (job 29622254, 3:51 on 32 rome cores): 6,400 crops,
28,294 label pieces, 4,319 crops with a line, at most 54 pieces in one crop.
Crops with a line: BB 46.8%, NRW_N 76.4%, NRW_S 63.7%, SH 83.0%.

Run on the cluster, where the data is, as a CPU job (about 1 GB per worker;
a login node is too small):

    sbatch slurm/snellius_build_tof_germany_dataset.sh
"""

import csv
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from affine import Affine
from PIL import Image
from rasterio.enums import Resampling
from rasterio.features import rasterize
from scipy import ndimage
from shapely.geometry import box
from skimage.morphology import remove_small_holes, skeletonize

from hedge_seg.label_postprocess import resample_polyline_equidistant
from hedge_seg.paths import DATA_ROOT, print_roots

CLASS_NAMES = {0: "background", 1: "forest", 2: "patch", 3: "linear", 4: "tree"}
LINEAR = 3
ORTHO = ((-1, 0), (1, 0), (0, -1), (0, 1))
DIAG = ((-1, -1), (-1, 1), (1, -1), (1, 1))


# =========================
# Skeleton to paths
# =========================


def skeleton_neighbours(skel: np.ndarray) -> dict:
    """
    Neighbours of every skeleton pixel, as {(row, col): [(row, col), ...]}.

    8-connected, but a diagonal step is left out when the two pixels also meet
    through an orthogonal pixel. Without that rule every staircase step of a
    one pixel wide line has three neighbours, looks like a point where lines
    meet, and cuts the line in two.
    """
    on = set(zip(*(a.tolist() for a in np.nonzero(skel))))
    nbrs = {}
    for r, c in on:
        out = [(r + dr, c + dc) for dr, dc in ORTHO if (r + dr, c + dc) in on]
        for dr, dc in DIAG:
            q = (r + dr, c + dc)
            if q in on and (r + dr, c) not in on and (r, c + dc) not in on:
                out.append(q)
        nbrs[(r, c)] = out
    return nbrs


def trace_paths(nbrs: dict) -> list:
    """
    Split the skeleton into paths that run from node to node, where a node is
    a pixel with other than two neighbours (an end or a junction). A closed
    loop with no node becomes one path that starts and ends on the same pixel.
    Returns a list of lists of (row, col).
    """
    nodes = {p for p, n in nbrs.items() if len(n) != 2}
    seen = set()

    def walk(start, nxt):
        path = [start, nxt]
        seen.update(((start, nxt), (nxt, start)))
        prev, cur = start, nxt
        while cur not in nodes:
            a, b = nbrs[cur]
            step = b if a == prev else a
            if (cur, step) in seen:
                break
            seen.update(((cur, step), (step, cur)))
            path.append(step)
            prev, cur = cur, step
        return path

    paths = [walk(p, q) for p in nodes for q in nbrs[p] if (p, q) not in seen]
    on_path = {px for path in paths for px in path}
    for p, n in nbrs.items():
        if p in on_path or p in nodes:
            continue
        loop = walk(p, n[0])
        on_path.update(loop)
        paths.append(loop)
    return paths


def path_length(path) -> float:
    """Length in pixels of a list or array of (row, col) pixels."""
    pts = np.asarray(path, dtype=np.float64)
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def prune_spurs(
    skel: np.ndarray,
    spur_px: float,
    radius=None,
    width_factor: float = 2.0,
    n_rounds: int = 3,
) -> np.ndarray:
    """
    Cut short side branches: lines that run from a free end to the point where
    they join another line. A branch is cut when it is shorter than spur_px,
    or shorter than width_factor times the distance from the centre line to
    the strip edge at the joining point (radius, the distance transform of
    the strip). Where the edge sticks out, the branch is about as long as that
    distance, so a wider strip has longer false branches. The joining pixel
    stays, so the main line is not broken. A few rounds, because cutting one
    branch can leave a new short end.
    """
    skel = skel.copy()
    for _ in range(n_rounds):
        nbrs = skeleton_neighbours(skel)
        degree = {p: len(n) for p, n in nbrs.items()}
        removed = 0
        for path in trace_paths(nbrs):
            ends = sorted((degree[path[0]], degree[path[-1]]))
            if not (ends[0] == 1 and ends[1] >= 3):
                continue
            junction = path[0] if degree[path[0]] >= 3 else path[-1]
            limit = spur_px
            if radius is not None:
                limit = max(spur_px, width_factor * radius[junction])
            if path_length(path) < limit:
                for px in path:
                    if degree[px] < 3:
                        skel[px] = False
                        removed += 1
        if removed == 0:
            break
    return skel


def linear_centre_lines(
    class_map: np.ndarray, hole_px: int, spur_px: float, width_factor: float
) -> np.ndarray:
    """
    The centre lines of the Linear class, one pixel wide.

    The Linear polygons were cut from a canopy height model, so they have gaps
    where the canopy is open. Around a gap the centre line splits in two, and
    a row of gaps gives a ladder with short lines across the strip. Those
    lines are not hedge, and they join the main line at both ends, so cutting
    side branches does not remove them. So gaps up to hole_px are filled
    first. A field ringed by hedges is far larger and stays open.
    """
    linear = remove_small_holes(class_map == LINEAR, max_size=hole_px)
    radius = ndimage.distance_transform_edt(linear)
    return prune_spurs(skeletonize(linear), spur_px, radius, width_factor)


# =========================
# Paths to crop polylines
# =========================


def _runs_inside(path: np.ndarray, r0: int, c0: int, size: int) -> list:
    """Pieces of a (K, 2) row/col path that lie inside one crop, as arrays."""
    inside = (
        (path[:, 0] >= r0)
        & (path[:, 0] < r0 + size)
        & (path[:, 1] >= c0)
        & (path[:, 1] < c0 + size)
    )
    edges = np.flatnonzero(np.diff(np.concatenate([[0], inside.view(np.int8), [0]])))
    return [path[s:e] for s, e in zip(edges[::2], edges[1::2]) if e - s >= 2]


def _split_long(points: np.ndarray, max_piece_px: float) -> list:
    """Split a path into pieces of equal length, none longer than max_piece_px."""
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    total = seg.sum()
    n = max(1, math.ceil(total / max_piece_px))
    if n == 1:
        return [points]
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    cuts = np.searchsorted(cum, np.arange(1, n) * total / n)
    bounds = [0, *cuts.tolist(), len(points) - 1]
    # Neighbouring pieces share their cut point, so no gap opens between them.
    return [points[s : e + 1] for s, e in zip(bounds[:-1], bounds[1:]) if e > s]


def crop_polylines(
    paths: list,
    skel: np.ndarray,
    r0: int,
    c0: int,
    size: int,
    num_points: int,
    min_length_px: float,
    max_piece_px: float,
) -> np.ndarray:
    """
    The centre lines of one crop, as (N, num_points, 2) xy pixel polylines.

    A connected line is kept or dropped as a whole, by its total length inside
    the crop. Filtering each path on its own would also drop the short pieces
    between two junctions of a hedge network, which are real hedge.
    """
    labels, _ = ndimage.label(
        skel[r0 : r0 + size, c0 : c0 + size], structure=np.ones((3, 3))
    )
    runs, comp = [], []
    for path in paths:
        for run in _runs_inside(path, r0, c0, size):
            runs.append(run)
            comp.append(labels[run[0, 0] - r0, run[0, 1] - c0])
    comp_length = {}
    for run, k in zip(runs, comp):
        comp_length[k] = comp_length.get(k, 0.0) + path_length(run)

    out = []
    for run, k in zip(runs, comp):
        if comp_length[k] < min_length_px:
            continue
        xy = np.stack([run[:, 1] - c0, run[:, 0] - r0], axis=1).astype(np.float64)
        for piece in _split_long(xy, max_piece_px):
            out.append(resample_polyline_equidistant(piece.tolist(), num_points))
    if not out:
        return np.zeros((0, num_points, 2), dtype=np.float32)
    return np.clip(np.asarray(out, dtype=np.float32), 0, size - 1)


# =========================
# One tile
# =========================


def tile_stem(region: str, tif_path: Path) -> str:
    """BB and TOP_33_382_5856.tif give BB_33_382_5856."""
    return f"{region}_{tif_path.stem.removeprefix('TOP_')}"


def convert_tile(
    tif_path: Path,
    region: str,
    shapes: list,
    out_root: Path,
    pixel_size_m: float,
    crop_px: int,
    num_points: int,
    min_length_px: float,
    max_piece_px: float,
    spur_px: float,
    width_factor: float,
    hole_px: int,
    overlay: bool,
) -> list:
    """Write the crops of one tile and return their crops.csv rows."""
    with rasterio.open(tif_path) as src:
        if src.count < 3 or src.dtypes[0] != "uint8":
            raise ValueError(f"{tif_path}: expected 8 bit RGB, got {src.dtypes}")
        H = round(src.height * abs(src.transform.e) / pixel_size_m)
        W = round(src.width * src.transform.a / pixel_size_m)
        rgb = src.read(
            [1, 2, 3], out_shape=(3, H, W), resampling=Resampling.average
        ).transpose(1, 2, 0)
        transform = src.transform * Affine.scale(src.width / W, src.height / H)
        crs = src.crs.to_string()

    class_map = np.zeros((H, W), dtype=np.uint8)
    if shapes:
        class_map = rasterize(
            shapes,
            out_shape=(H, W),
            transform=transform,
            fill=0,
            all_touched=False,
            dtype="uint8",
        )
    skel = linear_centre_lines(class_map, hole_px, spur_px, width_factor)
    paths = [
        np.asarray(p, dtype=np.int64) for p in trace_paths(skeleton_neighbours(skel))
    ]

    stem0 = tile_stem(region, tif_path)
    rows = []
    for i in range(H // crop_px):
        for j in range(W // crop_px):
            r0, c0 = i * crop_px, j * crop_px
            stem = f"{stem0}_r{i}c{j}"
            polylines = crop_polylines(
                paths, skel, r0, c0, crop_px, num_points, min_length_px, max_piece_px
            )
            mask = np.ascontiguousarray(class_map[r0 : r0 + crop_px, c0 : c0 + crop_px])
            image = np.ascontiguousarray(rgb[r0 : r0 + crop_px, c0 : c0 + crop_px])
            Image.fromarray(image).save(out_root / "images" / f"{stem}.png")
            np.savez_compressed(
                out_root / "polylines" / "all" / f"{stem}.npz",
                polylines=polylines,
                labels=np.zeros(len(polylines), dtype=np.int64),
                image_size=np.asarray([crop_px, crop_px], dtype=np.int32),
                class_mask=mask,
            )
            x_min, y_max = transform * (c0, r0)
            rows.append(
                {
                    "stem": stem,
                    "region": region,
                    "tile": tif_path.stem,
                    "row": i,
                    "col": j,
                    "x_min": round(x_min, 2),
                    "y_max": round(y_max, 2),
                    "crs": crs,
                    "n_lines": len(polylines),
                    "linear_share": round(float((mask == LINEAR).mean()), 5),
                }
            )
            if overlay and i == 1 and j == 1:
                save_overlay(
                    image, mask, polylines, out_root / "overlays" / f"{stem}.png"
                )
    return rows


def save_overlay(image, mask, polylines, out_path: Path) -> None:
    """The crop, the Linear polygons in green, the other woody classes in grey,
    and the centre lines in blue, so the labels can be checked by eye."""
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(image)
    ax.contour(mask == LINEAR, levels=[0.5], colors="lime", linewidths=0.8)
    other = (mask > 0) & (mask != LINEAR)
    ax.contour(other, levels=[0.5], colors="0.8", linewidths=0.6)
    for line in polylines:
        ax.plot(line[:, 0], line[:, 1], "-", color="deepskyblue", linewidth=1.5)
    ax.set_title(f"{out_path.stem}: {len(polylines)} lines")
    ax.set_axis_off()
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


# =========================
# Dataset
# =========================


def _tile_shapes(gdf, tif_path: Path) -> list:
    """The (polygon, classvalue) pairs that touch one tile."""
    with rasterio.open(tif_path) as src:
        tile_box = box(*src.bounds)
    hits = gdf.iloc[gdf.sindex.query(tile_box, predicate="intersects")]
    return list(zip(hits.geometry, hits["classvalue"].astype(int)))


def build_dataset(
    raw_root: Path,
    out_root: Path,
    regions: list,
    pixel_size_m: float = 0.25,
    crop_px: int = 1000,
    num_points: int = 20,
    min_length_px: float = 40.0,
    max_piece_px: float = 400.0,
    spur_px: float = 40.0,
    width_factor: float = 2.0,
    hole_px: int = 8000,
    limit_tiles=None,
    n_workers: int = 1,
    overlay_every: int = 20,
) -> None:
    for sub in ["images", "polylines/all", "overlays"]:
        (out_root / sub).mkdir(parents=True, exist_ok=True)
    # A crop left over from an earlier run with other settings would be scored
    # as if this run had made it.
    for stale in (out_root / "polylines" / "all").glob("*.npz"):
        stale.unlink()

    jobs = []
    for region in regions:
        tifs = sorted((raw_root / region / "TOP").glob("TOP_*.tif"))[:limit_tiles]
        gdf = gpd.read_file(raw_root / region / "SHP" / f"{region}_TOF.shp")
        with rasterio.open(tifs[0]) as src:
            if gdf.crs != src.crs:
                gdf = gdf.to_crs(src.crs)
        counts = gdf["classvalue"].astype(int).value_counts().sort_index()
        print(
            f"{region}: {len(tifs)} tiles, {len(gdf)} polygons, "
            + ", ".join(f"{CLASS_NAMES.get(k, k)} {n}" for k, n in counts.items())
        )
        for k, tif in enumerate(tifs):
            jobs.append(
                (
                    tif,
                    region,
                    _tile_shapes(gdf, tif),
                    out_root,
                    pixel_size_m,
                    crop_px,
                    num_points,
                    min_length_px,
                    max_piece_px,
                    spur_px,
                    width_factor,
                    hole_px,
                    k % overlay_every == 0,
                )
            )

    rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for k, tile_rows in enumerate(pool.map(convert_tile, *zip(*jobs))):
            rows.extend(tile_rows)
            if (k + 1) % 20 == 0 or k + 1 == len(jobs):
                print(f"  {k + 1}/{len(jobs)} tiles done")

    with open(out_root / "crops.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    n_lines = np.array([r["n_lines"] for r in rows])
    print(
        f"{len(rows)} crops from {len(jobs)} tiles in {out_root}: "
        f"{n_lines.sum()} lines, {(n_lines > 0).sum()} crops with a line, "
        f"most lines in one crop {n_lines.max()}"
    )
    for region in regions:
        sub = np.array([r["n_lines"] for r in rows if r["region"] == region])
        print(f"  {region}: {len(sub)} crops, {(sub > 0).mean():.1%} with a line")


def main() -> None:
    print_roots()
    build_dataset(
        # The four zips of Zenodo record 17468859, extracted here.
        raw_root=DATA_ROOT / "tof_germany/raw",
        out_root=DATA_ROOT / "tof_germany",
        regions=["BB", "NRW_N", "NRW_S", "SH"],
        # The pixel size and crop size of pdok_dataset3: 25 cm, 250 m.
        pixel_size_m=0.25,
        crop_px=1000,
        # Each label line is stored as 20 points, as in the PDOK labels.
        num_points=20,
        # Lines under 10 m in a crop are dropped, as in the PDOK labels.
        min_length_px=40.0,
        # Lines over 100 m are cut into pieces of at most 100 m. 20 points on
        # 100 m is one point every 5 m, so a bend is cut short by at most
        # about 2 m, well inside the 10 m of the score. The PDOK labels are
        # not cut. The score measures length, so the number of pieces does
        # not matter to it.
        max_piece_px=400.0,
        # A short side branch of the centre line is cut when it is under 10 m
        # (spur_px), or under 2 times the distance from the centre line to
        # the strip edge where it joins (width_factor). An edge that sticks
        # out makes a branch about as long as that distance; the 2 is a
        # margin. A real hedge that joins the strip is longer. Checked by eye
        # on the overlays, not tuned.
        spur_px=40.0,
        width_factor=2.0,
        # Canopy gaps up to 500 m2 (8,000 px of 0.0625 m2, about 22 x 22 m)
        # are filled before shrinking, so the centre line does not split
        # around them. A field ringed by hedges is larger and stays open.
        # Checked by eye on the overlays, not tuned.
        hole_px=8000,
        limit_tiles=None,  # None = every tile; a number converts the first n
        # One tile per worker process, about 1 GB each. 32 is the CPU job of
        # slurm/snellius_build_tof_germany_dataset.sh; a login node allows 4
        # CPUs and 8 GB per user (slowed above 4 GB), too little for the build.
        n_workers=32,
        overlay_every=20,  # an overlay of one crop of every 20th tile
    )


if __name__ == "__main__":
    main()
