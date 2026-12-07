"""
Score the mask model as a line map: the segmentation baseline of the paper.

The ResNet18-UNet of scripts/train_semseg_unet_resnet18.py
(semseg_unet/4/best_4.pt) colours hedge pixels. It learned from each polyline
drawn 15 m wide, so the centre line of a predicted band is its guess for the
hedge. This probe thins the mask to a one-pixel skeleton, splits the skeleton
into polylines at end points and junctions, and scores them with
buffered_length_pr exactly like the polyline model (the aggregation is
imported from exps/probe_polyline_pr.py), on the same 3,098 val crops.

This is the usual pipeline the paper argues against: segment, then vectorize
by thinning and tracing. Two of its settings are swept, and the best F1 at
10 m is reported, as the score cut-off t is for the polyline model:
- mask_thresh: the pixel probability above which a pixel counts as hedge
- min_branch_m: end branches (spurs) and loose pieces shorter than this are
  removed, as the label cleaning drops lines under 10 m

The backbone never saw a val crop: its 5,000 crops are pdok_dataset2, which
the split keeps out of val. Its training data is closest to exp 1 (5,000
crops, this same backbone frozen), so compare it with exp 1 as well as exp 9.

Two stages, so the GPU part runs once. "probs" writes the mask probability of
every val crop as an 8-bit PNG to out_dir/probs. "lines" thresholds, thins,
traces, prunes and scores, and writes the polylines of every setting to
out_dir/lines/<stem>.npz (points and offsets per setting, no pickle). Edit the
cfg at the bottom and run:

    PYTHONPATH=. /home/fatemeh/miniconda3/envs/hedge/bin/python \\
        exps/probe_semseg_baseline.py

Results (2026-12-07, laptop, all 3,098 val crops, 10 m unless said):

- Best setting mask_thresh=0.1, min_branch_m=0: P 0.512, R 0.576, F1 0.542.
  At 5 / 15 m F1 0.415 / 0.600. The sweep is flat: all 20 settings give F1
  0.515 to 0.542, and mask_thresh=0.05 ties 0.1, so the best is not at an
  untested edge. Pruning spurs raises precision and costs more recall.
- The polyline model on the same crops: exp 9 F1 0.581 / 0.721 / 0.779 at
  5 / 10 / 15 m (t=0.90), and exp 1, which used this same backbone frozen
  and 5,000 crops, 0.489 / 0.640 / 0.717 (t=0.95). So even with matched data
  the lines beat the thinned masks by about 0.10 at 10 m.
- The thinned masks break hedges into pieces: 15.7 lines per crop at the best
  setting, against 2.14 labelled lines and 3.33 drawn by exp 9.
- By labelled lines per crop, F1: 1: 0.498, 2-3: 0.567, 4-6: 0.598, 7+:
  0.588. Exp 9 gives 0.759 / 0.699 / 0.657 / 0.582
  (exps/probe_polyline_pr.py). The gap is largest on quiet crops and gone
  on the most crowded ones, where the mask recall, 0.529, matches exp 9's
  0.519.

The first sweep, without mask_thresh=0.05, is kept next to the outputs as
run_probs_and_first_sweep.log.
"""

import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "exps"))

from probe_polyline_pr import BUFFERS_M, GT_BUCKETS, report  # noqa: E402
from train_semseg_unet_resnet18 import ResNet18UNet  # noqa: E402

from hedge_seg.metrics import (  # noqa: E402
    buffered_length_pr,
    f1,
    macro_average,
    meters_to_px,
    polyline_length,
)
from hedge_seg.paths import CLUSTER_EXP_ROOT, DATA_ROOT  # noqa: E402

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# -------------------------
# Stage 1: mask probabilities on the GPU
# -------------------------


class ValImages(Dataset):
    """The val crops, normalised as train_semseg_unet_resnet18.py does."""

    def __init__(self, image_dir, stems):
        self.image_dir = Path(image_dir)
        self.stems = stems

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, idx):
        stem = self.stems[idx]
        image = Image.open(self.image_dir / f"{stem}.png").convert("RGB")
        arr = np.asarray(image, dtype=np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous(), stem


def write_probs(cfg, stems):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet18UNet(out_channels=2, pretrained=False)
    ckpt = torch.load(cfg["ckpt"], map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt, strict=True)
    model.to(device).eval()

    prob_dir = Path(cfg["out_dir"]) / "probs"
    prob_dir.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(
        ValImages(cfg["image_dir"], stems),
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
        # fork, as _mp_context in scripts/train_detr_unet_polyline.py: the
        # Python 3.14+ default, forkserver, kills the workers here.
        multiprocessing_context="fork" if cfg["num_workers"] > 0 else None,
    )
    with torch.no_grad():
        for i, (images, batch_stems) in enumerate(loader):
            logits = model(images.to(device))["mask_logits"]
            probs = torch.sigmoid(logits)[:, 0].cpu().numpy()
            for prob, stem in zip(probs, batch_stems):
                img = np.round(prob * 255).astype(np.uint8)
                Image.fromarray(img).save(prob_dir / f"{stem}.png")
            if (i + 1) % 50 == 0:
                print(f"  probs: {(i + 1) * cfg['batch_size']} / {len(stems)} crops")


# -------------------------
# Stage 2: skeleton to polylines, then score
# -------------------------


def skeleton_adjacency(skel):
    """
    8-connected neighbours of every skeleton pixel, as (row, col) tuples.

    A diagonal step is dropped when an orthogonal two-step path covers it, so
    the corner of a staircase does not count as a junction.
    """
    ys, xs = np.nonzero(skel)
    pixels = set(zip(ys.tolist(), xs.tolist()))
    adj = {}
    for y, x in pixels:
        nbrs = []
        for dy, dx in NEIGHBOURS:
            q = (y + dy, x + dx)
            if q not in pixels:
                continue
            if dy and dx and ((y + dy, x) in pixels or (y, x + dx) in pixels):
                continue
            nbrs.append(q)
        adj[(y, x)] = nbrs
    return adj


def trace_skeleton(skel):
    """
    Split a skeleton into paths between end points and junctions.

    Returns a list of (path, kind), where path is a list of (row, col) pixels
    and kind is "spur" (one free end, one junction), "loose" (two free ends,
    or a closed loop) or "inner" (two junctions).
    """
    adj = skeleton_adjacency(skel)
    deg = {p: len(n) for p, n in adj.items()}
    nodes = {p for p, d in deg.items() if d != 2}
    used = set()
    paths = []

    for start in nodes:
        for first in adj[start]:
            if (start, first) in used:
                continue
            path, prev, cur = [start, first], start, first
            while cur not in nodes:
                nxt = [q for q in adj[cur] if q != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                path.append(cur)
            used.add((start, first))
            used.add((path[-1], path[-2]))
            free = (deg[path[0]] == 1) + (deg[path[-1]] == 1)
            kind = {0: "inner", 1: "spur", 2: "loose"}[free]
            paths.append((path, kind))

    # Closed loops have no end point or junction, so the walk above never
    # reaches them.
    on_path = {p for path, _ in paths for p in path}
    remaining = {p for p, d in deg.items() if d == 2} - on_path
    while remaining:
        start = remaining.pop()
        path, prev, cur = [start], None, start
        for _ in range(len(adj) + 1):
            nxt = [q for q in adj[cur] if q != prev]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            path.append(cur)
            if cur == start:
                break
            remaining.discard(cur)
        paths.append((path, "loose"))
    return paths


def to_xy(path):
    """(row, col) pixels to an (n, 2) float array of (x, y), like the labels."""
    return np.asarray(path, dtype=np.float64)[:, ::-1]


def mask_to_lines(prob_u8, mask_thresh, min_branch_px_list, simplify_px):
    """Polylines for one crop and one mask threshold, for each pruning length."""
    skel = skeletonize(prob_u8 > round(mask_thresh * 255))
    paths = [(to_xy(path), kind) for path, kind in trace_skeleton(skel)]
    paths = [(xy, kind, polyline_length(xy)) for xy, kind in paths if len(xy) >= 2]
    out = {}
    for min_px in min_branch_px_list:
        kept = [
            xy
            for xy, kind, length in paths
            if not (kind in ("spur", "loose") and length < min_px)
        ]
        out[min_px] = [approximate_polygon(xy, tolerance=simplify_px) for xy in kept]
    return out


def setting_key(mask_thresh, min_branch_m):
    return f"t{mask_thresh:g}_m{min_branch_m:g}"


def process_crop(job):
    stem, cfg = job
    prob = np.asarray(Image.open(Path(cfg["out_dir"]) / "probs" / f"{stem}.png"))
    gt = list(np.load(Path(cfg["gt_dir"]) / f"{stem}.npz")["polylines"])
    min_px = [meters_to_px(m) for m in cfg["min_branch_m"]]

    rows, arrays = {}, {}
    for thresh in cfg["mask_thresh"]:
        by_min = mask_to_lines(prob, thresh, min_px, cfg["simplify_px"])
        for min_m, px in zip(cfg["min_branch_m"], min_px):
            lines = by_min[px]
            key = setting_key(thresh, min_m)
            row = {"stem": stem, "n_pred": len(lines), "n_gt": len(gt)}
            for buf in BUFFERS_M:
                precision, recall = buffered_length_pr(lines, gt, meters_to_px(buf))
                row[f"p{buf}"] = precision
                row[f"r{buf}"] = recall
            rows[key] = row
            sizes = [len(xy) for xy in lines]
            arrays[f"{key}_offsets"] = np.concatenate([[0], np.cumsum(sizes)])
            arrays[f"{key}_points"] = (
                np.concatenate(lines).astype(np.float32)
                if lines
                else np.zeros((0, 2), np.float32)
            )

    np.savez_compressed(Path(cfg["out_dir"]) / "lines" / f"{stem}.npz", **arrays)
    return rows


def score_lines(cfg, stems):
    (Path(cfg["out_dir"]) / "lines").mkdir(parents=True, exist_ok=True)
    jobs = [(stem, cfg) for stem in stems]
    with get_context("fork").Pool(cfg["n_procs"]) as pool:
        per_crop = pool.map(process_crop, jobs, chunksize=8)

    settings = [
        setting_key(t, m) for t in cfg["mask_thresh"] for m in cfg["min_branch_m"]
    ]
    summary = {}
    print(f"=== semseg_unet/4 thinned to lines, {len(stems)} crops ===")
    for key in settings:
        rows = [crop[key] for crop in per_crop]
        n_pred = np.mean([r["n_pred"] for r in rows])
        report(rows, f"{key} {n_pred:.2f} lines/img", (10,))
        summary[key] = {
            f"{name}{buf}": macro_average(rows, f"{name}{buf}")
            for buf in BUFFERS_M
            for name in ("p", "r")
        }
        summary[key]["lines_per_crop"] = float(n_pred)

    best = max(settings, key=lambda k: f1(summary[k]["p10"], summary[k]["r10"]))
    rows = [crop[best] for crop in per_crop]
    print(f" best setting at 10 m: {best}")
    report(rows, best)
    print(" by GT line count, 10 m")
    for lo, hi in GT_BUCKETS:
        sub = [r for r in rows if lo <= r["n_gt"] <= hi]
        share = sum(r["n_gt"] for r in sub) / sum(r["n_gt"] for r in rows)
        report(sub, f"gt {lo}-{hi if hi < 1000 else '+'} ({share:.0%} of lines)", (10,))

    summary["best"] = best
    out = Path(cfg["out_dir"]) / "summary.json"
    out.write_text(json.dumps(summary, indent=1))
    print(f" summary written to {out}")


def main(cfg):
    stems = sorted(p.stem for p in Path(cfg["gt_dir"]).glob("*.npz"))
    if cfg["limit"]:
        stems = stems[: cfg["limit"]]
    print(f"{len(stems)} val crops from {cfg['gt_dir']}")
    if cfg["stage"] in ("probs", "all"):
        write_probs(cfg, stems)
    if cfg["stage"] in ("lines", "all"):
        score_lines(cfg, stems)


if __name__ == "__main__":
    root = DATA_ROOT / "pdok_dataset3_polylines"
    cfg = dict(
        ckpt=CLUSTER_EXP_ROOT / "semseg_unet/4/best_4.pt",
        image_dir=DATA_ROOT / "pdok_dataset3/images",
        # The val labels of every hedge run, the same 3,098 crops.
        gt_dir=root / "polylines/val",
        out_dir=root / "inference/semseg4_val",
        # "all" redoes the GPU stage too, about 2 min; "lines" reuses out_dir/probs.
        stage="all",  # "probs", "lines" or "all"
        limit=None,  # a number scores only the first crops, for a smoke test
        batch_size=8,
        num_workers=4,
        n_procs=8,
        mask_thresh=(0.05, 0.1, 0.3, 0.5, 0.7),
        min_branch_m=(0, 5, 10, 20),
        # Douglas-Peucker on the traced pixels, 1 px = 0.25 m. Only shrinks the
        # stored lines; the metric resamples every 1 m anyway.
        simplify_px=1.0,
    )
    main(cfg)
