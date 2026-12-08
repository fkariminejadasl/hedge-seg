"""
How fast is the line model, and how fast is the thinned-mask baseline?

Times both on the same GPU and the same val crops, for the paper's
supplementary material:

- line model: exp 9 (`detr_unet_polyline/9/9.pt`), built with the classes of
  scripts/train_detr_unet_polyline.py, forward pass plus the score cut-off of
  `detr_polyline_inference`, on crops zero-padded to 1024 px
- mask baseline: the UNet `semseg_unet/4/best_4.pt` forward pass on the GPU,
  then on the CPU, one process, the thinning, tracing and pruning of
  exps/probe_semseg_baseline.py at its best setting (mask cut-off 0.1, no
  pruning)

Images are loaded and normalised before timing, so disk and decoding are left
out for both; the copy to the GPU is timed. Each GPU timing synchronises the device and follows warm-up
batches. Per-crop times are the batch time divided by the batch size.

    PYTHONPATH=. /home/fatemeh/miniconda3/envs/hedge/bin/python \\
        exps/probe_inference_speed.py

Results (2026-12-08, laptop GPU RTX PRO 3000 Blackwell, 12 GB, 160 val crops;
the run of 2026-12-07 agrees within 1 ms):

- Line model, exp 9: 19.8 ms per crop at batch 8 (19.7 at batch 1),
  including the copy to the GPU and the score cut-off, plus 0.2 ms of line
  NMS on one CPU process: 20.0 ms in all.
- Mask baseline: the UNet forward pass 18.4 ms per crop at batch 8 (17.3 at
  batch 1), then thinning and tracing 48.2 ms on one CPU process: 66.6 ms,
  3.3 times the line model. The CPU part spreads over cores;
  exps/probe_semseg_baseline.py runs it on 8 processes.
- 1,000 km2 is 16,000 crops of 250 m, about 5.3 min for the line model on
  this GPU. Peak GPU memory with both models loaded at batch 8: 4.17 GB.
- The baseline gives 15.7 lines per crop here, as in
  exps/probe_semseg_baseline.py, so it runs the same post-processing.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "exps"))

import train_detr_unet_polyline as t  # noqa: E402
from probe_duplicate_lines import line_nms  # noqa: E402
from probe_polyline_pr import load_run  # noqa: E402
from probe_semseg_baseline import mask_to_lines  # noqa: E402
from train_semseg_unet_resnet18 import ResNet18UNet  # noqa: E402

from hedge_seg.metrics import meters_to_px  # noqa: E402
from hedge_seg.paths import CLUSTER_EXP_ROOT, DATA_ROOT  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_images(image_dir, stems):
    out = []
    for stem in stems:
        arr = np.asarray(Image.open(Path(image_dir) / f"{stem}.png").convert("RGB"))
        arr = (arr.astype(np.float32) / 255.0 - MEAN) / STD
        out.append(torch.from_numpy(arr).permute(2, 0, 1).contiguous())
    return torch.stack(out)


def build_line_model(cfg, device):
    """Exp 9's model, as main() in scripts/train_detr_unet_polyline.py builds it."""
    stage = t.FEATURE_STAGES["up3"]
    grid = cfg["pad_to"] // stage["stride"]
    backbone = t.ResNet18UNetFeatures(ckpt_path=None, feature_stage="up3", frozen=True)
    detr = t.DetrPolylineFromEmbeddings(
        in_dim=stage["channels"],
        num_classes=1,
        num_polylines=60,
        d_model=256,
        nhead=8,
        num_encoder_layers=1,
        num_decoder_layers=4,
        dim_feedforward=1024,
        dropout=0.01,
        grid_size=(grid, grid),
        num_points=20,
        aux_loss=True,
        query_embed_mode="detr",
        with_refine=True,
        cls_loss="ce",
        n_lidar_channels=0,
    )
    model = t.DetrPolylineFromImage(backbone, detr).to(device)
    t.load_checkpoint_flexible(model, cfg["line_ckpt"], key_candidates=["model"])
    return model.eval()


def time_gpu(fn, batches, device, n_warmup):
    for batch in batches[:n_warmup]:
        fn(batch)
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    n = 0
    for batch in batches[n_warmup:]:
        fn(batch)
        n += len(batch)
    torch.cuda.synchronize(device)
    return (time.perf_counter() - start) / n


def main(cfg):
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(device)}")
    stems = sorted(p.stem for p in Path(cfg["val_dir"]).glob("*.npz"))[: cfg["n_crops"]]
    images = load_images(cfg["image_dir"], stems)  # (N, 3, 1000, 1000)
    pad = cfg["pad_to"] - images.shape[-1]
    padded = torch.nn.functional.pad(images, (0, pad, 0, pad))
    print(f"{len(stems)} val crops loaded, padded to {cfg['pad_to']} for the lines")

    line_model = build_line_model(cfg, device)
    mask_model = ResNet18UNet(out_channels=2, pretrained=False)
    ckpt = torch.load(cfg["mask_ckpt"], map_location="cpu", weights_only=False)
    mask_model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    mask_model.to(device).eval()

    probs = []
    with torch.no_grad():
        for bs in cfg["batch_sizes"]:
            # Batches stay on the CPU and move inside the timed call, so the
            # host-to-device copy a real pipeline pays is counted.
            line_batches = [padded[i : i + bs] for i in range(0, len(padded), bs)]
            mask_batches = [images[i : i + bs] for i in range(0, len(images), bs)]

            def run_lines(x):
                t.detr_polyline_inference(
                    line_model,
                    x.to(device),
                    image_sizes=[(1000, 1000)] * len(x),
                    pad_sizes=[cfg["pad_to"]] * len(x),
                    score_thresh=0.90,
                    topk=60,
                )

            def run_mask(x):
                logits = mask_model(x.to(device))["mask_logits"]
                probs.append(torch.sigmoid(logits)[:, 0].cpu())

            s_line = time_gpu(run_lines, line_batches, device, cfg["n_warmup"])
            probs.clear()
            s_mask = time_gpu(run_mask, mask_batches, device, cfg["n_warmup"])
            print(
                f" batch {bs:>2}: lines {s_line * 1000:6.1f} ms per crop, "
                f"mask forward {s_mask * 1000:6.1f} ms per crop"
            )
        print(
            f" GPU memory peak: {torch.cuda.max_memory_allocated(device) / 1e9:.2f} GB"
        )

    # CPU post-processing of the baseline, one process, on the last batch size's
    # probabilities, quantised to 8 bit as exps/probe_semseg_baseline.py stores them.
    maps = [np.round(p.numpy() * 255).astype(np.uint8) for b in probs for p in b]
    start = time.perf_counter()
    n_lines = 0
    for prob in maps:
        lines = mask_to_lines(prob, 0.1, [0.0], 1.0)[0.0]
        n_lines += len(lines)
    s_post = (time.perf_counter() - start) / len(maps)
    print(
        f" mask thinning and tracing on the CPU, one process: {s_post * 1000:.1f} ms "
        f"per crop ({len(maps)} crops, {n_lines / len(maps):.1f} lines per crop)"
    )

    # The line model's only post-processing, line NMS (exps/make_nms_runs.py),
    # on one CPU process, on the stored exp 9 lines of the same crops.
    items = {it["stem"]: it for it in load_run(cfg["line_run_dir"])}
    start = time.perf_counter()
    for stem in stems:
        item = items[stem]
        keep = item["scores"] >= cfg["line_thresh"]
        if keep.any():
            line_nms(
                list(item["pred"][keep]), item["scores"][keep], meters_to_px(5), 0.5
            )
    s_nms = (time.perf_counter() - start) / len(stems)
    print(f" line NMS on the CPU, one process: {s_nms * 1000:.1f} ms per crop")


if __name__ == "__main__":
    root = DATA_ROOT / "pdok_dataset3_polylines"
    cfg = dict(
        line_ckpt=CLUSTER_EXP_ROOT / "detr_unet_polyline/9/9.pt",
        mask_ckpt=CLUSTER_EXP_ROOT / "semseg_unet/4/best_4.pt",
        image_dir=DATA_ROOT / "pdok_dataset3/images",
        val_dir=root / "polylines/val",
        n_crops=160,
        pad_to=1024,
        batch_sizes=[1, 8],  # 16 does not fit the laptop's 12 GB GPU
        n_warmup=2,  # batches
        # Stored exp 9 lines, for timing line NMS at the reported cut-off.
        line_run_dir=root / "inference/9_val_cluster_t0.05",
        line_thresh=0.95,
    )
    main(cfg)
