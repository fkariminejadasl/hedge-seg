# Experiment log

Raw notebook of individual runs, terse style. The results table is in
docs/status.md, the lessons in docs/lesson_learned.md and the scripts in
docs/descriptions.md.

Config shorthand for detr_polyline rows:
epochs, n_polyline (num_queries), n_points (num_points), eos_coef,
dino grid (14 or 16), then extras. grid size (14,14) or (16,16).

## How each dataset was made

Which script built which directory, and from what. Kept here rather than only
in the script docstrings, because datasets get deleted to free inodes and then
have to be rebuilt from nothing but this table. Sizes are on the laptop.

| dataset                                                                            | built by                                                                                                                                                           | from                                                                                                                                                                                                                                                                                                                    | size                                                                                           |
| ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `pdok_dataset2` (5,000 crops)                                                      | `scripts/data/build_pdok_wms_dataset.py`                                                                                                                           | the first 5,000 crops of the pdok_dataset3 sampling, same centres and stems, but a separate download from `Actueel_ortho25` (files dated 2026-05-28), so the pixels differ slightly. Trained the backbone `semseg_unet/4/best_4.pt` through `pdok_dataset_semseg2` (`scripts/data/convert_pdok_polylines_to_semseg.py`) | 7.6 GB, 10,000 files                                                                           |
| `pdok_dataset3` (30,000 crops)                                                     | `scripts/data/build_pdok_wms_dataset.py`                                                                                                                           | PDOK WMS layer `Actueel_ortho25` (2025 photos; rebuild with `2025_ortho25`) plus `Top10NL2023_..._heg.shp`, 250 m crops at 1000 px, sampled one per polyline                                                                                                                                                            | 46 GB, 60,000 files                                                                            |
| `pdok_dataset3_polylines`                                                          | `scripts/data/convert_pdok_polylines_to_detr_polyline.py`                                                                                                          | `pdok_dataset3/labels/*.json`                                                                                                                                                                                                                                                                                           | 119 MB, 30,000 files                                                                           |
| `pdok_dataset3_polylines/lidar_patches.npy`                                        | `scripts/data/build_lidar_patches.py`                                                                                                                              | the 6 AHN4 metric GeoTIFFs in `/home/fatemeh/Downloads/hedge/LiDAR_metrics_AHN4`, 16 GB, laptop only                                                                                                                                                                                                                    | 450 MB, 2 files                                                                                |
| `pdok_dataset3_polylines/labels_top10nl2025/val`                                   | `exps/probe_label_year.py`                                                                                                                                         | `Top10NL2025_inrichtingselementen_lijn_heg.shp` clipped to the 3,098 val crops (`bbox_world` of `pdok_dataset3/labels/*.json`), cleaned like the 2023 labels                                                                                                                                                            | 13 MB, 3,098 files                                                                             |
| `pdok_dataset3_polylines/inference/semseg4_val`                                    | `exps/probe_semseg_baseline.py`                                                                                                                                    | `semseg_unet/4/best_4.pt` on the 3,098 val crops of `pdok_dataset3/images`: `probs/` the mask probability as 8-bit PNG, `lines/` the thinned and traced polylines of every setting                                                                                                                                      | 234 MB, 6,199 files                                                                            |
| `pdok_test` (3,000 crops, 2026-12-08; rebuilt from code, not backed up)            | `exps/probe_test_set.py`, stage build, from the committed centre list `exps/probe_test_set_crops.csv`; a rebuild was checked identical to the pixel (stage verify) | PDOK WMS `2025_ortho25` and `Top10NL2023_..._heg.shp`, hedge-centred crops in the val blocks of the split (seed 42, 5 km, 20%), none overlapping a pdok_dataset3 crop or another test crop (asserted), sampling seed 2026                                                                                               | 3,000 images and 3,000 labels                                                                  |
| `pdok_test_polylines`                                                              | `exps/probe_test_set.py`, stages build to score                                                                                                                    | `pdok_test/labels`, cleaned like the val labels (`polylines/test`, 4,113 lines); `inference/` holds the runs of exps 9, 1 and 11, their `_nms` copies, and `semseg4_test`                                                                                                                                               |                                                                                                |
| `pdok_dataset3_tree_polylines` (2026-09-16)                                        | same converter, with `treeline_shp` and `val_stems_file` set                                                                                                       | `pdok_dataset3/labels/*.json` plus `Top10NL2023_..._bomenrij.shp`                                                                                                                                                                                                                                                       | 119 MB, 29,998 files                                                                           |
| `pdok_dataset_semseg2`                                                             | `scripts/data/convert_pdok_polylines_to_semseg.py`                                                                                                                 | `pdok_dataset2`. The laptop copy is older: 10 crops (8 train, 2 val) of a laptop download, the same files as in `pdok_dataset_yolo_seg2` and `pdok_dataset_yolo_bbox2`. Rebuild it for the 5,000 the backbone trained on                                                                                                | 15 MB, 31 files                                                                                |
| `pdok_dataset_semseg3`                                                             | `scripts/data/convert_pdok_polylines_to_semseg.py`                                                                                                                 | `pdok_dataset3`                                                                                                                                                                                                                                                                                                         | deleted 2026-11-16                                                                             |
| `pdok_dataset_yolo`                                                                | `scripts/data/convert_pdok_polylines_to_yolo_{bbox,seg}.py`                                                                                                        | `pdok_dataset`                                                                                                                                                                                                                                                                                                          | deleted 2026-11-16                                                                             |
| `pdok_dataset_yolo3`                                                               | `scripts/data/convert_pdok_polylines_to_yolo_{bbox,seg}.py`                                                                                                        | `pdok_dataset3`; the data of detect_ultralytics 3 and seg_ultralytics 1                                                                                                                                                                                                                                                 | deleted 2026-11-16                                                                             |
| `pdok_dataset`                                                                     | an early version of `scripts/data/build_pdok_wms_dataset.py`                                                                                                       | the first, smaller PDOK download; the source of `pdok_dataset_yolo`, for detect_ultralytics 1 and 2                                                                                                                                                                                                                     | deleted 2026-11-16                                                                             |
| `test_*` lidar crop datasets, and `move.zip`                                       | `scripts/data/build_lidar_training_dataset.py`                                                                                                                     | the AHN4 rasters and the hedge shapefile; the data of the DINOv3 runs                                                                                                                                                                                                                                                   | deleted 2026-11-16, except `test_mini_gt`, the reference copy of `tests/test_training_data.py` |
| `satellite_downloads`                                                              | `exps/download_dutch_satellite_data.py`                                                                                                                            | SuperView 30 cm tiles of Leersum from the Satellietdataportaal                                                                                                                                                                                                                                                          | deleted 2026-11-16                                                                             |
| `tof_germany` (6,400 crops, 2026-11-23; on the laptop only the labels and results) | `scripts/data/build_tof_germany_dataset.py`, as the CPU job `slurm/snellius_build_tof_germany_dataset.sh`                                                          | the German TOF dataset, Zenodo record 17468859: four zips in `tof_germany/zips/`, extracted into `tof_germany/raw/<region>/{TOP,SHP}`                                                                                                                                                                                   | images 11 GB and labels 82 MB, 12,800 files; `raw/` 38 GB, `zips/` 32 GB                       |

Things that are not in the script docstrings and cost a day each when
forgotten:

- **The crop numbers have gaps.** A failed WMS request leaves a gap, and the
  download runs on past the end to reach its count. `pdok_dataset3` lacks
  `pos_029989`, `pos_029998`, `pos_030000` and `pos_030001` and runs on to
  `pos_030003`; `pdok_dataset2` lacks `pos_004997` and runs to `pos_005000`.
  The tree row dataset has 26,900 train crops, not 26,902, because the
  first build named the two missing crops (`exps/probe_dataset_stem_mismatch.py`).

- **A failed request can also return an image.** In the cluster copy,
  `pos_001893` is one solid blue colour, and every cluster run trained on it, 1
  of 26,902 crops. It is the only one (`exps/probe_failed_downloads.py`). The
  laptop copy is a real photo from an earlier download.

- **The cluster `lidar_patches.npy` has no patch for `pos_030002` and
  `pos_030003`.** The laptop file has, since it was rebuilt on 2026-11-09. For
  exp 6 the two crops were moved out of the cluster's
  `pdok_dataset3_polylines/polylines/train`, so it trained on 26,900 crops. On
  2026-09-29 they were moved back for exps 7 to 9, which have no lidar, so the
  split is 26,902 again, exactly exp 2's. A lidar run on the cluster needs the
  laptop file copied over first.

- `pdok_dataset3` was downloaded from `Actueel_ortho25`, which is not a fixed
  layer: it serves the newest flight, the 2025 photos today, and will become
  2026 later. The builder now asks for `2025_ortho25`. **Even that does not
  give back the stored images byte for byte:** four stored crops differ from a
  fresh `2025_ortho25` download by 5.6 to 13 mean pixel value, against 21 to
  41 for `2024_ortho25` (`exps/probe_image_label_dates.py`). So a rebuild gets
  the same photos, not the same files. Keep the images.

- The split depends on `pdok_dataset2/labels`, through `avoid_label_dirs`, so
  a converter run needs all 5,000 of them. With them it gives train 26,902 /
  val 3,098 (`exps/probe_split_reproduces.py`). `pdok_dataset3_tree_polylines`
  was built with `val_stems_file` set to the val stems of cluster run 2
  (`/home/fatemeh/Downloads/hedge/cluster_val_stems.txt`), which pins the
  same split. That file lists the cluster val folder, made with
  `ssh me "ls /projects/prjs1025/data/hedge/pdok_dataset3_polylines/polylines/val" > /home/fatemeh/Downloads/hedge/cluster_val_stems.txt`.

- `tof_germany`, in five steps, about 1.5 hours plus queue time. It takes 81 GB
  with everything kept, 49 GB when the zips are deleted after unzipping.
  Inference and scoring need only `images/`, `polylines/` and `crops.csv`,
  11 GB.

  1. Download the four zips, 33.8 GB, about 25 minutes with the four in
     parallel: `Z=https://zenodo.org/api/records/17468859/files` and
     `curl -L -o <region>.zip $Z/<region>.zip/content`. Check the md5 sums:
     BB `cf89b76f2f9d699861e637d2d3f5f645`, NRW_N
     `56a2db616543fed97a1efe9b9419850b`, NRW_S
     `3b91cb73d6c79c12f36bb06364989402`, SH
     `4e68945f545d51bac0506f48c5c5e5ea`.
  1. Unzip into `tof_germany/raw/`: 38 GB, 424 files, about 17 minutes.
  1. Build with `sbatch slurm/snellius_build_tof_germany_dataset.sh`: 4
     minutes on 32 rome cores, about 1 GB per worker. It writes 11 GB in
     12,800 files.
  1. Infer. In `scripts/train_detr_unet_polyline.py` set `mode="infer"`,
     `image_dir=DATA_ROOT / "tof_germany/images"`,
     `infer_polyline_dir=DATA_ROOT / "tof_germany/polylines/all"` and
     `infer_out_dir=DATA_ROOT / "tof_germany/inference"`. Keep
     `infer_score_thresh=0.05`, and pick `infer_ckpt`, `10/10.pt` or
     `9/9.pt`. The checkpoints sit in cluster `~/exps/hedge`, not in the
     project space, and in its laptop mirror. Submit a copy of
     `slurm/snellius_detr_unet_polyline.sh` with `--time=01:00:00` and its
     own `-o` line. Restore the cfg only once the log shows the run has
     started. A run takes about 2.5 minutes on one A100 and writes 6,400
     predictions and 6,400 label links, 89 MB for exp 10 and 34 MB for
     exp 9.
  1. Score with `exps/probe_tof_germany.py`, 34 minutes on one CPU, which a
     login node can do. `exps/probe_tof_germany_figures.py` takes seconds.
     `exps/probe_tof_centre_lines.py` takes 3 minutes and needs `raw/`.

  Without the cluster: run the builder with `python`, with `n_workers` set
  so the workers fit in memory, about 1 GB each. Infer by running the
  training script with the same cfg on a machine with a GPU.
  `hedge_seg/paths.py` finds the data and run folders on either machine.

  Band 4 of every tile is near infrared, although NRW_N calls it alpha and
  NRW_S calls all bands gray; the builder reads bands 1 to 3, which are red,
  green and blue everywhere. BB stores `classvalue` as text. The zips hold no
  split lists.

- The lidar patch file has to be built on the laptop, because the 16 GB of AHN4
  rasters are only there. It is keyed by stem, so one file serves any dataset
  and any split. Copy the `.npy` and its `_stems.json` to the cluster together.

Check `myquota prjs1025` before building any of these. One 30,000-crop dataset
is 60,000 inodes.

## Reference

Timing: 2 min per epoch for 17,381 images on an A100 40GB.

Parameter counts:

- ResNet18: 11.7 M
- ResNet18-UNet: 14.4 M
- Diffusion: 6.1 M

MapTR image/feature/BEV grid sizes:

| Model          | Resized input | Padded image | Feature grid |  BEV grid |
| -------------- | ------------: | -----------: | -----------: | --------: |
| MapTR-nano R18 |     320 x 180 |    320 x 192 |       10 x 6 |   80 x 40 |
| MapTR-tiny R50 |     800 x 450 |    800 x 480 |      25 x 15 | 200 x 100 |

## Overfitting (laptop), detr_polyline on DINO embeddings

experiment: epochs, n_polyline, n_points, eos_coef, dino grid, extras, dataset

- detr_polyline_3: 3000, 100, 10, eos=.064_256, dino_14, wd=1e-2, dropout=0.1, giou=1, test_64_256_tiny
- detr_polyline_4: 3000, 100, 10, eos=.5, dino_14, wd=1e-2, dropout=0.1, giou=1, test_64_256_tiny
- detr_polyline_5: 3000, 100, 20, eos=.1, dino_14, wd=1e-2, dropout=0.1, giou=1, test_256
- detr_polyline_6: 3000, 450, 20, eos=.1, dino_14, wd=1e-2, dropout=0.1, giou=1, test_256
- detr_polyline_7: 3000, 450, 20, eos=.5, dino_14, wd=1e-2, dropout=0.1, giou=1, test_256
- detr_polyline_8: 3000, 450, 20, eos=.5, dino_16, wd=1e-2, dropout=0.1, giou=1, test_256_dino256
- detr_polyline_9: 3000, 16, 20, eos=.5, dino_16, wd=0, dropout=0, giou=0, test_256_dino256
- detr_polyline_10: 3000, 100, 20, eos=.1, dino_16, wd=1e-2, dropout=0.01, giou=1, test_256_dino256

overfit 10 has all defaults except dropout. Dropout larger than 0.01 collapses.
(11, (10,2)) -> test_64_256_tiny. (11, (20,2)) -> test_256, test_256_dino256
(same but dino seq_length differs). Ranking: 3, 8 < 6 < 4, 7 < 5. loss 4 was
lower when only 2 polylines; with 11 it is higher.

## snellius detr_polyline (DINO embeddings)

Data, the lidar crops: at most 441 polylines in a 256 x 256 crop, 276 after
dropping those under 10 px, 20 points per polyline, 17,000 crops. 691,006
polylines, 4,121 closed, some only nearly closed (start and end close
together), e.g. test_256_None.

- best_detr_polyline_1: 500, 100, 20, eos=.1, dino_14, wd=1e-2, dropout=0.1, giou=1, batch=1280, test_256 -> no collapse.
  Max 441 polylines in some images, image 256x256, DINOv3 resized to 224.
  Top-20 scores 0.75-0.96, detections not good but show some linear structure.
- best_detr_polyline_2: 500, 100, 10, eos=.1, dino_14, wd=1e-2, dropout=0.1, giou=1, batch=256, test_64_256 -> collapse.
  Max 82 polylines, image 64->256 upsampled. Top-20 scores ~0.13, all stacked in the center.
- best_detr_polyline_3: 1000, 128, 10, eos=.2, dino_16, wd=1e-2, dropout=0.1, giou=0, batch=1024, test_256_None -> collapse.
  Used original DINOv3 size (no resize). Same collapse.
- best_detr_polyline_4: 500, 100, 10, eos=.1, dino_16, wd=1e-2, dropout=0, giou=1, batch=1024, test_256_None -> no collapse.
  Not good, but line structure around the ground truth.
- best_detr_polyline_5: 500, 276, 10, eos=.1, dino_16, wd=1e-2, dropout=0, giou=1, batch=768, test_256_None.
  Max polylines, lowered batch to fit memory.
- best_detr_polyline_6: 500, 276, 10, eos=.1, dino_16, wd=1e-2, dropout=0, giou=1, batch=768, test_256_None, n_enc=2, n_dec=2.
  Smaller model (from 4/4).
- best_detr_polyline_7: 500, 276, 10, eos=.1, dino_16, wd=1e-2, dropout=0, giou=1, batch=512, test_256_None, aux loss.
  stage1 (above), stage2 (batch=512, lr=1e-4, 200 ep), stage3 (batch=256, lr=3e-5, 200 ep).
- best_detr_polyline_8: as 7, remove image contrast. Same as 7 (distribution good, not locations).

## detr_polyline_rel (DINO embeddings)

- 1: 10, 276. Slow convergence but result looks better than the non-relative one.

## detect_ultralytics (YOLO bbox, pdok_dataset_yolo, 1000x1000, 250m)

bbox 3900/903.

- 1: yolo26l, 800/200, batch=16, 2000 ep, imgsz=1000 -> best=176, stop=276, not great.
- 2: yolo26n, 800/200, batch=16, 2000 ep, imgsz=1000 -> better than 1.
- 3: from 2/last.pt, 24000/6000 (47h, 1 GPU, budget ran out at 559). Better.

## seg_ultralytics (YOLO-seg, 24000/6000)

- 1: batch=64, 3M params, yolo26n-seg last, epoch=1183 (1400 requested, 72h,
  4 GPU, stopped on time). Good result but not all detected. 3.65 min/epoch.
  For 1 epoch, batch=16 with yolo26m-seg (26M params) took 12.46 min.

## semseg_unet (ResNet18-UNet)

- 1: 1000 img (800/200), centerline_weight=.5, threshold=.5, 20 ep, batch=32, pdok_dataset_semseg (0:00:25/ep)
- 2: 1000 img, centerline_weight=0, threshold=.5, 20 ep, batch=32, pdok_dataset_semseg
- 3: 1000 img, centerline_weight=0, threshold=.1, 20 ep, batch=32, pdok_dataset_semseg
- 4: 5000 img (4000/1000), centerline_weight=0, threshold=.1, 50 ep, batch=32, pdok_dataset_semseg2 (0:01:40/ep). backbone for polyline runs.
- 5: 30000 img (24000/6000), centerline_weight=0, threshold=.1, 50 ep, batch=32, pdok_dataset_semseg3 (0:08:27/ep). checked only 1 epoch.

## detr_unet_polyline (ResNet18-UNet backbone, image input)

- test set, 2026-12-08, laptop, `exps/probe_test_set.py`. 3,000 new crops in
  the val blocks overlapping no existing crop (asserted), scored once at the
  settings fixed on val. F1 at 10 m: exp 9 0.755, exp 11 0.764 (self-overlap
  0.154), exp 1 0.681, thinned mask 0.528. The test crops hold 1.37 lines
  per crop against 2.14 on val. Build 2 min, inference and scoring about 10
  min. Details in the probe docstring.

- paper eval, 2026-12-08, laptop, no training. Branch `paper_eval`.
  **The model draws a second line on many hedges; line NMS removes them.**

  - `exps/probe_redundancy.py`: self-overlap within 5 m at t=0.90, exp 9
    0.328, exp 11 0.355, exp 2 0.342, labels 0.010, thinned mask 0.238.
    Redundancy (Wiedemann et al.) tried and rejected: line ends bias it.
  - `exps/probe_duplicate_lines.py`: line NMS (5 m, half covered) on exp 9 at
    t=0.90: F1 0.721 to 0.704, self-overlap 0.328 to 0.062, drawn length 1.36
    to 1.04 times the labels.
  - `exps/make_nms_runs.py` wrote `<run>_nms` for the 12 inference runs of the
    paper (the gt links point at the same labels). `exps/paper_tables.py`
    scored them all, 27 min on one process; output kept as
    `pdok_dataset3_polylines/paper_tables_nms.txt`. Headline: exp 9 F1 0.710
    at t=0.95 (the best cut-off moved up from 0.90), exp 11 0.728 at t=0.90
    with self-overlap 0.175, thinned mask 0.542 (0.539 with NMS by length),
    exp 10 woody 0.703.
  - The figures were remade on the NMS runs; the crop rule picked new crops
    (`exps/paper_figure_qualitative.py` docstring). Inference with NMS: 20.0
    ms per crop, NMS 0.2 ms of it (`exps/probe_inference_speed.py`).

- 11 scored, 2026-12-08. **The box loss raises the length F1 and bends the
  lines.** The job hit its 18 h limit in epoch 44: epochs took 24:25 against
  17:07 for exp 9, because the box and GIoU terms also enter the matching.
  Only `best_11.pt`, epoch 40 (lowest eval loss), exists. Copied to the
  laptop, identical by checksum. Inferred on the laptop at t=0.05 into
  `pdok_dataset3_polylines/inference/best_11_val_t0.05`.

  At t=0.90 (`exps/probe_polyline_pr.py`, output kept as
  `pdok_dataset3_polylines/probe_polyline_pr_exp11.txt`):

  | run           | F1 5 m | F1 10 m | F1 15 m | lines/crop | straightness | bent < 0.85 |
  | ------------- | ------ | ------- | ------- | ---------- | ------------ | ----------- |
  | exp 9, ep 45  | .581   | .721    | .779    | 3.33       | .933         | .123        |
  | exp 11, ep 40 | .641   | .737    | .778    | 2.40       | .743         | .546        |
  | labels        |        |         |         | 2.14       | .909         | .220        |

  The rule written before the run said within 0.02 of 0.721 at 10 m means
  no measurable effect, and +0.016 is inside that. The 5 m gain, +0.060, is
  not. The geometry is far from the labels, so the length metric is likely
  rewarding lines that fold back over a hedge, which add matched length.
  `exps/figure_exp9_vs_exp11.py` draws both on the four crops of the paper
  figure: exp 11 lines run back and forth over the tree rows of pos_012833,
  and on all four crops its F1 is lower than exp 9's. Next: a measure of
  redundant length, as in Wiedemann et al. 1998, so the score sees this.

- 11 setup, 2026-12-07, branch `box_loss_ablation`. Exp 9 with the box loss
  on: `loss_bbox=2.0` and `loss_bbox_giou=2.0`, the criterion defaults. The
  second also adds a GIoU term of 2.0 to the matching cost. Everything else is
  the exp 9 cfg, checked line by line against `9_27354321.out`.

  Why: the paper says box, length and direction losses hold zigzags in place,
  but that was seen on the DINOv3 models only, never measured on this recipe
  (`docs/lesson_learned.md`, "Only the ordered point loss teaches point
  order").

  How it is to be read, written before the run: hedge F1 at 10 m under 0.701
  (exp 9 minus the 0.02 bar) means the box loss hurts; within 0.02 of 0.721
  means no measurable effect on this recipe. Either way, look at the figures
  for zigzags and loops, and compare straightness with exp 9 (0.933).

  Smoke test passed on the laptop with the backbone training at batch 8: 6
  epochs, 3 eval to train switches in 47 s, `bbox_giou` about 0.90 and falling
  slowly.

  Job 30313435, gpu_a100, git 79780db, `--time=18:00:00`, started 2026-12-07
  13:16. The log shows train 26,902 / val 3,098, 20.2M trainable weights, the
  head at lr 1e-4 and the backbone at 1e-5, and no lidar line.

- paper checks, 2026-12-07, laptop, no training. Branch `paper_baselines`.

  Mask baseline (`exps/probe_semseg_baseline.py`). The backbone
  `semseg_unet/4/best_4.pt` on the 3,098 val crops, masks thinned to a
  one-pixel skeleton, split at end points and junctions into polylines,
  scored with `buffered_length_pr`. Swept mask cut-off 0.05 / 0.1 / 0.3 /
  0.5 / 0.7 and spur pruning 0 / 5 / 10 / 20 m: F1 at 10 m 0.515 to 0.542.
  Best, cut-off 0.1 and no pruning: P .512, R .576, F1 .415 / .542 / .600 at
  5 / 10 / 15 m, 15.7 lines per crop. GPU stage about 2 min, line stage about
  2 min on 8 processes. The probability maps (8-bit PNG) and the traced lines
  are kept in `pdok_dataset3_polylines/inference/semseg4_val`.

  Exp 9 error analysis, all at t=0.90 on `9_val_cluster_t0.05`:

  - `exps/probe_polyline_pr.py`: recall at 10 m 0.819 / 0.680 / 0.617 /
    0.519 on crops with 1 / 2-3 / 4-6 / 7+ hedges. Campsites F1 0.628 against
    0.732. Output kept as `pdok_dataset3_polylines/probe_polyline_pr_exp9.txt`.
  - `exps/probe_treeline_overlap.py`, now on all val crops: 19.4% of the
    unmatched length within 10 m of a tree row, 0.8% near another hedge. The
    300-crop sample gave 23.9%.
  - `exps/probe_score_quality.py`: correct bent median score 0.511, wrong
    straight 0.959, AUC 0.751 overall, 0.640 in the bent group.

  Label year (`exps/probe_label_year.py`). The 2023 labels rebuilt from the
  shapefile equal the stored ones on all 3,098 crops. Top10NL2025 on the same
  crops: 6,511 lines and 832.6 km against 6,643 and 847.3 km (-1.7%). Exp 9
  against the 2025 labels: F1 .578 / .716 / .773 against .581 / .721 / .779.

  Each probe also wrote its full output next to the run, as
  `probe_*_exp9.txt` in `pdok_dataset3_polylines`.

  Inference speed (`exps/probe_inference_speed.py`, laptop GPU RTX PRO 3000,
  160 val crops): exp 9 19.8 ms per crop; the mask baseline 18.7 ms on the
  GPU and 49.3 ms of thinning and tracing on one CPU process, 68.0 ms in all.

  Paper figure (`exps/paper_figure_qualitative.py`): labels, thinned mask and
  exp 9 on pos_012092, pos_006763, pos_012833 and pos_028656, written to
  `hedge-geom-paper/fig/qualitative.jpg`.

- Germany scored, 2026-11-23. **The model finds German hedgerows and tree
  lines about as well as Dutch ones, but draws far too many other lines.**
  Exp 10 woody line F1 at 10 m 0.429, against 0.722 on the Dutch val crops.

  Data: `tof_germany`, 6,400 crops of 250 m at 25 cm from all 400 tiles of
  the TOF dataset. Labels are the centre lines of its Linear class
  (hedgerows and tree lines); 4,319 crops have one, 6.55 pieces each on
  average. Built by job 29622254 (rome, 3:51). No training.

  Inference at t=0.05 on all 6,400 crops, gpu_a100, git f0e63a8 with the
  inference cfg of the `tof_germany` rebuild notes above: exp 10 `10.pt`,
  job 29623721, 2:23; exp 9 `9.pt`, job 29623762, 2:04. Logs in cluster
  `~/exps/hedge/detr_unet_polyline/infer_tof_{10_29623721,9_29623762}.out`.

  10 m, crops with a line, each run at t=0.90 and at its best t
  (`exps/probe_tof_germany.py`). Skill is real recall minus null recall:

  | run    | t    | P    | R    | F1       | skill |
  | ------ | ---- | ---- | ---- | -------- | ----- |
  | exp 10 | 0.70 | .305 | .726 | **.429** | .518  |
  | exp 10 | 0.90 | .304 | .580 | .399     | .426  |
  | exp 9  | 0.05 | .247 | .592 | .348     | .398  |
  | exp 9  | 0.90 | .179 | .220 | .197     | .134  |

  - Exp 10 skill peaks at 0.531 (t=0.40). On the Dutch val crops it is 0.501
    at t=0.90 (`exps/probe_recall_null_model.py`). So finding carries over;
    fewer lines pass t=0.90 here, which is why the best t fell to 0.60 to
    0.70.
  - Precision is the drop. Exp 10 at t=0.90, all crops: 24.9% of the drawn
    length on a label line, 5.9% on a Linear strip off its centre line, 18.2%
    near forest, 3.5% near a patch, 12.6% near a single tree, 35.0% near
    nothing labelled. Against the Linear polygons, precision is 0.378.
  - Crops with no line (2,081): exp 10 draws on every one, 464 m per crop.
  - By region, exp 10 F1 at t=0.90: SH .465, NRW_S .404, BB .375,
    NRW_N .333. At 5 / 15 m: .261 / .468.
  - Exp 9 is worse at every cut-off and best at the lowest. It never learned
    tree lines, which most of the Linear class is.
  - By eye, 6 random crops each: lines across bare harvested fields, along
    roads and village streets, along forest edges, and two lines on one wide
    strip (`exps/probe_tof_germany_figures.py`, figures in
    `tof_germany/figures/`).

  Checks. Both checkpoints loaded at epoch 45 with no missing keys. Each run
  holds 6,400 predictions and 6,400 label links. Where a tree line is
  labelled the drawn lines sit on it, so the frames agree. The label lines
  were checked on overlays first: without filling canopy gaps, the centre
  lines split around each gap and drew short lines across the strips
  (`exps/probe_tof_centre_lines.py`).

  Inference runs kept at
  `/projects/prjs1025/data/hedge/tof_germany/inference/{10,9}_all_t0.05`.

- 10 scored, 2026-11-09. **One woody line class gives the best woody line
  map, and the hedges are unchanged.** Woody line F1 at 10 m 0.722, against
  0.676 for exp 9 and 0.654 for exp 5. Hedge recall skill 0.483 against exp
  9's 0.473, inside the luck of a new seed.

  Setup: exp 9 with one change, the tree row dataset read with
  `merge_classes=True`, which sets every label to 0. No new dataset. Job
  28924884, A100, git a67418c, 45 epochs in 12:59, 17:07 per epoch like exp 9.
  26,900 train crops (the two the cluster lacks), the same 3,098 val crops.
  `best_10.pt` is epoch 35, the lowest eval loss; `10.pt` is epoch 45. Both
  scored, and they tie (0.720 against 0.722).

  Why: Top10NL tells the two apart by undergrowth at eye level, which a photo
  from above barely shows. Exp 5 taught them as two classes and the hedges got
  a little worse. One class drops the distinction instead of learning it.

  How it was to be read, written before the run: woody line F1 as the
  headline, with exp 5 as a reference only (frozen backbone); hedge recall as
  skill, real minus null, because the merged labels hold 1.4 times as many
  lines and the model would draw more; hedge precision not comparable, since
  a drawn tree row counts as wrong.

  Woody line, every line against both label layers, 10 m, each run at its
  best threshold (`exps/probe_polyline_pr.py`):

  | run                               | best t | P    | R    | F1       |
  | --------------------------------- | ------ | ---- | ---- | -------- |
  | exp 10 `10.pt`, ep 45             | 0.90   | .683 | .765 | **.722** |
  | exp 10 `best_10.pt`, ep 35        | 0.90   | .698 | .743 | .720     |
  | exp 9, hedges only                | 0.70   | .690 | .663 | .676     |
  | exp 5, two classes pooled, frozen | 0.90   | .678 | .632 | .654     |

  At t=0.90, F1 at 5 / 10 / 15 m: exp 10 .551 / .722 / .786, exp 9 .521 /
  .661 / .724, exp 5 .489 / .654 / .736.

  Hedges, hedge labels only, 10 m, t=0.90
  (`exps/probe_recall_null_model.py`, now with a class option):

  | run    | lines per crop | real R | null R | skill |
  | ------ | -------------- | ------ | ------ | ----- |
  | exp 9  | 3.33           | .733   | .260   | .473  |
  | exp 10 | 5.76           | .795   | .311   | .483  |

  Best skill over all thresholds: exp 9 .507, exp 10 .499. So the extra 0.06
  of raw hedge recall is luck from drawing more lines, as predicted.

  - Exp 10 against exp 9 on woody lines, +0.046, is expected: exp 9 never
    learned tree rows. Against exp 5, +0.068, but exp 5's backbone was frozen,
    and training it was worth 0.022 on hedges. At the same recall, 0.76, exp
    10 is 0.13 more precise than exp 5 (exp 5 at t=0.80: P .554).
  - Woody recall barely falls with crowding: .841 / .756 / .753 / .719 on
    crops with 1 / 2-3 / 4-6 / 7+ woody lines, against exp 9's .812 / .609 /
    .487 / .400. No null model per bucket, so a hint, not a finding.
  - Geometry matches the labels: straightness .934 against .936, bent share
    .119 against .155, median length 105 m against 113 m.
  - Campsites still score worst: woody F1 .643 against .731 elsewhere.
  - By epoch, woody F1 at 10 m (`exps/probe_f1_by_epoch.py`, now only in git
    history): .659 at 10,
    .689 at 20, .707 at 30, .720 at 35 and 40, .722 at 45. Flat from epoch
    35, when the learning rate was down to 13% of its start, as in exp 6.

  Checks. Exp 9 inferred again on the tree row folder gives exactly its
  recorded hedge numbers (.710 / .733 / .721), and exp 5 gives its own, so
  the folders compare. The null-model probe with the class option gives
  exactly the recorded exp 2 numbers. Both checkpoints copied back match the
  cluster md5.

  Before the run, `exps/smoke_test_train_detr_unet_polyline.py` passed on the
  merged data: every label 0 after the merge on `pos_005001`, polylines
  unchanged, and an unmerged one-class read raises.

  Inference runs kept at
  `/home/fatemeh/Downloads/hedge/results/pdok_dataset3_tree_polylines/inference/{best_10,10,9}_val_t0.05`.
  The snapshots were inferred as `10_{10,20,30,40}_val_t0.05`, scored, and
  deleted with their checkpoints on 2026-11-09.

- 9 scored, 2026-09-30. **Training the backbone helps. The first clear gain
  since exp 2.** Hedge F1 0.721 at 10 m against 0.699, and 0.581 at 5 m
  against 0.553. The gain is more than twice what a new random start gives
  (exp 7).

  Setup: exp 2, but the backbone learns too, 10 times more slowly than the
  rest (freeze_backbone=False, backbone_lr=1e-5). Job 27354321, A100, git
  a383742, 45 epochs in 13 h. `best_9.pt` is epoch 30, the lowest eval loss;
  `9.pt` is epoch 45. Both scored.

  Hedge F1, each run at its best threshold, t=0.90 (`exps/probe_polyline_pr.py`):

  | run              | 5 m  | 10 m | 15 m |
  | ---------------- | ---- | ---- | ---- |
  | exp 2            | .553 | .699 | .767 |
  | exp 7, new seed  | .540 | .691 | .761 |
  | exp 8, 90 epochs | .569 | .712 | .775 |
  | exp 9, epoch 30  | .570 | .719 | .781 |
  | exp 9, epoch 45  | .581 | .721 | .779 |

  - Lines lie closer to the hedges: the biggest gain is at 5 m.
  - Far fewer wrong lines: at t=0.05, 9.0 lines per crop against 12.6.
  - It does not find more hedges: at t=0.05 it covers 0.838 of the hedge
    length, exp 2 0.840.
  - It is better on crowded crops too: F1 at 10 m on crops with 4 to 6 hedges
    0.657 against 0.617.
  - The backbone really changed: 66 of its 86 weight tensors moved, and none
    in exp 2 (`exps/probe_backbone_trained.py`).
  - Epoch 45 scores as well as epoch 30, although its eval loss is higher.
    Eval loss does not tell which checkpoint is better.

  Inference runs kept at
  `/home/fatemeh/Downloads/hedge/results/pdok_dataset3_polylines/inference/{best_9,9}_val_cluster_t0.05`.

- 7 scored, 2026-09-30. **Running the same model again changes the score by
  about 0.01.** Exp 7 is exp 2 with only the random start changed (seed 43
  instead of 42). Hedge F1 0.540 / 0.691 / 0.761 at 5 / 10 / 15 m, against
  0.553 / 0.699 / 0.767. Job 27354007, A100, git 9c149f7, 45 epochs in 11 h.
  Best and last checkpoint are the same.

  - So a gap of about 0.01 can appear with no real change. Exps 4 to 6 moved
    hedge F1 by about that much, so they may be luck.
  - This luck is bigger than the luck of which crops are in the val set,
    about 0.005 (`exps/probe_f1_gap_bootstrap.py`).
  - It is one repeat only, so the number is rough.

  Inference run kept at
  `/home/fatemeh/Downloads/hedge/results/pdok_dataset3_polylines/inference/best_7_val_cluster_t0.05`.

- 8 scored, 2026-09-30. **Training twice as long helps only a little.** Exp 2
  for 90 epochs instead of 45: hedge F1 0.569 / 0.712 / 0.775 at 5 / 10 / 15 m,
  against 0.553 / 0.699 / 0.767. That is +0.013 at 10 m, just above the luck
  of a new random start (0.008) and below the 0.02 we ask for. Exp 9 gains
  about twice as much. Job 27354074, A100, git ad56c71, 90 epochs in 22 h. The
  last epoch scores better than epoch 70, which had the lowest eval loss.

  F1 at 10 m by epoch (`exps/probe_f1_by_epoch.py`, now only in git history):
  0.692 at 40, 0.708 at 60,
  0.705 at 70, 0.712 at 90. Most of the gain comes by epoch 60. It finds no
  more hedges.

  In the figures (the same 16 crops for the labels and exps 2, 8 and 9, at
  t=0.90) four kinds of mistake show up: two lines on one hedge, lines that
  fold back into a loop, the short side of an L-shaped hedge left out, and
  lines on tree rows that are not in the labels. Exp 9 has fewer double lines
  and loops than exp 8.

  Inference runs kept at
  `/home/fatemeh/Downloads/hedge/results/pdok_dataset3_polylines/inference/{best_8,8}_val_cluster_t0.05`.
  The `8_40` and `8_60` runs were deleted on 2026-11-09, after scoring.

- 7, 8, 9 setup (all submitted 2026-09-29): back to the
  exp 2 recipe, hedges only, no lidar, 26,902 train crops, and one change each.
  All three ran at the same time.

  | exp | change from exp 2                       | question                         |
  | --- | --------------------------------------- | -------------------------------- |
  | 7   | seed=43                                 | how much does luck move F1?      |
  | 8   | n_epochs=90                             | does training longer help?       |
  | 9   | freeze_backbone=False, backbone_lr=1e-5 | does training the backbone help? |

  Why each one:

  - Exp 7. Without it no gap under about 0.02 can be read.
    `exps/probe_f1_gap_bootstrap.py` measures only the val crop part of the
    luck; this measures the training part.
  - Exp 8. Exp 6 F1 at 10 m by epoch: 0.667 at 20, 0.687 at 30, 0.703 at 40,
    0.703 at 45. It rose about 0.02 per 10 epochs and stopped when the
    learning rate was down to 4% of its start. So the stop may be the
    schedule, not the model (`exps/probe_f1_by_epoch.py`, now only in git
    history).
  - Exp 9. Exps 3 to 6 changed only what comes after the backbone, and none
    moved hedge F1 by more than 0.01. The backbone learned from 4,000 crops,
    for masks, and has never trained on this task. Missing hedges are a
    seeing problem, which is the backbone's job.

  Exp 9 checks, on the laptop. `build_optimizer` gives the backbone its own
  group: 14.4 M weights at 1e-5, next to 5.8 M at 1e-4. The smoke test ran
  with the backbone training, and 110 of its 142 tensors moved; the 32 that
  did not are the UNet layers after up3 (up2, up1, up0, head), which the model
  does not use. `exps/probe_batch_size.py` with `FROZEN=False`: 0.83 GB per
  image against 0.35, so batch 16 needs about 14 GB and fits on an A100. About
  1.3 times the time per image, so about 14 h for 45 epochs.

  Exp 7: job 27354007, gpu_a100, git 9c149f7, started 2026-09-29 14:44, about
  11 h. The log shows train=26902, val=3098, one optimizer group at lr 1e-4,
  and no lidar line.

  Exp 8: job 27354074, gpu_a100, git ad56c71, --time=30:00:00, started
  2026-09-29 14:47, about 22 h. Same log lines as exp 7, for 90 epochs.

  Exp 9: job 27354321, gpu_a100, git a383742, --time=24:00:00, started
  2026-09-29 14:58. The log shows 20.2M trainable weights: the head, 5.8M at
  lr 1e-4, and the backbone, 14.4M at lr 1e-5. Epoch 1 took 17:07, so about 13 h
  in all. Epoch 1 train_total 1.7805 against exp 2's 1.8175.

  Exp 7 matches exp 2 in every cfg value but the seed: the only other
  differences are keys added later, whose values give exp 2's behaviour
  (`cls_loss="ce"`, `loss_ce=1.0`, lidar off).

- 6 scored, 2026-09-29. **Lidar alone did not make hedges better.** Hedge F1
  at 10 m is 0.703, against 0.699 for exp 2. The gap, 0.004, is too small to
  count. The bar chosen before exp 4 is 0.02. Drawing the val crops again at
  random moves this gap by about 0.005 either way, so it could be zero
  (`exps/probe_f1_gap_bootstrap.py`).

  Setup: hedges only (`pdok_dataset3_polylines`), one class, lidar on. The rest
  is the exp 4 recipe. The same 26,900 train crops as exps 4 and 5, and the
  same 3,098 val crops. Config: the two polyline folders, num_classes=1,
  `lidar_path`, and `exp="6"`. The rule written before the run: 0.72 or more
  would mean the lidar helps, under 0.68 that it hurts.

  Hedge against hedge, each run at its best threshold, t=0.90
  (`exps/probe_polyline_pr.py`):

  | run                           | 5 m  | 10 m | 15 m |
  | ----------------------------- | ---- | ---- | ---- |
  | exp 2, hedges                 | .553 | .699 | .767 |
  | exp 6, hedges + lidar         | .545 | .703 | .774 |
  | exp 4, hedges + trees + lidar | .533 | .698 | .773 |
  | exp 5, hedges + trees         | .536 | .689 | .761 |

  - Every gap to exp 2 is under 0.01: +0.004 at 10 m, +0.007 at 15 m, -0.008
    at 5 m.
  - The lidar removes some wrong lines. At the lowest threshold, t=0.05, it
    draws 11.83 lines per crop against 12.63.
  - It may help most on crops with many hedges: F1 0.644 against 0.617 on
    crops with 4 to 6 hedges. That is only 363 crops, so it is a hint.
  - Tree rows lower the 5 m score with the lidar on too: 0.533 in exp 4
    against 0.545 here, on the same crops.

  Checks. Job 27303687 on an A100, git 1b66da6, 45 epochs in 11:06:48. The
  best and the last checkpoint are the same weights, so only `best_6.pt` was
  inferred. The laptop and cluster lidar files are identical (same md5).
  Before the run the smoke test passed, and the log shows the lidar on and no
  crop missing a patch.

  Inference run kept at
  `/home/fatemeh/Downloads/hedge/results/pdok_dataset3_polylines/inference/best_6_val_cluster_t0.05`,
  at `infer_score_thresh=0.05`.

- 5 scored, 2026-09-28. **Did not win, and it names the culprit: the tree
  rows.** Hedge F1 at 5 m 0.536 against exp 2's 0.553, at 10 m 0.689 against
  0.699. Job 27058081, gpu_a100, git 8dab16d, all 45 epochs in 11:00:06
  (14:30/epoch). Train 1.4607 / eval 1.5864 at epoch 45, which was also the
  best eval, so `best_5.pt` and `5.pt` hold identical weights (all 292 tensors
  equal) and only `best_5.pt` was inferred.

  The exp 4 ablation. Tree rows kept, lidar off, so it differs from exp 4 by
  `lidar_path` alone and from exp 2 by the second class plus the same four
  train crops. Everything else is the exp 4 recipe: frozen up3, cls_loss=ce, 45
  epochs, batch 16, 26,900 train / 3,098 val on the cluster. Config is one line,
  `lidar_path=None`, plus `exp="5"`.

  `exps/probe_lidar_branch_absent.py`, before and after: the finished
  `best_5.pt` has 0 lidar keys where exp 4 has 9, class head (3, 256), and a
  head exactly 257 parameters larger than exp 2's, which is the one extra class
  row. The log has no `Lidar: 7 channels` line. So it is a clean one-variable
  ablation.

  Hedge against hedge, all 3,098 val crops, `exps/probe_polyline_pr.py` (its
  committed cfg lists exps 2 to 5). All three runs peak at t=0.90:

  | run at t=0.90     | 5 m      | 10 m     | 15 m     | pred/img |
  | ----------------- | -------- | -------- | -------- | -------- |
  | exp 2 `best_2.pt` | **.553** | **.699** | .767     | 3.23     |
  | exp 5 `best_5.pt` | .536     | .689     | .761     | 3.13     |
  | exp 4 `best_4.pt` | .533     | .698     | **.773** | 3.26     |

  The rule written before the run: 5 m back to about .553 means the lidar cost
  it, staying at about .533 means the second class did. It stayed, at .536. So
  the tree rows cost the fine detail, not the lidar. That reverses the reading
  of exp 4.

  - Tree rows alone lower hedge precision and recall together, 0.692 / 0.686
    at 10 m against exp 2's 0.701 / 0.696. The 0.053 precision prize from
    `exps/probe_treeline_overlap.py` did not appear.
  - The lidar helps on top of tree rows. Hedges: +0.009 at 10 m, +0.012 at
    15 m, 5 m flat. The tree row class gains more, .561 / .624 / .659 at 5 /
    10 / 15 m against exp 4's .601 / .688 / .726.
  - The clutter drop of exp 4 was the lidar: 12.00 hedge pred/img at t=0.05,
    against exp 4's 10.70 and exp 2's 12.63.
  - Perception unchanged: hedge recall at t=0.05 is 0.844, exp 2 0.840.
  - The geometry shift of exp 4 was the tree rows: straightness 0.915 with
    `bent<0.85` at 0.167, against exp 4's 0.913 / 0.169 and exp 2's 0.927 /
    0.136.
  - Tree rows are drawn too rarely: 1.18 per crop at t=0.90 against 1.49 in the
    labels, recall 0.564 at 10 m. At t=0.95 only 0.21 per crop are left
    (recall 0.447), so a figure at 0.95 shows almost none.

  No run has been repeated with another seed, so the run-to-run noise is
  unknown and gaps under about 0.01 could be chance. The 5 m drop appears in
  both tree runs, -0.017 and -0.020, which is more convincing than either alone.

  Inference run kept at
  `/home/fatemeh/Downloads/hedge/results/pdok_dataset3_tree_polylines/inference/best_5_val_t0.05`,
  at `infer_score_thresh=0.05`.

- 4 scored, 2026-09-23. **Did not win.** Hedge F1 at 10 m 0.698 against exp 2's
  0.699, at 5 m 0.533 against 0.553. Job 26834940, gpu_a100, git 9db4a10, all 45
  epochs in 11:12:54 (14:56/epoch). Train 1.3592 / eval 1.4714 at epoch 45, best
  eval 1.4678 at epoch 40.

  Tree rows and lidar together, everything else the exp 2 recipe (frozen up3,
  cls_loss=ce, 45 epochs, batch 16, same 3,098 val stems). Config changes are
  four lines: the tree polyline directory, num_classes=2, lidar_path set, and
  exp=4.

  Hedge against hedge (class 0 both sides), all 3,098 val crops,
  `exps/probe_polyline_pr.py` with `classes={0: "hedge", 1: "tree row"}`. Both
  runs peak at t=0.90, so that row is the comparison:

  | run at t=0.90        | 5 m      | 10 m     | 15 m     | pred/img |
  | -------------------- | -------- | -------- | -------- | -------- |
  | exp 2 `best_2.pt`    | **.553** | **.699** | .767     | 3.23     |
  | exp 4 `best_4.pt`    | .533     | .698     | **.773** | 3.26     |
  | exp 4 `4.pt` (ep 45) | .533     | .697     | .772     | 3.26     |

  At t=0.95 the same shape: exp 4 0.531 / 0.682 / 0.754 against exp 2's 0.547 /
  0.685 / 0.750.

  **This is the blur signature the lidar section of docs/lesson_learned.md said
  to watch for**: 5 m down 0.020, 10 m flat, 15 m up 0.006. Written down before
  the run, so it is a prediction, not a story told afterwards. Exp 4 moved two
  things at once, so it does not say which one did it. Exp 5 did: the tree
  rows, not the lidar.

  Not all bad. Recall rose at every threshold (0.703 against 0.696 at t=0.90,
  0.845 against 0.840 at t=0.05) and precision fell (0.693 against 0.701). The
  clutter dropped hard: 10.70 pred/img at t=0.05 against exp 2's 12.63, so F1
  there is 0.545 against 0.506. Geometry moved towards the labels, not away:
  straightness 0.913 with `bent<0.85` at 0.169, against exp 2's 0.927 / 0.136 and
  GT 0.909 / 0.220.

  The tree row class works on its own terms, at t=0.90: 0.601 at 5 m,
  **0.688** at 10 m, 0.726 at 15 m, 1.55 pred/img against 1.49 GT. It is
  localised more tightly than the hedge class is (5 m 0.601 against 0.533).
  That was read as the second class not costing the 5 m number; exp 5 showed it
  does.

  **The last epoch did not win this time.** `best_4.pt` (ep 40) beats `4.pt`
  (ep 45) by 0.001 at 10 m, which is a tie. The last epoch had won the only two
  runs where the two checkpoints differ, exp 1 by 0.026 and exp 3 by 0.004; in
  exp 2 the best eval loss was the last epoch, so there was nothing to compare.
  Still no reason to early-stop on eval loss, only no longer a reason to prefer
  the last checkpoint over the best one.

  loss_ce is on a new scale with two classes, so the loss curve is comparable
  only with itself.

  The first submission (job 26798493, 2026-09-16) died three minutes into
  epoch 1 with "No image for pos_029989". The tree dataset was built on the
  laptop, and two of its train crops are not in the cluster copy of
  pdok_dataset3. Fixed by deleting pos_029989 and pos_029998 NPZs, on the cluster,
  so train is 26,900 there against 26,902 on the laptop. Val is untouched at 3,098
  and identical to exp 2's. Exp 4 and exp 2 therefore differ by four train crops,
  0.015%, against a decision bar of 0.02 F1. Reason in docs/lesson_learned.md.

  Data built and checked before submitting, all local:

  - `pdok_dataset3_tree_polylines`: 30,000 crops, 103,432 hedge lines and
    44,435 tree lines, 5,331 dropped under 40 px, 339 rings opened, 1 crop left
    with nothing. 60.2% of crops have a tree row. Max lines per crop 49, the
    same as the hedges-only dataset, so num_polylines stays 60. Split pinned to
    the cluster run 2 val stems: train 26,902 / val 3,098 locally, 26,900 /
    3,098 on the cluster after the two orphan crops were dropped.
  - Class 0 arrays bit-identical to `pdok_dataset3_polylines` on 1,000 random
    crops, so only the added class differs.
  - `exps/probe_tree_class_labels.py`: 100% of class 0 on the heg layer and
    100% of class 1 on bomenrij; cross 11.0% and 12.2% at 10 m, 1.7% and 2.4%
    at 5 m.
  - `lidar_patches.npy` rebuilt for all 30,000 crops (was 300).

  Inference runs kept at
  `/home/fatemeh/Downloads/hedge/results/pdok_dataset3_tree_polylines/inference/{best_4,4}_val_t0.05`,
  both at `infer_score_thresh=0.05` so the threshold sweeps both ways.

  The two ablations, one config line each in
  `scripts/train_detr_unet_polyline.py`, no code edit:

  | run                | polyline dir                 | num_classes | lidar_path |
  | ------------------ | ---------------------------- | ----------- | ---------- |
  | trees only (exp 5) | pdok_dataset3_tree_polylines | 2           | None       |
  | lidar only, to do  | pdok_dataset3_polylines      | 1           | set        |

- 3 scored, 2026-08-11. **Lost.** Best F1 at 10 m 0.664 against exp 2's 0.699.
  Both checkpoints, all 3,098 val crops, `exps/probe_polyline_pr.py`:

  | run                  | best t | P    | R    | F1 @10m  |
  | -------------------- | ------ | ---- | ---- | -------- |
  | exp 2 `best_2.pt`    | 0.90   | .701 | .696 | **.699** |
  | exp 3 `best_3.pt`    | 0.40   | .781 | .572 | .660     |
  | exp 3 `3.pt` (ep 45) | 0.40   | .779 | .578 | .664     |

  The last epoch beats the best-eval-loss checkpoint again, by 0.004. Small,
  but the third time the eval loss has ranked wrong.

  Perception unchanged: recall at t=0.05 is 0.842 against exp 2's 0.840. The
  head just got more reluctant. At its own optimum exp 3 draws 1.6 lines per
  image against exp 2's 3.2, with GT at 2.14. Precision rose to 0.78 and recall
  fell to 0.57.

  `exps/probe_score_quality.py`: AUC for correct against wrong 0.742 (exp 2
  0.767), inside the bent group 0.648 (exp 2 0.618). So the intended effect
  appeared at a third of the size and cost more elsewhere. Scores clumped near
  0.2 and above 0.98 rather than spreading; at >0.99 straightness, correct and
  wrong sit at 0.983 and 0.979.

  Geometry unchanged: predicted straightness 0.946 with `bent<0.85` at 0.110,
  against exp 2's 0.942 / 0.101 and GT 0.909 / 0.220.

  Job 25396297, gpu_a100, git 34ea159, 11:28:40 for 45 epochs (15:05/epoch).
  Train 1.4102 / eval 1.5658 at epoch 45, best eval 1.5624 at epoch 40. These
  losses are not comparable to exp 2's, different normalisation.

- recall null model, 2026-08-11, `exps/probe_recall_null_model.py`. The reason
  exp 3 was worth running and the reason not to run a fourth score-head variant.
  Scoring each crop's predictions against a different crop's labels:

  | t    | pred/img | real R | null R | skill |
  | ---- | -------- | ------ | ------ | ----- |
  | 0.05 | 12.6     | .840   | .379   | .461  |
  | 0.90 | 3.2      | .696   | .266   | .431  |

  Half of "recall 0.84 at t=0.05" is luck from drawing 13 lines per image.
  Skill peaks at 0.471 (t=0.40) and is 0.431 at the operating point, so a
  perfect score head is worth about 0.04 of recall. The score head is closed.

- 3 (cluster, run 2026-08-10, score-head A/B against exp 2): `cls_loss="focal"`, one
  sigmoid per class with focal loss instead of softmax over {hedge, no-object},
  focal_alpha=0.25, focal_gamma=2.0, class_cost and loss_ce raised 1.0 -> 2.0 to
  match MapTR's recipe (focal is normalized by matched targets, not by query
  count, so the weights are not on the old scale). Everything else identical to
  exp 2: full 26,902 train crops, 45 epochs, same val stems. Not warm started,
  the class head changed shape.

  Why focal and not eos_coef: `exps/probe_score_quality.py` on exp 2 shows the
  score ranks by straightness, not correctness. Correct bent lines have median
  score 0.453, wrong straight ones 0.957, and t=0.95 keeps 9% of the former
  against 74% of the latter. AUC for correct against wrong is 0.767 overall but
  0.618 inside the bent group. eos_coef scales the no-object column uniformly,
  so it moves all scores together and cannot fix a ranking problem.

  Score at t=0.05 and re-sweep the threshold. A focal score is not on the same
  scale as the softmax one, so exp 2's optimum of 0.90 carries no information.
  Read it with `exps/probe_polyline_pr.py` and `exps/probe_score_quality.py`;
  the second is the one that says whether the head did its job.

  `loss_ce` and therefore `loss_total` are also on a new scale: focal is summed
  and divided by the matched-target count, cross-entropy was a mean over all
  queries. Do not compare exp 3's loss curve to exp 2's, only to itself.

- probes, 2026-08-10, no training:

  - `exps/probe_score_quality.py`: the score/straightness result above.
  - `exps/probe_lidar_hedge_vs_tree.py`: AHN4 p95 height along 2,000 features
    per layer. heg median 8.0 m, bomenrij 12.2 m, best single cut 9.0 m at
    balanced accuracy 0.638. Height alone does not separate the two classes.
  - Label dates, corrected 2026-08-11: the gap is three years, not ten.
    `Actueel_ortho25` is bit-identical to `2025_ortho25` (0.00 mean pixel
    difference, against 29.51 for `2022_ortho25`), and Top10NL2023 was revised
    on 2022 photos. `bronactual` sitting in 2014-2015 for 75.3% of features
    records the source of each feature's last edit, not the last check. Fix by
    using Top10NL2025 labels on the existing crops.

- unet1 / detr_unet_polyline_1: overfit one image (val = same image), 2000 ep,
  4 enc / 4 dec (00:18:00). Validated frozen semseg features support polyline
  regression, sub-meter memorization. `best_*.pt` at epoch 1722.

- unet2 / detr_unet_polyline_2: 10 img, 2000 ep, 1 enc / 4 dec, augmentation
  (00:42:00). Better than unet3 on val (one almost good).

- unet3 / detr_unet_polyline_3: 10 img, 2000 ep, 1 enc / 4 dec, no aug (00:42:00).
  unet2/3: train poly ~0.007 (~1.8 m), eval poly ~0.17 (~43 m); eval rises after
  ~100 ep (n=8 cannot generalize). Inspect small-data runs with the final
  checkpoint (`{exp}.pt`), not `best_*.pt` (best froze at epoch 101 / 27). With
  final ckpt, train images match GT to 0.6-6.3 px.

- 1 (cluster, Phase B baseline, 2026-07-21): job 24799874 on gpu_a100.
  5000-image train subset, full val 3098, frozen backbone up3, num_polylines=60,
  augment on, eval_every=5, cosine schedule, 1 enc / 4 dec, batch=16, workers=8,
  150 ep. 2:40/ep, 7 h total.

  Losses: train 1.12 at the end, eval down to ~1.31 near epoch 65 then up to
  1.41 by 150. Overfits after ~65 by the loss.

  First run whose predictions sit on real hedgerows in images the model never
  saw. Lines follow tree rows and field boundaries. DINOv3 runs never did this.

  Scores are squashed high, deciles on 400 crops 0.775 / 0.909 / 0.961 / 0.983 /
  0.990 / 0.997, so infer_score_thresh went 0.5 -> 0.95.

  Checkpoints on the cluster val split (32 crops, t=0.95, GT 2.44 lines/img):

  | checkpoint        | pred/img | abs err/img | 0 pred | over by 3+ | worst |
  | ----------------- | -------- | ----------- | ------ | ---------- | ----- |
  | best_1.pt (ep 65) | 1.75     | 1.06        | 0      | 0          | -5    |
  | 1_150.pt (ep 150) | 2.41     | 1.59        | 2      | 2          | +13   |

  The mean flatters 1_150. Per image it predicts nothing on pos_026918 and
  pos_028651 and 16 lines on pos_024293, which has 3, and those cancel. Counts
  cannot rank the two; the buffered metric below can.

- exp 1 scored, 2026-07-28. `exps/probe_polyline_pr.py`, buffered length,
  all 3,098 cluster val crops, per image then averaged, t=0.95.

  | checkpoint | 5 m             | 10 m            | 15 m            |
  | ---------- | --------------- | --------------- | --------------- |
  | best_1.pt  | .57/.39 F1 .466 | .75/.52 F1 .614 | .83/.59 F1 .688 |
  | 1_150.pt   | .54/.45 F1 .489 | .70/.59 F1 .640 | .78/.67 F1 .717 |

  **1_150.pt wins at every buffer.** The eval loss turns at epoch 65 and the
  detector keeps improving to 150, so do not early-stop on it.

  1_150.pt at 10 m by GT line count. Precision flat, recall falls with density:

  | GT lines | crops | share of GT lines | P   | R   | F1   |
  | -------- | ----- | ----------------- | --- | --- | ---- |
  | 1        | 1438  | 22%               | .70 | .71 | .704 |
  | 2-3      | 1220  | 43%               | .71 | .51 | .596 |
  | 4-6      | 363   | 25%               | .68 | .42 | .520 |
  | 7+       | 76    | 11%               | .62 | .38 | .473 |

  Threshold sweep, 1_150.pt at 10 m, from the t0.05 inference run:

  | t    | pred/img | P   | R   | F1       |
  | ---- | -------- | --- | --- | -------- |
  | 0.05 | 8.42     | .41 | .75 | .530     |
  | 0.80 | 4.70     | .54 | .70 | .612     |
  | 0.90 | 3.69     | .60 | .66 | .632     |
  | 0.95 | 2.26     | .70 | .59 | **.640** |
  | 0.98 | 0.83     | .86 | .35 | .494     |

  0.95 is already the optimum, so no change. But recall is 0.75 at t=0.05:
  the lines exist and the score cannot rank them. best_1.pt peaks at 0.90
  (F1 .634), still under 1_150.pt.

  Dead ends, all measured on the same predictions:

  - Chamfer + Hungarian instead of buffered length: F1 .411 for 1_150.pt at
    10 m against .640. Rejected, reason in docs/lesson_learned.md.
  - Merging GT lines within 10 m: removes 0.8% of GT lines, F1 .640 -> .640.
  - Excluding the 315 campsite crops (`exps/probe_recreation_crops.py`,
    10.2% of val): F1 .640 -> .652. Campsite crops alone score .542. Real but
    too small a share to be worth a dataset change.
  - Straightness pred .893 against GT .909, median length 116 m against 120 m.
    Predictions bend and stretch like the labels, so the "only straight lines"
    impression from a 16-crop figure was a sampling artifact.

  By eye (screenshots `detr_unet_polyline_{1_gt,best_1,1_150}_*cluster_t.95.png`):
  both accurate on simple single-hedge crops; both predict one line where
  several labelled lines meet at a junction (pos_009106, pos_013789,
  pos_027437); 1_150 falls apart on crowded crops. Label problems seen: hedges
  missing from GT, and one hedge split into several overlapping GT lines.

  polylines/val_cluster held the 3,098 crops the cluster used for val, all
  found locally. Retired 2026-11-10: the laptop polylines/val is now the
  cluster val.

- inference at t=0.05 (2026-07-28, laptop): both exp 1 checkpoints re-inferred
  over the 3,098 val_cluster crops so the threshold could be swept downward.
  100 s per checkpoint, not the 30 min guessed from the training throughput:
  inference has no backward pass. Sweeping needs a low-threshold run, since a
  run saved at 0.95 can only be swept upward.

- 2 (cluster, Phase C data A/B, 2026-07-28): job 25000671 on gpu_a100, git
  601f93b. Full train split 26,902 instead of the 5,000 subset, 45 epochs,
  save_every=10, everything else identical to exp 1. Not warm started from
  exp 1. 14:26/epoch, 10:54:49 total. Same val stems as exp 1.

  Losses: train 1.1756, eval 1.2076 at epoch 45. **Eval loss fell at every
  single eval and best is the last epoch**. Exp 1 ended train 1.12 / eval 1.41,
  so the train-eval gap went from 0.29 to 0.03. 5.4x the data removed the
  overfitting completely, and the run was still improving when it stopped.

  | epoch | 5      | 15     | 25     | 35     | 45     |
  | ----- | ------ | ------ | ------ | ------ | ------ |
  | train | 1.4495 | 1.3076 | 1.2407 | 1.1949 | 1.1756 |
  | eval  | 1.3990 | 1.2879 | 1.2455 | 1.2195 | 1.2076 |

  Buffered length against exp 1, both at t=0.95 on the same 3,098 crops:

  | buffer | exp 1 `1_150.pt`  | exp 2 `best_2.pt`     |
  | ------ | ----------------- | --------------------- |
  | 5 m    | .535/.450 F1 .489 | .629/.484 F1 **.547** |
  | 10 m   | .702/.589 F1 .640 | .783/.608 F1 **.685** |
  | 15 m   | .778/.665 F1 .717 | .845/.674 F1 **.750** |

  More data bought mostly precision, +0.08 at 10 m against +0.02 recall, and
  the largest relative gain is at the tightest buffer (5 m F1 +0.058), so the
  lines also sit more accurately.

  **The optimal threshold moved from 0.95 to 0.90.** At 0.90 exp 2 gives
  P 0.701 / R 0.696, F1 **0.699** at 10 m, against 0.685 at 0.95. Re-sweep the
  threshold after any change to the model or the data; it is not a constant.
  At t=0.05 recall is 0.840, up from 0.752, so the model now puts a line within
  10 m of 84% of all GT hedge length.

  By GT line count at 10 m, t=0.95 (exp 1 -> exp 2). Precision rose everywhere,
  recall barely moved, so the dense-crop problem is not a data-volume problem:

  | GT lines | P            | R            |
  | -------- | ------------ | ------------ |
  | 1        | .701 -> .788 | .707 -> .731 |
  | 2-3      | .714 -> .786 | .512 -> .530 |
  | 4-6      | .682 -> .774 | .420 -> .435 |
  | 7+       | .619 -> .688 | .383 -> .372 |

  Campsite crops excluded: F1 .685 -> .696, same small effect as exp 1.

  Regression worth watching: predicted straightness rose to 0.942 against GT
  0.909, and the strongly bent share fell to 0.101 against GT 0.220. Exp 1
  matched the labels (0.893, 0.221). More data made the model draw straighter
  lines than the labels have, which is what L1 does under uncertainty about
  where a corner sits. Median length still matches, 120 m against 120 m.

- exp 2 error analysis, 2026-07-29. `exps/probe_worst_crops.py` writes id lists
  to `pdok_dataset3_polylines/`: `worst_fp_*.txt`, `worst_fn_*.txt`,
  `missing_labels_*.txt`, ranked by unmatched length at 10 m, t=0.95.

  Worst false positives are dominated by built-up and campsite crops:
  pos_007788 (1412 m unmatched), 016359, 014293, 025317, 019018, 029463.
  Worst false negatives are crops with ~1000 m of GT and almost nothing found:
  pos_016471 (recall .14), 010771 (.09), 029904 (.17), 028417 (.10).

  The missing-label rule (`recall >= .8, precision <= .5, unmatched >= 100 m`)
  flags 40 crops. By eye on 16 of them, most are correct: pos_025224, 008752,
  023818, 007358 and 025758 all show two or three clearly visible woody lines
  where the labels have one. pos_019018 is the exception, a built-up crop the
  model floods.

  `exps/probe_treeline_overlap.py` then explains a quarter of it. On 300 random
  val crops, 24.3% of unmatched predicted length is within 10 m of a Top10NL
  tree row (`bomenrij`), against 1.2% near another hedge. Sanity check: 100% of
  the training GT sits on the `heg` layer. On the 40 missing-label crops the
  figure is 21.3%, so this is a general effect, not a property of the worst
  crops.

## Phase A data conversion

- local (2026-07-20): pdok_dataset3 (30k) -> pdok_dataset3_polylines.
  min_length_px=40 (10 m), closed_eps_px=2, block_m=5000, val_fraction=0.2,
  seed=42. train=24,257 val=5,743 (19.1%), 103,432 polylines, 302 rings opened,
  0 val-train overlap. avoid_label_dirs excluded just 36 crops, because the
  laptop then had only 10 pdok_dataset2 labels. Replaced on 2026-11-09 by the
  cluster conversion below.

- cluster (2026-07-21): the same conversion, but `avoid_label_dirs` now sees
  all 5,000 pdok_dataset2 labels. Those are the crops the backbone learned
  from, and no crop near them may go to val. This is the split of every run:
  train 26,902, val 3,098 (10.3%), and no val crop overlaps a train crop. The
  number of polylines left after cleaning is in docs/descriptions.md.

  Val is about half the 5,743 of the laptop conversion, because 12,155 crops
  (40%) lie near a backbone crop. We kept it that way, so the backbone has
  never seen a val crop.

## Batch size probe (2026-07-21)

exps/probe_batch_size.py, real train step per batch size.

- A100 40GB (job 24798721): 16 = 5.76 GB, 32 = 11.41 GB, 64 = 22.67 GB;
  0.354 GB/image; s/image flat past 16 (0.0278 -> 0.0262). Chose batch 16.
- RTX PRO 3000 12.3 GB: 4 = 1.55, 16 = 5.76, 32 = 11.41, 48 = OOM.
  GPU-only 0.0532 s/image (A100 0.0278, ~1.9x). Real epoch ~2.8x slower than
  A100 because the laptop is CPU-bound on data loading and matching.

## Laptop copy of the cluster data (2026-11-09 to 11)

- The laptop holds the cluster data and runs, in the places the code reads.
  Rechecked against the live cluster on 2026-11-11: 129,997 of the 130,000
  dataset files are identical, and the runs differ only by the epoch
  snapshots, which stay on the cluster (`exps/probe_laptop_matches_cluster.py`).
- The 3 dataset files that differ do so on purpose. The laptop keeps its real
  photo of `pos_001893`, where the cluster copy is a solid blue failed download
  (`exps/probe_failed_downloads.py`), and its lidar file and stem list were
  rebuilt with the two crops the cluster file lacks.
- The laptop now computes the split of every run, train 26,902 / val 3,098
  (`exps/probe_split_reproduces.py`), so `polylines/val_cluster` is retired.
- Three run files had the same name on both machines but other content. Both
  versions are kept: the laptop one under the old name, the cluster one with
  `_cluster` added (`results_cluster.csv` in `detect_ultralytics/3` and
  `seg_ultralytics/1`, and `semseg_unet/5/5_23187937_cluster.out`). The laptop
  also keeps six older run files the cluster no longer has.
- TOF results copied on 2026-12-07 into `DATA_ROOT/tof_germany`: the folders
  `inference`, `polylines`, `overlays`, `figures` and `claude`, each identical
  to the cluster copy by checksum, and the four `infer_tof_*` slurm files into
  `snellius/detr_unet_polyline/`. The `gt/` links of the two inference runs
  pointed at the cluster and now point at the laptop `polylines/all`. The
  images, `raw` and `zips` (81 GB in all) stay on the cluster; they are public
  data that the tof_germany entry above says how to rebuild.
- Nothing on the cluster was deleted. The account ends on 2027-01-08. On the
  laptop, the backup folder and the replaced files were deleted, including the
  laptop-only crops `pos_029989` and `pos_029998`.
