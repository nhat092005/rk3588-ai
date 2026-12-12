# ppe_6class_4x3 data card

The `ppe_6class` dataset cropped to the 4:3 frame of the RK3588 camera (NPU input 768x576), YOLO format, 6 classes, 3,457 images. Built on 2026-12-06 for the phase-2 fine-tuning of `anc1_slim` and its INT8 calibration. Images and labels are not tracked in git.

Class order and label format: the same as `ppe_6class` (see its `DATA_CARD.md`).

## Build

`scripts/data/prepare_ppe6_4x3.py` (seed 0, deterministic) reads `data/ppe_6class/` and writes the dataset into `data/.ppe_6class_4x3_staging/`. The swap into `data/ppe_6class_4x3/` is done by hand between the two checks of `scripts/data/verify_ppe6_4x3.py`.

```bash
../.venv/bin/python -m scripts.data.prepare_ppe6_4x3
../.venv/bin/python -m scripts.data.verify_ppe6_4x3 --root data/.ppe_6class_4x3_staging --mode pre-swap
# move data/.ppe_6class_4x3_staging to data/ppe_6class_4x3, keep this DATA_CARD.md
../.venv/bin/python -m scripts.data.verify_ppe6_4x3 --root data/ppe_6class_4x3 --mode post-swap
```

A rebuild on 2026-12-12 matched the dataset in place byte for byte: every image and label file, `manifest.csv`, `data.yaml`, `summary.md` and the calibration set.

## Crop rule (clean60_10)

| Step | Rule |
|---|---|
| Window size | Largest even (W, H) inside the image with `H*4 <= W*3` and `H/W >= 0.7084` |
| Exact copy | The image already has that size: copied as is |
| Window position | Every 1-px position. A box is kept when at least 60% of its area and 2 px of each side are inside. A position that cuts a box (10% to 60% inside) is rejected |
| Best position | Most kept boxes, then most NoHelmet boxes, then fewest clipped boxes (under 98% inside), then nearest the centre |
| Skipped | No position keeps a box (43 images) |

Crops are written as PNG at their native resolution, not resized. `manifest.csv` records, for every source image, the action, the window and the SHA-256 of the output file.

## Counts

| Split | Source images | Kept | Exact copy | Cropped | Skipped | Boxes kept / source | NoHelmet kept / source |
|---|---|---|---|---|---|---|---|
| train | 2,800 | 2,761 | 345 | 2,416 | 39 | 37,172 / 38,526 (96.5%) | 2,371 / 2,419 (98.0%) |
| valid | 350 | 349 | 51 | 298 | 1 | 4,611 / 4,738 (97.3%) | 292 / 295 (99.0%) |
| test | 350 | 347 | 48 | 299 | 3 | 4,587 / 4,736 (96.9%) | 301 / 305 (98.7%) |

Splits keep the image membership of `ppe_6class`: no image moves between splits. Per-class counts: `summary.md`.

## Calibration set (`calib_576x768/`)

300 train images with a crop of at least 480x360, resized directly to 768x576 (no gray padding), PNG. `calib.txt` lists them with absolute paths for RKNN-Toolkit2; `manifest.csv` holds the luma, bucket, classes and interpolation of each.

| Constraint | Value |
|---|---|
| Brightness (Rec.601 luma tertiles) | 100 dark, 100 mid, 100 bright |
| Source prefixes | `ne` >= 15, `b02` >= 30 (got 15, 30, `hc` 255) |
| Images per class | >= 30 (fewest: NoHelmet 108) |
| Interpolation | INTER_AREA when shrinking (174), INTER_LINEAR otherwise (126) |

## Known limits

- The crop drops 2.7% to 3.5% of the boxes of each split and clips others (1,880 in train): AP on this test set is not comparable with AP on `ppe_6class` test.
- The test set has 347 images, 3 fewer than `ppe_6class` test.
- The limits of `ppe_6class` apply (mixed real and AI-generated images, small boxes).
