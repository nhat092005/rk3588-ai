# ppe_6class data card

PPE detection dataset, YOLO format, 6 classes, 3,500 images. Replaces `css`, `ppe2286` and `ppe5` (deleted on 2026-11-24). Images and labels are not tracked in git.

Class order: `classes.txt`, the same as `data.yaml`. Labels are YOLO text files, one box per line: `class x_center y_center width height`, normalized to the image size.

| Index | Class | Note |
|---|---|---|
| 0 | Helmet | |
| 1 | NoHelmet | |
| 2 | NoVest | |
| 3 | Vest | |
| 4 | RegularHat | Ordinary hat, not a safety helmet (cap, brimmed hat, bucket hat) |
| 5 | Person | Was index 4 in `ppe5` |

## Origin

Compiled by the dataset owner from:

1. `ppe2286`: Huang M-L, Cheng Y., "Dataset of personal protective equipment", *Data in Brief* 2025, DOI 10.1016/j.dib.2025.111988
2. images found on the internet
3. AI-generated (synthetic) images

## Layout

| Path | Content |
|---|---|
| `raw/images`, `raw/labels` | Every file once |
| `raw/manifest.csv` | Frozen split record (`name, split, sha256`, `source` for added images). An image keeps its split when images are added |
| `train/`, `valid/`, `test/` | Relative symlinks into `raw/` |
| `DATASET_EXPORT_REPORT.json` | Report of the original export |

```bash
python -m scripts.data.prepare_ppe6 build                          # rebuild the symlinks
python -m scripts.data.prepare_ppe6 verify                         # check raw/ against the export report
python -m scripts.data.prepare_ppe6 add <dir> <prefix> [--dry-run] # add a batch
```

## Counts

Counted on the label files on 2026-11-27.

| Split | Images | Boxes | Helmet | NoHelmet | NoVest | Vest | RegularHat | Person |
|---|---|---|---|---|---|---|---|---|
| train | 2,800 | 38,526 | 6,613 | 2,419 | 7,672 | 4,612 | 4,179 | 13,031 |
| valid | 350 | 4,738 | 809 | 295 | 966 | 547 | 531 | 1,590 |
| test | 350 | 4,736 | 823 | 305 | 952 | 568 | 517 | 1,571 |
| total | 3,500 | 48,000 | 8,245 | 3,019 | 9,590 | 5,727 | 5,227 | 16,192 |

Export images are JPEG in 848 sizes (most common 1672x941, 640x640, 1448x1086), not resized.

## Batches

| Prefix | Added | Images | Source | Split train/valid/test | Added boxes |
|---|---|---|---|---|---|
| `hc_` | export | 3,050 | `Huang_Cheng_PPE6_Final_3074.zip` (3,074 images, 24 removed) | 2,439 / 306 / 305 | 44,205 |
| `ne_` | 2026-11-27 | 134 | `tmp_01`: one site, 720x480, no Helmet or Vest | 106 / 14 / 14 | NoHelmet 121, NoVest 234, RegularHat 113, Person 234 |
| `b02_` | 2026-11-27 | 316 | `tmp_02`: construction sites, 640x640, only Helmet, Vest, Person | 255 / 30 / 31 | Helmet 1,031, Vest 1,031, Person 1,031 |

- Split: `hc_` by image at random; `ne_` and `b02_` by cluster of nearby file numbers, so a scene stays in one split (seed 42).
- `ne_` and `b02_` were checked against `raw/` for exact and near duplicates (dHash).
- `b02_` comes from 322 images with six file-name prefixes (`hpdr`, `hd`, `sz`, `yf`, `hpdji`, `zl`). The 6 with the smallest Helmet boxes were left out to reach 3,500. Its median Helmet box is 0.06% of the image (export: 0.49%).

## Checks (2026-11-25, export only)

- All 3,050 images and labels match the SHA-256 in the export report. No two images share the same bytes.
- Boxes per class match the export report.
- Class order checked by eye on 3 random `train` images and 8 `NoHelmet` crops: Helmet on hard hats, NoHelmet on bare heads, NoVest on torsos without a vest, Vest on reflective vests, RegularHat on caps and brimmed hats, Person on whole bodies. Small sample, not a full audit.
- Excluded images, with reasons, are in the export report: 23 earlier (`previously_excluded_images`), 24 in this export (`excluded_in_this_export`).

## Known limits

- `NoHelmet` is the rarest class, so its AP varies most.
- Helmet, NoHelmet and RegularHat boxes are small (median 0.3% to 0.5% of the image): expect lower AP at small input sizes.
- Valid and test mix real and AI-generated images: mAP does not measure accuracy on real camera footage.
