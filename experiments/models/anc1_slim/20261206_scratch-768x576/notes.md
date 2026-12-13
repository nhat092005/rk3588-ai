# ANC1_Slim from random weights at 768x576

## Goal

Train ANC1_Slim (YOLO-RK3588 in the report) for the fixed 4:3 NPU
input of 768x576 (H 576, W 768), three seeds, before the COCO2017
pretraining line on Colab.

## Method

- Model: `ai/models/anc1_slim_scratch/anc1_slim_scratch.yaml`
  (LeakyReLU 0.1, reg_max=1, end2end=False, 5,088,574 parameters).
- Code: `ai/research/anc1_slim/scratch/` (`train_phase1.py`,
  `train_phase2.py`), Ultralytics 8.4.154, local GPU, 2026-12-06.

| Phase | Data | Input | Epochs | Optimizer | Augmentation |
|---|---|---|---|---|---|
| 1 | `ppe_6class` | 768, square | 185 | AdamW lr0 0.001, lrf 0.01, cos | mosaic 1.0, close_mosaic 0, erasing 0.4 |
| 2 | `ppe_6class_4x3` | 576x768, `rect=True` | 20 | AdamW lr0 5e-5, lrf 0.1, cos | mosaic, mixup, cutmix off; scale 0.25, translate 0.05, fliplr 0.5 |

Phase 2 starts from the phase 1 `best.pt` of the same seed. Batch 8,
AMP, `deterministic=True`, seeds 0, 1, 2. The six `args.yaml` files
hold these values.

## Runs

Local only (gitignored):
`experiments/runs/ppe_6class_4x3_anc1_slim_scratch_205ep_s{0,1,2}/`.
Phase 2 is the run folder; phase 1 is `phase1/` inside it. Each has a
`SOURCE.txt` with the sha256 of the scripts that ran.

## Results (Ultralytics val during training)

mAP50-95 / mAP50 on the `valid` split of each phase's dataset, so the
two phases are not on the same images and are not comparable.

| Seed | Phase 1 best (epoch) | Phase 1 last | Phase 2 best (epoch) | Phase 2 last |
|---|---|---|---|---|
| 0 | 0.6855 / 0.9614 (168) | 0.6849 / 0.9619 | 0.6902 / 0.9642 (18) | 0.6896 / 0.9645 |
| 1 | 0.6845 / 0.9583 (168) | 0.6833 / 0.9585 | 0.6912 / 0.9622 (14) | 0.6901 / 0.9619 |
| 2 | 0.6852 / 0.9613 (177) | 0.6844 / 0.9606 | 0.6898 / 0.9628 (7) | 0.6886 / 0.9626 |

These are not leaderboard numbers: the leaderboard uses the protocol
evaluator on `test`.

## Test results

Protocol v2 on `ppe_6class_4x3/test`, FP32 and board INT8 (six-output
head), with tier-2 latency: in
`experiments/models/anc1_slim/20261212_coco300/notes.md`, next to the
COCO-pretrained line. Mean of 3 seeds: FP32 0.6741, INT8 0.6704
AP50-95. The 2026-12-06 accuracy in
`tmp/01_research/2026-12-06_anc1-slim-4x3/` was reproduced on every
class (scratch s0 `last.pt`: FP32 0.6731, board INT8 0.6703). The
`.rknn` bytes were not (RKNN-Toolkit2 builds differ run to run), and
the latency was not compared (frequencies were not locked then).
