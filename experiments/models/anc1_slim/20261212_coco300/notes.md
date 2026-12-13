# ANC1_Slim pretrained on COCO2017, fine-tuned at 768x576

## Goal

Pretrain ANC1_Slim (YOLO-RK3588 in the report) on COCO2017 with the
standard YOLO recipe, then fine-tune it on PPE for the fixed 4:3 NPU
input of 768x576 (H 576, W 768), three seeds. Compare later with the
line from random weights (`../20261206_scratch-768x576/`).

## Method

- Code: `ai/research/anc1_slim/colab/`, Colab Pro, NVIDIA L4,
  Ultralytics 8.4.154, torch 2.14.1+cu130, Python 3.13. Finished
  2026-12-12.
- Models: `ai/models/anc1_slim_coco80/` (stage 1) and
  `ai/models/anc1_slim_coco300/` (stage 2).
- Stage 2 starts from the stage 1 `best.pt`. Ultralytics copies the
  layers of the same shape and maps the class head by name, so the
  COCO `person` row starts the PPE `Person` row (log:
  `cls_remap_person=True`).

| Stage | Data | Input | Epochs | Optimizer | Batch |
|---|---|---|---|---|---|
| 1 | COCO2017 (118,287 train, 5,000 val) | 640 | 300, close_mosaic 10 | SGD lr0 0.01 | 64 |
| 2a | `ppe_6class` | 768, square, mosaic | 100 | AdamW lr0 5e-4 | 32 |
| 2b | `ppe_6class_4x3` train + valid only | 576x768, `rect=True` | 20 | AdamW lr0 5e-5 | 32 |

The `test` split of `ppe_6class_4x3` was never uploaded: the tar sent
to Colab holds `train` and `valid` only (sha256 matches the packed
tar). Values are from the `args.yaml` of each run.

## Runs

Local only (gitignored), copied from the Drive download (zip parts
and sha256 in each `SOURCE.txt`):

| Run | Content |
|---|---|
| `experiments/runs/coco2017_anc1_slim_coco80_300ep_s0/` | Stage 1, with `eval/coco_val2017/` (pycocotools) |
| `experiments/runs/ppe_6class_4x3_anc1_slim_coco300_120ep_s{0,1,2}/` | Phase 2b; phase 2a in `phase1/` |

The stage 1 weights are the start of any later PPE fine-tuning
(`PRETRAINED` of `ai/models/anc1_slim_coco300/`), so a new dataset
needs only phases 2a and 2b. They are not in git (no large files in
the repos); copies: this run folder, the zip parts on Google Drive
(`MyDrive/rk3588_anc1_coco300/`). Check a copy with sha256:

| File | sha256 |
|---|---|
| `weights/best.pt` | `bde7fd369b96e0de3ec0013740bb8e8446d3aadb0da83eebd39ef8d81d86b46c` |
| `weights/last.pt` | `2db55bdd29aed2ee63e61552614d0f294b43a8b87470d769ce7f0aa5f8d02e0d` |

Every copied file matches the sha256 of the run's
`artifact_manifest.json`. Data issues, all recorded in `SOURCE.txt`:

- The Drive logs hold only the last session (the notebook copies the
  local log over the Drive log); the cell outputs are in
  `logs/notebook_outputs.txt`.
- `sessions_history.jsonl` was never synced (`.jsonl` is not in
  `SYNC_SUFFIXES`), so the resume history is lost.
- Seed 1 phase 2a: the session ended after epoch 100, before the
  Ultralytics end of training; its weights keep the optimizer and
  its curve plots are missing. Phase 2b of seed 1 starts from it.

## Results

Stage 1, COCO val2017, pycocotools (`eval/coco_val2017/`):

| AP50-95 | AP50 | AP75 | AP_S | AP_M | AP_L | AR100 | person AP50-95 |
|---|---|---|---|---|---|---|---|
| 0.3872 | 0.5565 | 0.4228 | 0.2176 | 0.4293 | 0.5165 | 0.6019 | 0.5406 |

Stage 2, FP32 on `ppe_6class_4x3/valid` (349 images), the Colab
evaluator at (576, 768) with COCOeval in the original image space
(`summary_3seed_fp32_valid.md` here). The winner on valid is
`best.pt` for every seed.

| Seed | AP50-95 | AP50 | Safety AP | NoHelmet | NoVest |
|---|---|---|---|---|---|
| 0 | 0.7142 | 0.9688 | 0.6798 | 0.7073 | 0.6523 |
| 1 | 0.7128 | 0.9677 | 0.6788 | 0.7100 | 0.6476 |
| 2 | 0.7120 | 0.9691 | 0.6748 | 0.7064 | 0.6432 |

Ultralytics val during training (mAP50-95 / mAP50, best epoch in
brackets), the same measure as in the scratch notes:

| Seed | Phase 2a best (`ppe_6class` valid) | Phase 2b best (`ppe_6class_4x3` valid) |
|---|---|---|
| 0 | 0.7093 / 0.9694 (89) | 0.7131 / 0.9699 (20) |
| 1 | 0.7087 / 0.9675 (96) | 0.7129 / 0.9688 (12) |
| 2 | 0.7079 / 0.9665 (83) | 0.7128 / 0.9708 (20) |

None of these are leaderboard numbers: they are on `valid`, the split
used to pick the weights.

## Limits

- Against the scratch line, the PPE phases differ in more than the
  COCO pretraining: first phase 100 epochs, batch 32, lr0 5e-4 here
  against 185 epochs, batch 8, lr0 0.001; other GPU. A gap between the
  two lines cannot be put on the pretraining alone.

## Test results (protocol v2, 2026-12-13)

Both lines, `weights/best.pt` of each run, scored with the same code.
The eval JSONs were re-scored at ai `6b6bcf9` (clean, board INT8 from
the saved dumps) with identical numbers. The export, dump and tier-2
JSONs were made just before that commit and record `dirty`; no Python
file changed between those runs and the commit. FP32 = `eval/pt_fp32_ppe6_4x3_test.json`; INT8 = six-output
split head, calibrated on `ppe_6class_4x3/calib_576x768`, run on the
board (`eval/rknn_int8_6out_ppe6_4x3_test.json`). Test = 347 images.
Safety AP = mean AP50-95 of NoHelmet and NoVest.

| Line | Seed | FP32 AP50-95 | INT8 AP50-95 | FP32 Safety AP | INT8 Safety AP |
|---|---|---|---|---|---|
| scratch | 0 | 0.6737 | 0.6697 | 0.6477 | 0.6449 |
| scratch | 1 | 0.6728 | 0.6694 | 0.6476 | 0.6452 |
| scratch | 2 | 0.6759 | 0.6721 | 0.6522 | 0.6481 |
| coco300 | 0 | 0.7025 | 0.6899 | 0.6794 | 0.6683 |
| coco300 | 1 | 0.6999 | 0.6887 | 0.6800 | 0.6716 |
| coco300 | 2 | 0.7016 | 0.6884 | 0.6787 | 0.6692 |
| scratch | mean | 0.6741 | 0.6704 | 0.6492 | 0.6460 |
| coco300 | mean | 0.7013 | 0.6890 | 0.6794 | 0.6697 |

- coco300 is higher on every seed, FP32 and INT8; the 3 seeds of the
  two lines do not overlap.
- INT8 costs coco300 0.011 to 0.013 AP50-95, the scratch line 0.003
  to 0.004.
- These numbers are not comparable with `ppe_6class` test (other
  images, crop drops boxes; see the data card).

Tier 2 on the board (`bench/tier2_int8_6out_<mask>.json`, ai
`1b6dfcc`): one pass over the 347 test images, frequencies locked,
after a reboot, post = six-output decode + NMS on the CPU. A VS Code
remote server was connected to the board (idle apart from its own
processes). Ranges over 3 seeds, ms:

| Line | Core mask | NPU p50 | E2E p50 | E2E p95 |
|---|---|---|---|---|
| scratch | AUTO | 17.30 to 17.32 | 22.27 to 22.29 | 24.37 to 24.42 |
| coco300 | AUTO | 17.31 to 17.32 | 22.25 to 22.28 | 24.36 to 24.50 |
| scratch | CORE_0_1_2 | 8.70 to 9.00 | 13.90 to 13.95 | 16.30 to 16.53 |
| coco300 | CORE_0_1_2 | 8.83 to 8.95 | 13.96 to 14.00 | 16.27 to 16.39 |

Same architecture, so the latency is the same within noise. A first
pass before the reboot, during a CPU0 tasklet storm, gave NPU p50
8.06 to 8.10 ms and E2E p50 about 12.95 ms at CORE_0_1_2, about 1 ms
lower; the cause of the difference was not tested.

Check before these runs: scratch s0 `last.pt` (the weights of the
2026-12-06 export) gave FP32 0.6731 and board INT8 0.6703, equal to
the 2026-12-06 results on every class. The `.rknn` bytes cannot be
compared: two RKNN-Toolkit2 2.3.2 builds of the same ONNX and
calibration list differ (about 1,400 bytes).

## Open

- Leaderboard rows for `ppe_6class_4x3` (schema decision pending).
- Gap between the lines: see Limits, not only the pretraining.
