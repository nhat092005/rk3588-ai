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

## Open

- Protocol evaluation at (576, 768) on `ppe_6class_4x3/test`, INT8
  6-out export and board latency for these 3 runs and the 3 scratch
  runs with the same evaluator, after the pipeline extension.
