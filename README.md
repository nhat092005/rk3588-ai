# rk3588-ai

PC side of PPE detection on RK3588: datasets, training, export, evaluation, and NPU measurement. Rules: `STANDARDS.md` of the meta-repo.

## Layout

| Path | Content |
|---|---|
| `ai/core/` | Dataset, trainer, evaluator (Protocol v2), backends (pt, onnx, rknn) |
| `ai/core/rknn/` | RKNN export, hybrid INT8, calibration, tier-1 benchmark |
| `ai/models/` | One folder per model, see [`ai/models/README.md`](ai/models/README.md) |
| `ai/automation/` | `configs/` (runs), `pipeline/` (train, evaluate, export), `bench/`, `report/` |
| `ai/board/` | Harness that runs on the board: `bench/`, `probe/` |
| `ai/npu/latency/` | Readers of the NPU submit trace |
| `ai/research/` | Research lines, migrated on demand |
| `ai/paths.py` | Every path of this repo |
| `data/` | Datasets. Only `DATA_CARD.md` is tracked |
| `experiments/`, `results/` | Runs, notes, tables |
| `scripts/` | Data preparation, figures, command log |

## Run

Work inside the meta-repo (it holds `.venv`), from this directory.

```bash
make help                                           # every target
../.venv/bin/python -m ai.<module>                  # one module
```

| Command | Action |
|---|---|
| `make train CONFIG=ai/automation/configs/<c>.yaml [SEED=<n>]` | Train, evaluate, add to the leaderboard |
| `make evaluate RUN=<id> BACKEND=pt\|onnx\|rknn [PREC=fp16\|int8\|int8h5]` | Protocol v2 evaluation |
| `make export-npu RUN=<id> PREC=fp16\|int8\|int8h5` | Export to RKNN |
| `make benchmark-npu RUN=<id> PREC=<p>` | Tier 1: `eval_perf` from the PC |
| `make bench-board RUN=<id> PREC=<p>` | Tier 2: on the board |
| `make tables DATASET=<ds>` | Report tables |
| `make test` | Tests |

## Rectangular input and the six-output head

The input size of a run is `imgsz` in its `config.yaml` (an int or `[H, W]`, default 640). `evaluate` reads it; the board scripts read it from the model's `metadata.yaml`. A run at another size than 640 is exported only with the six-output split head (the head deploy runs), calibrated on the dataset's `calib_<H>x<W>/` set:

| Step | Command |
|---|---|
| Export | `python -m ai.automation.pipeline.export_npu <id> --split6` (writes `weights/rknn_int8_6out/`, `export_int8_6out.json`) |
| FP32 | `make evaluate RUN=<id> BACKEND=pt` |
| INT8 on the board | `python -m ai.automation.pipeline.evaluate <id> --backend rknn --precision int8 --variant 6out --board <b> --board-dir <d>` |
| Tier 2 | `make bench-board RUN=<id> PREC=int8_6out CORE_MASK=CORE_0_1_2 BOARD_IMAGES=data/ppe_6class_4x3/test/images` |

## Two sets of thresholds

| Use | Constants | Home |
|---|---|---|
| Evaluation (Ultralytics val) | `EVAL_CONF`, `EVAL_IOU`, `EVAL_MAX_DET` | `EVAL_CONF` in `rk3588_common.model_io`, the others in `ai/core/evaluator.py` |
| Deployment (Ultralytics predict) | `CONF`, `IOU`, `MAX_DET` | `rk3588_common.model_io` |

## Board

`make sync-board` copies `ai/board`, `common`, the deploy scripts and the test images to `~/rk3588-board/` on the board. Run there from `ai/`: `../.venv/bin/python -m ai.board.<module>`.

The board has no git checkout: scripts take the PC repo state from `python -m ai.core.provenance board-args`.

## Tests

`test_core`, `test_rknn` and `test_npu_trace` check against frozen expected outputs in `tests/fixtures/` (origin: [`tests/fixtures/README.md`](tests/fixtures/README.md)). The others are plain unit tests.
