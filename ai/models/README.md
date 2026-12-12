# Models

One folder per model, no training logic.

| Folder | Weights | Training |
|---|---|---|
| `yolov8n_baseline/` | `yolov8n.pt` | Fine-tuned, pretrained |
| `yolov5n_scratch/`, `yolov6n_scratch/`, `yolov8n_scratch/`, `yolov9t_scratch/`, `yolov10n_scratch/`, `yolo11n_scratch/`, `yolo12n_scratch/`, `yolo26n_scratch/` | Ultralytics yaml | From random weights |
| `anc1_scratch/` | `anc1_scratch.yaml` (custom, LeakyReLU, NPU all-core) | From random weights. The 3 runs were trained by `train_candidate.py` outside `make train`, with the same settings as the config |
| `anc1_slim_scratch/` | `anc1_slim_scratch.yaml` (ANC1_Slim, YOLO-RK3588 in the report) | From random weights, 2 phases: 185 epochs on `ppe_6class` at 768, then 20 epochs on `ppe_6class_4x3` at 768x576. No config (a config has one phase): recipe in `ai/research/anc1_slim/` |

## Add a model

1. Create `<name>/` with an empty `__init__.py` and `<name>.py`, which defines `WEIGHTS` (and `PRETRAINED` if needed).
2. A custom architecture also needs `<name>.yaml` in the folder.
3. Add a config in `ai/automation/configs/` with `model: <name>` (checked by `tests/test_models.py`).

Weights download into `~/.cache/ultralytics/weights/`.
