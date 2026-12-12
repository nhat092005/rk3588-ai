# Models

One folder per model, no training logic.

| Folder | Weights | Training |
|---|---|---|
| `yolov8n_baseline/` | `yolov8n.pt` | Fine-tuned, pretrained |
| `yolov5n_scratch/`, `yolov6n_scratch/`, `yolov8n_scratch/`, `yolov9t_scratch/`, `yolov10n_scratch/`, `yolo11n_scratch/`, `yolo12n_scratch/`, `yolo26n_scratch/` | Ultralytics yaml | From random weights |

## Add a model

1. Create `<name>/` with an empty `__init__.py` and `<name>.py`, which defines `WEIGHTS` (and `PRETRAINED` if needed).
2. A custom architecture also needs `<name>.yaml` in the folder.
3. Add a config in `ai/automation/configs/` with `model: <name>` (checked by `tests/test_models.py`).

Weights download into `~/.cache/ultralytics/weights/`. Older models (ReLU, no-DFL, all-core, ...) stay in `legacy-final:ai/models/`, see `LEGACY.md`.
