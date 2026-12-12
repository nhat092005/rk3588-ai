"""Phase 1 of ANC1_Slim from random weights: ppe_6class at 768.

Square mosaic, batch 8, 185 epochs, AdamW lr0 0.001. Run from the ai
repo root:
    ../.venv/bin/python -m ai.research.anc1_slim.scratch.train_phase1
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from ai.paths import DATA_DIR, REPO_ROOT

CUR_DIR = Path(__file__).resolve().parent
# Same bytes as the yaml the runs used (pruning study, 2026-12-05)
YAML_PATH = REPO_ROOT / "ai/models/anc1_slim_scratch/anc1_slim_scratch.yaml"
DATA_YAML = DATA_DIR / "ppe_6class/data.yaml"
PROJECT_DIR = CUR_DIR / "runs"


def verify_phase1_start(trainer: DetectionTrainer) -> None:
    """Assert the architecture and the optimizer before step 1.

    LeakyReLU 0.1, reg_max=1, end2end=False, AdamW lr0 0.001.
    """
    slopes = [
        m.act.negative_slope
        for m in trainer.model.modules()
        if hasattr(m, "act") and hasattr(m.act, "negative_slope")
    ]
    act_types = {
        type(m.act).__name__
        for m in trainer.model.modules()
        if hasattr(m, "act")
    }
    assert act_types == {"LeakyReLU"}, f"Unexpected activations: {act_types}"
    assert slopes, "Expected LeakyReLU(0.1)"
    assert all(abs(s - 0.1) < 1e-6 for s in slopes), "Expected LeakyReLU(0.1)"
    head = trainer.model.model[-1]
    assert int(head.reg_max) == 1, f"Expected reg_max=1, got {head.reg_max}"
    assert getattr(head, "end2end", False) is False, "Expected end2end=False"
    assert type(trainer.optimizer).__name__ == "AdamW", (
        f"Expected AdamW, got {type(trainer.optimizer).__name__}"
    )
    lr0 = float(trainer.optimizer.param_groups[0]["lr"])
    assert abs(lr0 - 0.001) < 1e-9, f"Expected lr0=0.001, got {lr0}"
    print(
        f"[PHASE1_ASSERT_OK] acts={act_types} reg_max={head.reg_max} "
        f"end2end={head.end2end} opt=AdamW lr0={lr0} "
        f"batch={trainer.batch_size} imgsz={trainer.args.imgsz}",
        flush=True,
    )


def main() -> None:
    """Train phase 1 for one seed."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=185)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    run_name = args.name or f"ANC1_Slim_768_p1_s{args.seed}"
    model = YOLO(str(YAML_PATH))
    model.add_callback("on_train_start", verify_phase1_start)
    model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        patience=args.epochs,
        batch=args.batch,
        imgsz=768,
        rect=False,
        mosaic=1.0,
        close_mosaic=0,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        momentum=0.9,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_bias_lr=0.0,
        cos_lr=True,
        erasing=0.4,
        amp=True,
        deterministic=True,
        pretrained=False,
        workers=8,
        device="0",
        seed=args.seed,
        project=str(PROJECT_DIR),
        name=run_name,
        exist_ok=True,
    )
    print(
        f"PHASE1_COMPLETE | best={PROJECT_DIR / run_name / 'weights/best.pt'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
