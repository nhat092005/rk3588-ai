"""Phase 2 of ANC1_Slim: fine-tune phase 1 on ppe_6class_4x3.

576x768 rect=True, batch 8, AdamW lr0 5e-5, 20 epochs. Run from the
ai repo root:
    ../.venv/bin/python -m ai.research.anc1_slim.scratch.train_phase2
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from ai.paths import DATA_DIR, REPO_ROOT

CUR_DIR = Path(__file__).resolve().parent
# Same bytes as the yaml the runs used (pruning study, 2026-12-05)
YAML_PATH = REPO_ROOT / "ai/models/anc1_slim_scratch/anc1_slim_scratch.yaml"
DATA_YAML_4X3 = DATA_DIR / "ppe_6class_4x3/data.yaml"
PROJECT_DIR = CUR_DIR / "runs"


def make_phase2_verifier(
    ref_state_dict: dict[str, torch.Tensor],
) -> Callable[[DetectionTrainer], None]:
    """Return the on_train_start check of phase 2 against phase 1."""

    def verify_phase2_start(trainer: DetectionTrainer) -> None:
        act_types = {
            type(m.act).__name__
            for m in trainer.model.modules()
            if hasattr(m, "act")
        }
        slopes = [
            m.act.negative_slope
            for m in trainer.model.modules()
            if hasattr(m, "act") and hasattr(m.act, "negative_slope")
        ]
        assert act_types == {"LeakyReLU"}, (
            f"Unexpected activations: {act_types}"
        )
        assert slopes, "Expected LeakyReLU(0.1)"
        assert all(abs(s - 0.1) < 1e-6 for s in slopes), (
            "Expected LeakyReLU(0.1)"
        )
        head = trainer.model.model[-1]
        assert int(head.reg_max) == 1, (
            f"Expected reg_max=1, got {head.reg_max}"
        )
        assert getattr(head, "end2end", False) is False, (
            "Expected end2end=False"
        )

        cur_sd = trainer.model.float().state_dict()
        assert len(cur_sd) == len(ref_state_dict), (
            f"Key count mismatch: {len(cur_sd)} vs {len(ref_state_dict)}"
        )
        max_diff = max(
            (ref_state_dict[k].cpu() - cur_sd[k].cpu()).abs().max().item()
            for k in ref_state_dict
            if ref_state_dict[k].is_floating_point()
        )
        assert max_diff < 1e-7, (
            f"Phase 1 weights NOT loaded cleanly! max_diff={max_diff}"
        )

        assert type(trainer.optimizer).__name__ == "AdamW", (
            f"Expected AdamW, got {type(trainer.optimizer).__name__}"
        )
        lr0 = float(trainer.optimizer.param_groups[0]["lr"])
        assert abs(lr0 - 5e-5) < 1e-9, f"Expected lr0=5e-5, got {lr0}"

        shapes = np.unique(
            trainer.train_loader.dataset.batch_shapes, axis=0
        ).tolist()
        assert shapes == [[576, 768]], (
            f"Unexpected rect batch_shapes: {shapes}"
        )
        assert isinstance(
            trainer.train_loader.sampler, torch.utils.data.RandomSampler
        ), (
            "Expected RandomSampler (shuffle=True), got "
            f"{type(trainer.train_loader.sampler).__name__}"
        )
        print(
            f"[PHASE2_ASSERT_OK] max_weight_diff={max_diff:.2e} "
            f"keys={len(cur_sd)} acts={act_types} opt=AdamW lr0={lr0} "
            f"batch_shapes={shapes} sampler=RandomSampler",
            flush=True,
        )

    return verify_phase2_start


def main() -> None:
    """Train phase 2 for one seed from its phase 1 best.pt."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--phase1-weights", type=Path, default=None)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    p1_weights = (
        args.phase1_weights
        or (PROJECT_DIR / f"ANC1_Slim_768_p1_s{args.seed}" / "weights/best.pt")
    ).resolve()
    assert p1_weights.exists(), f"Missing Phase 1 weights: {p1_weights}"
    run_name = args.name or f"ANC1_Slim_768_p2_s{args.seed}"

    ref_ckpt = torch.load(
        str(p1_weights), map_location="cpu", weights_only=False
    )
    ref_sd = {
        k: v.clone() for k, v in ref_ckpt["model"].float().state_dict().items()
    }
    del ref_ckpt

    model = YOLO(str(YAML_PATH))
    model.add_callback("on_train_start", make_phase2_verifier(ref_sd))
    model.train(
        data=str(DATA_YAML_4X3),
        pretrained=str(p1_weights),
        resume=False,
        epochs=args.epochs,
        patience=args.epochs,
        batch=args.batch,
        imgsz=768,
        rect=True,
        mosaic=0.0,
        mixup=0.0,
        cutmix=0.0,
        optimizer="AdamW",
        lr0=5e-5,
        lrf=0.1,
        momentum=0.9,
        weight_decay=0.0005,
        warmup_epochs=2.0,
        warmup_bias_lr=0.0,
        cos_lr=True,
        scale=0.25,
        translate=0.05,
        erasing=0.0,
        fliplr=0.5,
        amp=True,
        deterministic=True,
        workers=8,
        device="0",
        seed=args.seed,
        project=str(PROJECT_DIR),
        name=run_name,
        exist_ok=True,
    )
    print(
        f"PHASE2_COMPLETE | best={PROJECT_DIR / run_name / 'weights/best.pt'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
