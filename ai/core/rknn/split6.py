"""INT8 RKNN export of a Detect model with the six-output split head.

The head's forward is replaced by its raw box and class convolutions
per stride (ai.board.split6.OUTPUT_NAMES, the order deploy reads), so
no Reshape or Concat of the head runs on the NPU. Before the ONNX
export the six outputs, decoded by ai.board.split6.decode_split6, must
match the model's own output on a random input. Built with the
RKNN-Toolkit2 API: Ultralytics' RKNN export has no split head. Run one
export per process (Ultralytics keeps module state between models).
"""

from __future__ import annotations

import os
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import yaml

from ai.board.split6 import OUTPUT_NAMES, decode_split6
from rk3588_common.model_io import input_hw
from rk3588_common.provenance import file_sha256

PARITY_TOL = 1e-3  # max |decoded six outputs - model output| in pixels


def attach_split6(
    model: torch.nn.Module, imgsz: tuple[int, int]
) -> tuple[torch.Tensor, list[np.ndarray], float]:
    """Give a fused eval model the six-output head; check its decode.

    Returns the random input, the six outputs on it, and their decoded
    max abs difference from the model's own output (>= PARITY_TOL
    raises).
    """
    head = model.model[-1]
    if not hasattr(head, "one2many"):
        raise ValueError(
            f"--split6 needs a Detect head with one2many, got "
            f"{type(head).__name__}"
        )
    torch.manual_seed(0)
    x = torch.rand(1, 3, *imgsz)
    with torch.no_grad():
        ref = model(x)[0].numpy()
    box, cls = head.one2many["box_head"], head.one2many["cls_head"]

    def split6_forward(feats: list[torch.Tensor]) -> tuple:
        return tuple(
            o
            for i in range(head.nl)
            for o in (box[i](feats[i]), cls[i](feats[i]))
        )

    head.forward = split6_forward
    with torch.no_grad():
        raw = [t.numpy() for t in model(x)]
    dec = decode_split6(raw, imgsz)
    if dec.shape != ref.shape:
        raise ValueError(f"decoded {dec.shape}, model output {ref.shape}")
    max_abs_diff = float(np.abs(dec - ref).max())
    if max_abs_diff >= PARITY_TOL:
        raise ValueError(f"six-output decode differs by {max_abs_diff}")
    return x, raw, max_abs_diff


def export_split6(
    weights: Path,
    imgsz: int | tuple[int, int],
    calib_txt: Path,
    out_dir: Path,
) -> dict:
    """Export weights to out_dir/best-rk3588.rknn (INT8, six outputs).

    calib_txt lists the calibration images, already at the input size
    imgsz. Also writes split6.onnx, build_rknn.log and metadata.yaml.
    Returns the facts of the export for its JSON record.
    """
    from rknn.api import RKNN
    from ultralytics import YOLO

    th, tw = input_hw(imgsz)
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    yolo = YOLO(str(weights))
    model = yolo.model.float().eval()
    model.fuse(verbose=False)
    x, raw, max_abs_diff = attach_split6(model, (th, tw))

    onnx_path = out_dir / "split6.onnx"
    torch.onnx.export(
        model,
        x,
        str(onnx_path),
        opset_version=19,
        input_names=["images"],
        output_names=list(OUTPUT_NAMES),
        dynamic_axes=None,
    )

    rknn_path = out_dir / "best-rk3588.rknn"
    cwd = Path.cwd()
    os.chdir(out_dir)  # the toolkit writes check*.onnx into the cwd
    try:
        rknn = RKNN(verbose=True, verbose_file=str(out_dir / "build_rknn.log"))
        try:
            steps = (
                rknn.config(
                    mean_values=[[0, 0, 0]],
                    std_values=[[255, 255, 255]],
                    target_platform="rk3588",
                ),
                rknn.load_onnx(model=str(onnx_path)),
                rknn.build(do_quantization=True, dataset=str(calib_txt)),
                rknn.export_rknn(str(rknn_path)),
            )
            # each step returns 0 on success; a failed step logs why
            if any(steps):
                raise RuntimeError(f"RKNN build failed: {steps}")
        finally:
            rknn.release()
    finally:
        for check in out_dir.glob("check*_*.onnx"):
            check.unlink()
        os.chdir(cwd)

    reg_max = int(model.model[-1].reg_max)
    (out_dir / "metadata.yaml").write_text(
        yaml.safe_dump(
            {
                "split_head": True,  # pixel boxes, decoded on the CPU
                "split_head_6out": True,
                "reg_max": reg_max,
                "imgsz": [th, tw],
                "args": {"quantize": 8, "imgsz": [th, tw]},
                "names": dict(yolo.names),
            },
            sort_keys=False,
        )
    )
    return {
        "rknn_file": rknn_path,
        "onnx_file": onnx_path,
        "imgsz": [th, tw],
        "reg_max": reg_max,
        "output_shapes": {
            n: list(t.shape) for n, t in zip(OUTPUT_NAMES, raw, strict=True)
        },
        "parity_max_abs_diff": max_abs_diff,
        "rknn_sha256": file_sha256(rknn_path),
        "onnx_sha256": file_sha256(onnx_path),
        "torch_version": version("torch"),
    }
