"""Decode of the six-output split head, on the board and on the PC.

The model returns the raw box and class convolutions of each stride,
in the order deploy reads them (library/vision/postproc/postprocess.h):
p3_box, p3_cls, p4_box, p4_cls, p5_box, p5_cls, each (B, C, H/s, W/s).
Flattened row by row and joined per kind, they are the two outputs of
rk3588_common.model_io.decode_split, in the anchor order of
anchors_and_strides. numpy only: the board syncs ai/board/, not
ai/core/.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from rk3588_common.model_io import decode_split

OUTPUT_NAMES = ("p3_box", "p3_cls", "p4_box", "p4_cls", "p5_box", "p5_cls")


def merge_split6(
    outs: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Join the six outputs into boxes (B, 4r, A), scores (B, nc, A)."""
    if len(outs) != len(OUTPUT_NAMES):
        raise ValueError(f"{len(outs)} outputs, a split head has 6")
    flat = []
    for out in outs:
        a = np.asarray(out, dtype=np.float32)
        flat.append(a.reshape(a.shape[0], a.shape[1], -1))
    return np.concatenate(flat[0::2], axis=2), np.concatenate(
        flat[1::2], axis=2
    )


def decode_split6(
    outs: Sequence[np.ndarray], imgsz: int | tuple[int, int]
) -> np.ndarray:
    """Decode the six outputs into (B, 4 + nc, A), boxes in pixels."""
    boxes, scores = merge_split6(outs)
    return decode_split(boxes, scores, imgsz)
