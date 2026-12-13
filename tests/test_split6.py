"""Tests for the six-output split head (ai.core.rknn.split6)."""

import numpy as np
import pytest
from ultralytics import YOLO

from ai.board.split6 import merge_split6
from ai.core.rknn.split6 import PARITY_TOL, attach_split6
from ai.models.anc1_slim_scratch.anc1_slim_scratch import WEIGHTS


def test_anc1_slim_rect_parity():
    model = YOLO(WEIGHTS).model.float().eval()
    model.fuse(verbose=False)
    _, raw, diff = attach_split6(model, (576, 768))
    assert diff < PARITY_TOL
    nc = model.model[-1].nc
    assert [o.shape for o in raw] == [
        (1, c, 576 // s, 768 // s) for s in (8, 16, 32) for c in (4, nc)
    ]


def test_merge_split6_order():
    outs = [np.full((1, 4 if i % 2 == 0 else 6, 2, 3), i) for i in range(6)]
    boxes, scores = merge_split6(outs)
    assert boxes.shape == (1, 4, 18)
    assert scores.shape == (1, 6, 18)
    assert boxes[0, 0].tolist() == [0] * 6 + [2] * 6 + [4] * 6
    assert scores[0, 0].tolist() == [1] * 6 + [3] * 6 + [5] * 6
    with pytest.raises(ValueError, match="6"):
        merge_split6(outs[:2])
