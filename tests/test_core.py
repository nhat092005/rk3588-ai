"""Tests for ai.core against frozen fixtures.

Full evaluation (evaluate() on ppe6_test) is covered by the golden test
(make golden-test).
"""

import cases
import numpy as np
import pytest

from ai.core import backends, evaluator, provenance
from rk3588_common import model_io

EXPECTED = np.load(cases.CORE_EXPECTED)


def test_dataset_fingerprint(tmp_path):
    ims, lbs = cases.write_dataset_files(tmp_path)
    assert evaluator.dataset_fingerprint(ims, lbs) == str(
        EXPECTED["fingerprint"]
    )


@pytest.mark.parametrize("case", range(4))
def test_match_predictions(case):
    assert np.array_equal(
        evaluator.match_predictions(*cases.match_inputs(case)),
        EXPECTED[f"match{case}"],
    )


def test_match_predictions_not_trivial():
    assert EXPECTED["match0"].any()
    assert not EXPECTED["match0"].all()


@pytest.mark.parametrize(
    ("quantize", "split"), [(8, False), (16, False), (8, True)]
)
def test_rknn_dump_backend(tmp_path, quantize, split):
    img = cases.write_dump(tmp_path, quantize, split)
    backend = backends.RknnDumpBackend(
        tmp_path / "dump.npz", tmp_path, evaluator.EVAL_CONF
    )
    got = backend(img, im_file="images/x.jpg").numpy()
    assert np.array_equal(got, EXPECTED[f"dump_q{quantize}_s{int(split)}"])


def test_rknn_dump_backend_rejects_other_input(tmp_path):
    img = cases.write_dump(tmp_path, 8, False)
    backend = backends.RknnDumpBackend(
        tmp_path / "dump.npz", tmp_path, evaluator.EVAL_CONF
    )
    with pytest.raises(ValueError, match="board input differs"):
        backend(img + 1, im_file="images/x.jpg")


def test_protocol_constants():
    # The fixture holds protocol v1. v2 makes the input size a
    # parameter, every other constant is unchanged.
    got = [
        evaluator.IMGSZ,
        evaluator.EVAL_CONF,
        evaluator.EVAL_IOU,
        evaluator.EVAL_MAX_DET,
        evaluator.MAX_TIME_IMG,
    ]
    assert np.array_equal(np.array(got, dtype=str), EXPECTED["constants"][1:])
    assert str(EXPECTED["constants"][0]) == "v1"
    assert evaluator.PROTOCOL_VERSION == "v2"
    assert np.array_equal(
        evaluator.IOU_THRESHOLDS.numpy(), EXPECTED["iou_thresholds"]
    )
    assert evaluator.PROTOCOL_VERSION is model_io.PROTOCOL_VERSION
    assert evaluator.IMGSZ is model_io.IMGSZ


def test_eval_sets():
    assert evaluator.EVAL_SETS == {
        "ppe6_test": ("ppe_6class", "test"),
        "ppe6_4x3_test": ("ppe_6class_4x3", "test"),
    }
    assert evaluator.EVAL_SETS_BY_DATASET == {
        "ppe_6class": ["ppe6_test"],
        "ppe_6class_4x3": ["ppe6_4x3_test"],
    }


def test_code_repos():
    repos = provenance.code_repos()
    assert set(repos) == {"ai", "common"}
    assert all(set(state) == {"commit", "dirty"} for state in repos.values())


def test_rect_eval_loader_matches_preprocess(tmp_path, monkeypatch):
    """At (H, W) the eval loader feeds the same pixels as preprocess."""
    import cv2

    hw = (576, 768)
    srcs = cases.write_calib_images(tmp_path / "images")
    (tmp_path / "labels").mkdir()
    for src in srcs:
        (tmp_path / "labels" / f"{src.stem}.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n"
        )
    monkeypatch.setitem(evaluator.EVAL_SETS, "tmp_set", ("tmp", "val"))
    monkeypatch.setattr(
        evaluator,
        "load_dataset_yaml",
        lambda _name: {"path": str(tmp_path), "val": "images", "names": ["a"]},
    )
    loader, _ = evaluator.build_eval_loader("tmp_set", hw)
    for batch in loader:
        img = batch["img"].numpy()
        assert img.shape == (1, 3, *hw)
        want = model_io.preprocess(cv2.imread(batch["im_file"][0]), hw)[0]
        np.testing.assert_array_equal(img[0].transpose(1, 2, 0), want[0])
