"""Evaluation Protocol v2: one evaluator for every model and precision.

Dataset loading, LetterBox, NMS, and AP come from the same Ultralytics
code that model.val() uses, so FP32 (PyTorch/ONNX) and NPU
(RKNN FP16/INT8) results differ only by the backend. The input size
is a parameter of the protocol (imgsz, written into every result, v1
fixed it at 640). Changing any constant below, or the default IMGSZ,
requires a new PROTOCOL_VERSION (both in rk3588_common.model_io).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from ultralytics.cfg import get_cfg
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.data.augment import LetterBox
from ultralytics.utils import DEFAULT_CFG, nms
from ultralytics.utils.metrics import DetMetrics, box_iou
from ultralytics.utils.ops import xywh2xyxy

from rk3588_common.model_io import EVAL_CONF, IMGSZ, PROTOCOL_VERSION, input_hw

from .dataset import load_dataset_yaml
from .provenance import code_repos

# Ultralytics val settings (EVAL_CONF in rk3588_common.model_io, the
# board dump needs it). EVAL_ names: the deployment NMS settings of
# rk3588_common.model_io are another contract.
EVAL_IOU = 0.7
EVAL_MAX_DET = 300
# Ultralytics NMS stops early after 2 + 0.05 s per image, which would
# silently truncate outputs with thousands of boxes above EVAL_CONF
# (hybrid recipes h3 and h4)
MAX_TIME_IMG = 60.0
IOU_THRESHOLDS = torch.linspace(0.5, 0.95, 10)

# eval set name -> (dataset folder in data/, split key in its data.yaml)
EVAL_SETS = {
    "ppe6_test": (
        "ppe_6class",
        "test",
    ),  # common test set for every model (350 images)
    "ppe6_4x3_test": (
        "ppe_6class_4x3",
        "test",
    ),  # the same test images cropped to the 4:3 camera frame (347)
}
# Eval sets reported for a model trained on each dataset.
EVAL_SETS_BY_DATASET = {
    "ppe_6class": ["ppe6_test"],
    "ppe_6class_4x3": ["ppe6_4x3_test"],
}

# A backend maps a uint8 RGB NCHW batch (1, 3, imgsz, imgsz) and its
# image path to raw predictions (1, 4 + nc, anchors) in input pixels.
Backend = Callable[..., torch.Tensor]  # backend(img, im_file=...)


def build_eval_loader(
    eval_set: str, imgsz: int | tuple[int, int] = IMGSZ
) -> tuple[DataLoader, dict[int, str]]:
    """Build deterministic Ultralytics val dataloader for eval_set.

    imgsz is an int (square) or (H, W). For (H, W) the dataset loads
    the long side at max(H, W) and the val LetterBox fits it into
    (H, W), the same steps as rk3588_common.model_io.preprocess.
    """
    th, tw = input_hw(imgsz)
    dataset_name, split = EVAL_SETS[eval_set]
    data = load_dataset_yaml(dataset_name)
    if split not in data:
        raise KeyError(f"data/{dataset_name}/data.yaml has no '{split}' key")
    img_path = str(Path(data["path"]) / data[split])
    data["names"] = dict(enumerate(data["names"]))
    data["channels"] = 3

    cfg = get_cfg(
        DEFAULT_CFG,
        {"imgsz": max(th, tw), "rect": False, "task": "detect", "mode": "val"},
    )
    dataset = build_yolo_dataset(cfg, img_path, 1, data, mode="val", stride=32)
    if th != tw:  # transforms = [LetterBox, Format]: keep Format
        dataset.transforms.transforms[0] = LetterBox(
            new_shape=(th, tw), scaleup=False
        )
    loader = build_dataloader(dataset, batch=1, workers=4, shuffle=False)
    return loader, data["names"]


def dataset_fingerprint(im_files: list[str], label_files: list[str]) -> str:
    """Compute sha256 over image bytes and label text in name order.

    data/** is git-ignored, so this proves which data was evaluated.
    """
    h = hashlib.sha256()
    for im, lb in sorted(zip(im_files, label_files, strict=True)):
        h.update(Path(im).name.encode())
        h.update(Path(im).read_bytes())
        h.update(Path(lb).read_bytes() if Path(lb).exists() else b"")
    return h.hexdigest()


def match_predictions(
    pred_cls: torch.Tensor, true_cls: torch.Tensor, iou: torch.Tensor
) -> np.ndarray:
    """Match predictions greedily like BaseValidator (no scipy)."""
    correct = np.zeros((pred_cls.shape[0], IOU_THRESHOLDS.numel()), dtype=bool)
    iou = (iou * (true_cls[:, None] == pred_cls)).cpu().numpy()
    for i, threshold in enumerate(IOU_THRESHOLDS.tolist()):
        matches = np.array(np.nonzero(iou >= threshold)).T
        if matches.shape[0]:
            if matches.shape[0] > 1:
                matches = matches[
                    iou[matches[:, 0], matches[:, 1]].argsort()[::-1]
                ]
                matches = matches[
                    np.unique(matches[:, 1], return_index=True)[1]
                ]
                matches = matches[
                    np.unique(matches[:, 0], return_index=True)[1]
                ]
            correct[matches[:, 1].astype(int), i] = True
    return correct


def evaluate(
    backend: Backend,
    eval_set: str,
    limit: int | None = None,
    imgsz: int | tuple[int, int] = IMGSZ,
) -> dict:
    """Run protocol v2 at imgsz on eval_set; return a JSON dict.

    imgsz is an int (square) or (H, W).
    """
    th, tw = input_hw(imgsz)
    loader, names = build_eval_loader(eval_set, imgsz)
    metrics = DetMetrics(names=names)
    im_files, label_files = [], []

    for n, batch in enumerate(loader):
        if limit is not None and n >= limit:
            break
        img = batch["img"]
        preds = backend(img, im_file=batch["im_file"][0])
        det = nms.non_max_suppression(
            preds,
            EVAL_CONF,
            EVAL_IOU,
            nc=0,
            multi_label=True,
            agnostic=False,
            max_det=EVAL_MAX_DET,
            max_time_img=MAX_TIME_IMG,
        )[0].cpu()

        cls = batch["cls"].squeeze(-1)
        gt = (
            xywh2xyxy(batch["bboxes"])
            * torch.tensor(img.shape[2:])[[1, 0, 1, 0]]
        )
        pred_cls = det[:, 5]
        if cls.shape[0] and det.shape[0]:
            tp = match_predictions(pred_cls, cls, box_iou(gt, det[:, :4]))
        else:
            tp = np.zeros((det.shape[0], IOU_THRESHOLDS.numel()), dtype=bool)
        metrics.update_stats(
            {
                "tp": tp,
                "conf": det[:, 4].numpy(),
                "pred_cls": pred_cls.numpy(),
                "target_cls": cls.numpy(),
                "target_img": np.unique(cls.numpy()),
                "im_name": Path(batch["im_file"][0]).name,
            }
        )
        im_files.append(batch["im_file"][0])
        label_files.append(
            loader.dataset.label_files[n]
        )  # shuffle=False, batch=1: batch n is item n

    metrics.process()
    box = metrics.box
    mp, mr, map50, map50_95 = box.mean_results()
    per_class = {}
    for i, c in enumerate(box.ap_class_index):
        p, r, ap50, ap = box.class_result(i)
        per_class[names[int(c)]] = {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "ap50": round(float(ap50), 4),
            "ap50_95": round(float(ap), 4),
            "instances": int(metrics.nt_per_class[int(c)]),
        }

    return {
        "protocol_version": PROTOCOL_VERSION,
        "protocol": {
            "input": (
                f"LetterBox {th}x{tw}, rect=False, "
                "scaleup=False, center, pad 114"
            ),
            "imgsz": imgsz if isinstance(imgsz, int) else [th, tw],
            "conf": EVAL_CONF,
            "iou": EVAL_IOU,
            "max_det": EVAL_MAX_DET,
            "multi_label": True,
        },
        "repos": code_repos(),
        "ultralytics_version": version("ultralytics"),
        "torch_version": version("torch"),
        "eval_set": eval_set,
        "dataset": EVAL_SETS[eval_set][0],
        "split": EVAL_SETS[eval_set][1],
        "n_images": len(im_files),
        "classes": list(names.values()),
        "dataset_fingerprint": dataset_fingerprint(im_files, label_files),
        "precision": round(float(mp), 4),
        "recall": round(float(mr), 4),
        "map50": round(float(map50), 4),
        "map50_95": round(float(map50_95), 4),
        "per_class": per_class,
    }
