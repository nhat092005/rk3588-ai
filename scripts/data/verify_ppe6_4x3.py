"""Verify data/ppe_6class_4x3: staging before the swap, final after.

Run from the ai repo root:
    ../.venv/bin/python -m scripts.data.verify_ppe6_4x3 \
        --root data/.ppe_6class_4x3_staging --mode pre-swap
    ../.venv/bin/python -m scripts.data.verify_ppe6_4x3 \
        --root data/ppe_6class_4x3 --mode post-swap
"""

from __future__ import annotations

import argparse
import csv
import subprocess
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from ai.paths import DATA_DIR, REPO_ROOT

DEFAULT_SRC = DATA_DIR / "ppe_6class"
EXPECTED_DST = DATA_DIR / "ppe_6class_4x3"
NAMES = ["Helmet", "NoHelmet", "NoVest", "Vest", "RegularHat", "Person"]
SPLITS = ("train", "valid", "test")


def check_data_yaml(root: Path) -> None:
    """Check data.yaml: no path key, 6 names, the three splits."""
    data_yaml_path = root / "data.yaml"
    assert data_yaml_path.exists(), f"Missing {data_yaml_path}"
    dy = yaml.safe_load(data_yaml_path.read_text())
    assert "path" not in dy, f"data.yaml must not contain 'path' key: {dy}"
    assert dy.get("nc") == 6, f"Unexpected nc: {dy.get('nc')}"
    assert dy.get("names") == NAMES, f"Unexpected names: {dy.get('names')}"
    assert dy.get("train") == "train/images", dy
    assert dy.get("val") == "valid/images", dy
    assert dy.get("test") == "test/images", dy


def label_rows(label_path: Path) -> list[list[str]]:
    """Return the split label lines that hold at least 5 fields."""
    return [
        line.split()
        for line in label_path.read_text().splitlines()
        if len(line.split()) >= 5
    ]


def check_image(ip: Path) -> tuple[int, int]:
    """Check one 3-channel image with even sides and a 4:3 ratio."""
    bgr = cv2.imread(str(ip), cv2.IMREAD_UNCHANGED)
    assert bgr is not None, f"Bad RGB image {ip}"
    assert bgr.ndim == 3, f"Bad RGB image {ip}"
    assert bgr.shape[2] == 3, f"Bad RGB image {ip}"
    h, w = bgr.shape[:2]
    assert w % 2 == 0, f"Odd dimensions {(w, h)} in {ip}"
    assert h % 2 == 0, f"Odd dimensions {(w, h)} in {ip}"
    msg = f"Out-of-range 4:3 ratio {(w, h)} ({h / w:.4f}) in {ip}"
    assert h * 4 <= w * 3, msg
    assert (h / w) >= 0.7084, msg
    return w, h


def check_label(lp: Path, w: int, h: int) -> int:
    """Check the boxes of one label file; return its NoHelmet count."""
    lines = label_rows(lp)
    assert len(lines) >= 1, f"Empty label file {lp}"
    n_nohelmet = 0
    boxes_px = []
    for parts in lines:
        c = int(parts[0])
        x, y, bw, bh = map(float, parts[1:5])
        assert 0 <= c < 6, f"Bad class {c} in {lp}"
        assert 0.0 <= x <= 1.0, f"OOB center in {lp}: {(x, y)}"
        assert 0.0 <= y <= 1.0, f"OOB center in {lp}: {(x, y)}"
        assert bw > 0.0, f"Zero area box in {lp}"
        assert bh > 0.0, f"Zero area box in {lp}"
        assert x - bw * 0.5 >= -1e-5, f"OOB x in {lp}"
        assert x + bw * 0.5 <= 1.0 + 1e-5, f"OOB x in {lp}"
        assert y - bh * 0.5 >= -1e-5, f"OOB y in {lp}"
        assert y + bh * 0.5 <= 1.0 + 1e-5, f"OOB y in {lp}"
        pw, ph = bw * w, bh * h
        assert min(pw, ph) >= 1.99, (
            f"Tiny <2px box ({pw:.2f}x{ph:.2f}) in {lp}"
        )
        if c == 1:
            n_nohelmet += 1
        boxes_px.append(
            (
                (x - bw * 0.5) * w,
                (y - bh * 0.5) * h,
                (x + bw * 0.5) * w,
                (y + bh * 0.5) * h,
            )
        )
    check_no_duplicate_boxes(boxes_px, lp)
    return n_nohelmet


def check_no_duplicate_boxes(boxes_px: list[tuple], lp: Path) -> None:
    """Check that no two boxes of one image overlap with IoU >= 0.90."""
    for i in range(len(boxes_px)):
        a1, b1, a2, b2 = boxes_px[i]
        ar1 = (a2 - a1) * (b2 - b1)
        for j in range(i + 1, len(boxes_px)):
            d1, e1, d2, e2 = boxes_px[j]
            ix = max(0.0, min(a2, d2) - max(a1, d1))
            iy = max(0.0, min(b2, e2) - max(b1, e1))
            inter = ix * iy
            if inter > 0:
                iou = inter / (ar1 + (d2 - d1) * (e2 - e1) - inter)
                assert iou < 0.90, f"Duplicate box IoU={iou:.3f} in {lp}"


def check_split(
    root: Path, src: Path, sp: str
) -> tuple[set[str], dict[str, tuple[int, int]]]:
    """Check one split; return its stems and image sizes."""
    img_dir = root / sp / "images"
    lbl_dir = root / sp / "labels"
    imgs = sorted(img_dir.glob("*.*"))
    lbls = sorted(lbl_dir.glob("*.txt"))
    img_stems = [p.stem for p in imgs]
    lbl_stems = [p.stem for p in lbls]
    assert len(img_stems) == len(set(img_stems)), (
        f"Duplicate image stems in {sp}"
    )
    assert set(img_stems) == set(lbl_stems), (
        f"Image/label stem mismatch in {sp}"
    )

    src_nh = sum(
        1
        for lp in sorted((src / sp / "labels").glob("*.txt"))
        for parts in label_rows(lp)
        if int(parts[0]) == 1
    )
    sizes: dict[str, tuple[int, int]] = {}
    kept_nh = 0
    for ip in imgs:
        w, h = check_image(ip)
        sizes[ip.stem] = (w, h)
        kept_nh += check_label(lbl_dir / f"{ip.stem}.txt", w, h)

    nh_ret = 100.0 * kept_nh / src_nh
    assert nh_ret >= 98.0, (
        f"{sp} NoHelmet retention too low: {kept_nh}/{src_nh} ({nh_ret:.2f}%)"
    )
    return set(img_stems), sizes


def check_calib_image(p: Path) -> None:
    """Check one 768x576 calibration PNG with no gray-114 border bar."""
    bgr = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    assert bgr is not None, f"Bad calib img {p}"
    assert bgr.shape == (576, 768, 3), f"Bad calib img {p}"
    assert bgr.dtype == np.uint8, f"Bad calib img {p}"

    # Border gray-114 check (>=98% of any outer edge row/col == 114)
    is_114 = np.all(bgr == 114, axis=2)
    for edge_name, edge in (
        ("top", is_114[0, :]),
        ("bottom", is_114[-1, :]),
        ("left", is_114[:, 0]),
        ("right", is_114[:, -1]),
    ):
        assert edge.mean() < 0.98, (
            f"Border gray-114 bar detected ({edge_name}={edge.mean():.3f}) "
            f"in {p.name}"
        )


def check_calib(
    root: Path, train_sizes: dict[str, tuple[int, int]]
) -> tuple[Counter, Counter, Counter]:
    """Check calib_576x768; return class, prefix and bucket counts."""
    calib_dir = root / "calib_576x768"
    calib_imgs = sorted((calib_dir / "images").glob("*.png"))
    assert len(calib_imgs) == 300, (
        f"Expected 300 calib PNGs, found {len(calib_imgs)}"
    )
    calib_txt_lines = [
        line.strip()
        for line in (calib_dir / "calib.txt").read_text().splitlines()
        if line.strip()
    ]
    assert len(calib_txt_lines) == 300, (
        f"Expected 300 lines in calib.txt, found {len(calib_txt_lines)}"
    )

    expected_prefix = str(EXPECTED_DST.resolve() / "calib_576x768" / "images")
    cls_counts = Counter()
    pref_counts = Counter()
    for p, line in zip(calib_imgs, calib_txt_lines, strict=True):
        stem = p.stem
        assert stem in train_sizes, f"Calib stem {stem} not in train!"
        assert line == f"{expected_prefix}/{p.name}", (
            f"Bad calib.txt line: {line}"
        )
        cw, ch = train_sizes[stem]
        assert cw >= 480, f"Calib source {stem} too small: {(cw, ch)}"
        assert ch >= 360, f"Calib source {stem} too small: {(cw, ch)}"
        check_calib_image(p)

        pref_counts[stem.split("_")[0]] += 1
        lp = root / "train" / "labels" / f"{stem}.txt"
        for c in {int(parts[0]) for parts in label_rows(lp)}:
            cls_counts[c] += 1

    for c in range(6):
        assert cls_counts[c] >= 30, (
            f"Calib class {c} below 30: {cls_counts[c]}"
        )
    assert pref_counts["ne"] >= 15, f"Bad calib prefix counts: {pref_counts}"
    assert pref_counts["b02"] >= 30, f"Bad calib prefix counts: {pref_counts}"

    with (calib_dir / "manifest.csv").open() as f:
        cm_rows = list(csv.DictReader(f))
    assert len(cm_rows) == 300
    bkt_counts = Counter(r["brightness_bucket"] for r in cm_rows)
    assert bkt_counts == {"dark": 100, "mid": 100, "bright": 100}, (
        f"Bad brightness buckets: {bkt_counts}"
    )
    return cls_counts, pref_counts, bkt_counts


def check_core(root: Path, src: Path, allow_cache: bool) -> dict:
    """Check files, labels, geometry, split isolation, calibration."""
    assert root.exists(), f"Missing dataset root: {root}"
    if not allow_cache:
        caches = list(root.rglob("*.cache"))
        assert not caches, f"Cache files present before swap: {caches}"
    check_data_yaml(root)

    stems_by_split: dict[str, set[str]] = {}
    img_wh_by_split: dict[str, dict[str, tuple[int, int]]] = {}
    for sp in SPLITS:
        stems_by_split[sp], img_wh_by_split[sp] = check_split(root, src, sp)

    assert not (stems_by_split["train"] & stems_by_split["valid"]), (
        "train/valid overlap"
    )
    assert not (stems_by_split["train"] & stems_by_split["test"]), (
        "train/test overlap"
    )
    assert not (stems_by_split["valid"] & stems_by_split["test"]), (
        "valid/test overlap"
    )

    cls_counts, pref_counts, bkt_counts = check_calib(
        root, img_wh_by_split["train"]
    )
    return {
        "train": len(stems_by_split["train"]),
        "valid": len(stems_by_split["valid"]),
        "test": len(stems_by_split["test"]),
        "calib_cls": dict(sorted(cls_counts.items())),
        "calib_pref": dict(pref_counts),
        "calib_bkt": dict(bkt_counts),
    }


def check_post_swap(root: Path) -> None:
    """Run the checks of the dataset in place.

    Calib paths, Ultralytics rect=True batches, the evaluator at
    (576, 768) and a clean git status.
    """
    calib_lines = [
        line.strip()
        for line in (root / "calib_576x768" / "calib.txt")
        .read_text()
        .splitlines()
        if line.strip()
    ]
    for line in calib_lines:
        p = Path(line)
        assert p.exists(), f"Missing calib target path: {p}"
        arr = cv2.imread(str(p))
        assert arr is not None, f"Bad calib load: {p}"
        assert arr.shape == (576, 768, 3), f"Bad calib load: {p}"

    from ultralytics.cfg import DEFAULT_CFG, get_cfg
    from ultralytics.data.build import build_dataloader, build_yolo_dataset

    cfg = get_cfg(
        DEFAULT_CFG,
        {
            "imgsz": 768,
            "rect": True,
            "task": "detect",
            "mode": "train",
            "mosaic": 0.0,
        },
    )
    ds = build_yolo_dataset(
        cfg,
        img_path=str(root / "train" / "images"),
        batch=8,
        data={"names": dict(enumerate(NAMES))},
        mode="train",
        rect=True,
        stride=32,
    )
    unique_shapes = np.unique(ds.batch_shapes, axis=0).tolist()
    assert unique_shapes == [[576, 768]], (
        f"Unexpected rect=True batch_shapes: {unique_shapes}"
    )
    assert bool(np.all(ds.batch_shapes == ds.batch_shapes[0])), (
        "batch_shapes not uniform; shuffle would be disabled"
    )
    dl = build_dataloader(ds, batch=8, workers=0, shuffle=True)
    for idx, batch in enumerate(dl):
        assert tuple(batch["img"].shape) == (8, 3, 576, 768), (
            f"Unexpected batch tensor shape: {batch['img'].shape}"
        )
        if idx >= 2:
            break

    # Check ai.core.dataset + ai.core.evaluator at (576, 768)
    from ai.core import dataset as ai_dataset
    from ai.core import evaluator as ai_eval

    loaded = ai_dataset.load_dataset_yaml("ppe_6class_4x3")
    assert Path(loaded["path"]).resolve() == root.resolve()

    for sp_key in ("val", "test"):
        tag = f"_verify_4x3_{sp_key}"
        ai_eval.EVAL_SETS[tag] = ("ppe_6class_4x3", sp_key)
        try:
            loader, names = ai_eval.build_eval_loader(tag, (576, 768))
            assert names == dict(enumerate(NAMES))
            n_batches = 0
            for b in loader:
                assert tuple(b["img"].shape) == (1, 3, 576, 768), (
                    f"Eval {sp_key} bad shape: {b['img'].shape}"
                )
                n_batches += 1
            print(
                f"  eval_loader {sp_key}: OK "
                f"({n_batches} images at (1, 3, 576, 768))"
            )
        finally:
            ai_eval.EVAL_SETS.pop(tag, None)

    res = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--short"],
        capture_output=True,
        text=True,
        check=True,
    )
    dirty_4x3 = [
        line for line in res.stdout.splitlines() if "ppe_6class_4x3" in line
    ]
    assert not dirty_4x3, f"Git status dirty for ppe_6class_4x3: {dirty_4x3}"
    print(
        "  post_swap checks: PASS (Ultralytics [[576, 768]] + "
        "shuffle=True, calib 300/300, eval val+test, git clean)"
    )


def main() -> None:
    """Run the checks of --mode on --root."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument(
        "--mode", choices=["pre-swap", "post-swap"], required=True
    )
    args = parser.parse_args()

    root = args.root.resolve()
    src = args.src.resolve()
    info = check_core(root, src, allow_cache=(args.mode == "post-swap"))
    print(f"CORE_CHECKS_OK ({args.mode}): {info}")
    if args.mode == "post-swap":
        check_post_swap(root)


if __name__ == "__main__":
    main()
