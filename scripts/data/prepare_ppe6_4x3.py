"""Build the strict 4:3 dataset data/ppe_6class_4x3 from ppe_6class.

Writes clean60_10 strict 4:3 crops (H*4 <= W*3, even dimensions) and a
300-image INT8 calibration set without gray padding (calib_576x768)
into a staging directory. The swap into place is done by hand after
verify_ppe6_4x3 --mode pre-swap, see data/ppe_6class_4x3/DATA_CARD.md.

Run from the ai repo root:
    ../.venv/bin/python -m scripts.data.prepare_ppe6_4x3
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import random
import shutil
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from ai.paths import DATA_DIR

DEFAULT_SRC = DATA_DIR / "ppe_6class"
DEFAULT_DST = DATA_DIR / "ppe_6class_4x3"
DEFAULT_STAGING = DATA_DIR / ".ppe_6class_4x3_staging"

NAMES = ["Helmet", "NoHelmet", "NoVest", "Vest", "RegularHat", "Person"]
SPLITS = ("train", "valid", "test")
MIN_SIDE_PX = 2.0
IN_FRAC = 0.60
OUT_FRAC = 0.10
STRICT_IN_FRAC = 0.98
STRICT_OUT_FRAC = 0.02
CALIB_MIN_W = 480
CALIB_MIN_H = 360
CALIB_TARGET_W = 768
CALIB_TARGET_H = 576
CALIB_COUNT = 300
CALIB_PER_BUCKET = 100
BUCKET_NAMES = ("dark", "mid", "bright")


def crop_dims_strict_4x3(width: int, height: int) -> tuple[int, int]:
    """Return even (cw, ch) with H/W in [0.7084, 0.75], ch*4 <= cw*3."""
    if height * 4 > width * 3:
        cw = width - (width % 2)
        ch = (cw * 3) // 4
        ch -= ch % 2
        while ch * 4 > cw * 3:
            ch -= 2
    else:
        ch = height - (height % 2)
        cw = math.ceil(ch * 4 / 3)
        if cw % 2 == 1:
            cw += 1
        if cw > width:
            cw = width - (width % 2)
            ch = (cw * 3) // 4
            ch -= ch % 2
    msg = f"Invalid crop dims ({cw}, {ch}) for ({width}, {height})"
    assert 0 < cw <= width, msg
    assert 0 < ch <= height, msg
    assert cw % 2 == 0, msg
    assert ch % 2 == 0, msg
    assert ch * 4 <= cw * 3, msg
    assert (ch / cw) >= 0.7084, msg
    return cw, ch


def read_yolo_labels(
    label_path: Path,
) -> list[tuple[int, float, float, float, float]]:
    """Read normalized YOLO boxes (cls, cx, cy, w, h)."""
    if not label_path.exists():
        return []
    rows = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 5:
            rows.append((int(parts[0]), *map(float, parts[1:5])))
    return rows


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clamp01(val: float) -> float:
    """Clamp val to [0, 1]."""
    return min(1.0, max(0.0, val))


def format_yolo_lines(
    boxes: list[tuple[int, float, float, float, float]], cw: int, ch: int
) -> str:
    """Convert pixel xyxy boxes in (cw, ch) to normalized YOLO lines."""
    lines = []
    for cls_id, bx1, by1, bx2, by2 in boxes:
        cx = clamp01(((bx1 + bx2) * 0.5) / cw)
        cy = clamp01(((by1 + by2) * 0.5) / ch)
        nw = clamp01((bx2 - bx1) / cw)
        nh = clamp01((by2 - by1) / ch)
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")
    return "".join(lines)


def find_best_window(
    boxes_px: np.ndarray, width: int, height: int, cw: int, ch: int
) -> (
    tuple[int, int, list[tuple[int, float, float, float, float]], int, bool]
    | None
):
    """Search every 1-px crop window for the best one.

    Return (x0, y0, kept_boxes, n_clipped, strict98_ok), or None when no
    window keeps a box without cutting another.
    """
    if len(boxes_px) == 0:
        return None

    xs = np.arange(0, width - cw + 1, dtype=np.float64)
    ys = np.arange(0, height - ch + 1, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    x0s = gx.ravel()[:, None]
    y0s = gy.ravel()[:, None]

    cls_arr = boxes_px[:, 0].astype(np.int64)
    x1 = boxes_px[:, 1][None, :]
    y1 = boxes_px[:, 2][None, :]
    x2 = boxes_px[:, 3][None, :]
    y2 = boxes_px[:, 4][None, :]

    nx1 = np.maximum(x1, x0s)
    ny1 = np.maximum(y1, y0s)
    nx2 = np.minimum(x2, x0s + cw)
    ny2 = np.minimum(y2, y0s + ch)

    ix = np.maximum(0.0, nx2 - nx1)
    iy = np.maximum(0.0, ny2 - ny1)
    area = np.maximum((x2 - x1) * (y2 - y1), 1e-9)
    frac = (ix * iy) / area

    keep_mask = (frac >= IN_FRAC) & (ix >= MIN_SIDE_PX) & (iy >= MIN_SIDE_PX)
    bad_mask = np.any((frac > OUT_FRAC) & (frac < IN_FRAC), axis=1)
    kept_counts = np.sum(keep_mask, axis=1)

    valid_idx = np.flatnonzero((~bad_mask) & (kept_counts >= 1))
    if len(valid_idx) == 0:
        return None

    km = keep_mask[valid_idx]
    fr = frac[valid_idx]
    n_kept = kept_counts[valid_idx]
    n_nohelmet = np.sum(km & (cls_arr[None, :] == 1), axis=1)
    n_clipped = np.sum(km & (fr < STRICT_IN_FRAC), axis=1)
    centre = np.abs(x0s[valid_idx, 0] - (width - cw) * 0.5) + np.abs(
        y0s[valid_idx, 0] - (height - ch) * 0.5
    )

    order = np.lexsort((centre, n_clipped, -n_nohelmet, -n_kept))
    best_i = int(valid_idx[order[0]])
    best_x0 = int(x0s[best_i, 0])
    best_y0 = int(y0s[best_i, 0])

    kept: list[tuple[int, float, float, float, float]] = []
    strict98_ok = True
    clipped_count = 0
    for j in range(len(boxes_px)):
        f = float(frac[best_i, j])
        if (
            f >= IN_FRAC
            and float(ix[best_i, j]) >= MIN_SIDE_PX
            and float(iy[best_i, j]) >= MIN_SIDE_PX
        ):
            kept.append(
                (
                    int(cls_arr[j]),
                    float(nx1[best_i, j] - best_x0),
                    float(ny1[best_i, j] - best_y0),
                    float(nx2[best_i, j] - best_x0),
                    float(ny2[best_i, j] - best_y0),
                )
            )
            if f < STRICT_IN_FRAC:
                clipped_count += 1
                strict98_ok = False
        elif f > STRICT_OUT_FRAC:
            strict98_ok = False

    return best_x0, best_y0, kept, clipped_count, strict98_ok


def new_split_stats() -> dict:
    """Return the empty statistics of one split."""
    return {
        "src_imgs": 0,
        "kept_imgs": 0,
        "exact_copy": 0,
        "cropped": 0,
        "skipped": 0,
        "strict98_ok": 0,
        "src_boxes": Counter(),
        "kept_boxes": Counter(),
        "skip_by_prefix": Counter(),
        "ar_min": 9.0,
        "ar_max": 0.0,
        "clipped_boxes": 0,
    }


def skipped_row(split: str, stem: str, prefix: str, src: tuple) -> dict:
    """Return the manifest row of an image left out of the dataset.

    src is (width, height, number of source boxes).
    """
    width, height, n_src = src
    return {
        "split": split,
        "stem": stem,
        "filename": "",
        "source_prefix": prefix,
        "action": "skipped",
        "src_w": width,
        "src_h": height,
        "x0": 0,
        "y0": 0,
        "crop_w": 0,
        "crop_h": 0,
        "n_boxes_src": n_src,
        "n_boxes_kept": 0,
        "n_clipped": 0,
        "strict98_ok": False,
        "sha256": "",
    }


def to_pixel_boxes(
    raw_labels: list[tuple[int, float, float, float, float]],
    width: int,
    height: int,
) -> list[tuple[int, float, float, float, float]]:
    """Return pixel xyxy boxes with both sides >= MIN_SIDE_PX."""
    boxes_all = [
        (
            c,
            (x - bw * 0.5) * width,
            (y - bh * 0.5) * height,
            (x + bw * 0.5) * width,
            (y + bh * 0.5) * height,
        )
        for c, x, y, bw, bh in raw_labels
    ]
    return [
        b
        for b in boxes_all
        if (b[3] - b[1]) >= MIN_SIDE_PX and (b[4] - b[2]) >= MIN_SIDE_PX
    ]


def write_crop(
    ip: Path, out_img: Path, window: tuple[int, int, int, int], size: tuple
) -> None:
    """Write the (x0, y0, cw, ch) window of image ip as PNG."""
    x0, y0, cw, ch = window
    width, height = size
    bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
    assert bgr is not None, f"Cannot read {ip}"
    assert bgr.shape[:2] == (height, width), (
        f"Image size mismatch for {ip}: PIL={(width, height)}, cv2={bgr.shape}"
    )
    crop_bgr = bgr[y0 : y0 + ch, x0 : x0 + cw]
    assert cv2.imwrite(str(out_img), crop_bgr), f"Failed writing {out_img}"


def add_kept_stats(
    sp_stats: dict, ratio: float, action: str, kept: list, n_clipped: int
) -> None:
    """Count one kept image in the split statistics."""
    sp_stats["ar_min"] = min(sp_stats["ar_min"], ratio)
    sp_stats["ar_max"] = max(sp_stats["ar_max"], ratio)
    sp_stats["kept_imgs"] += 1
    sp_stats[action] += 1
    sp_stats["clipped_boxes"] += n_clipped
    for c, *_ in kept:
        sp_stats["kept_boxes"][c] += 1


def process_image(
    ip: Path, split: str, src: Path, staging: Path, sp_stats: dict
) -> dict:
    """Copy or crop one source image into staging; return its row."""
    img_out_dir = staging / split / "images"
    lbl_out_dir = staging / split / "labels"
    sp_stats["src_imgs"] += 1
    with Image.open(ip) as im:
        width, height = im.size
    stem = ip.stem
    prefix = stem.split("_")[0]
    raw_labels = read_yolo_labels(src / split / "labels" / f"{stem}.txt")
    for c, *_ in raw_labels:
        sp_stats["src_boxes"][c] += 1

    boxes_prefilt = to_pixel_boxes(raw_labels, width, height)
    cw, ch = crop_dims_strict_4x3(width, height)
    exact = cw == width and ch == height

    if not boxes_prefilt:
        res = None
    elif exact:
        res = 0, 0, boxes_prefilt, 0, True
    else:
        res = find_best_window(
            np.asarray(boxes_prefilt, dtype=np.float64),
            width,
            height,
            cw,
            ch,
        )
    if res is None:
        sp_stats["skipped"] += 1
        sp_stats["skip_by_prefix"][prefix] += 1
        return skipped_row(
            split, stem, prefix, (width, height, len(raw_labels))
        )

    x0, y0, kept, n_clipped, strict98 = res
    out_lbl = lbl_out_dir / f"{stem}.txt"
    if exact:
        out_img = img_out_dir / ip.name
        shutil.copy2(ip, out_img)
        action = "exact_copy"
    else:
        out_img = img_out_dir / f"{stem}.png"
        write_crop(ip, out_img, (x0, y0, cw, ch), (width, height))
        action = "cropped"
    out_lbl.write_text(format_yolo_lines(kept, cw, ch))

    add_kept_stats(sp_stats, ch / cw, action, kept, n_clipped)
    if strict98:
        sp_stats["strict98_ok"] += 1

    return {
        "split": split,
        "stem": stem,
        "filename": out_img.name,
        "source_prefix": prefix,
        "action": action,
        "src_w": width,
        "src_h": height,
        "x0": x0,
        "y0": y0,
        "crop_w": cw,
        "crop_h": ch,
        "n_boxes_src": len(raw_labels),
        "n_boxes_kept": len(kept),
        "n_clipped": n_clipped,
        "strict98_ok": strict98,
        "sha256": file_sha256(out_img),
    }


def build_splits(src: Path, staging: Path) -> tuple[list[dict], dict]:
    """Write train, valid and test into staging.

    Return the manifest rows and the statistics of each split.
    """
    manifest_rows: list[dict] = []
    stats: dict[str, dict] = {}
    for split in SPLITS:
        (staging / split / "images").mkdir(parents=True, exist_ok=True)
        (staging / split / "labels").mkdir(parents=True, exist_ok=True)
        sp_stats = new_split_stats()
        manifest_rows.extend(
            process_image(ip, split, src, staging, sp_stats)
            for ip in sorted((src / split / "images").glob("*.*"))
        )
        stats[split] = sp_stats
    return manifest_rows, stats


def pick_calib_candidate(
    pool: list[dict],
    selected_stems: set[str],
    bucket_counts: list[int],
    rng: random.Random,
    filter_fn: Callable[[dict], bool],
) -> dict | None:
    """Pick one unselected candidate that satisfies filter_fn.

    Prefer the least-filled brightness bucket under CALIB_PER_BUCKET.
    """
    candidates = [
        item
        for item in pool
        if item["stem"] not in selected_stems and filter_fn(item)
    ]
    if not candidates:
        return None
    avail_buckets = {item["bucket"] for item in candidates}
    under_cap = [
        b for b in avail_buckets if bucket_counts[b] < CALIB_PER_BUCKET
    ]
    bucket_pool = under_cap or list(avail_buckets)
    target_bucket = min(bucket_pool, key=lambda b: (bucket_counts[b], b))
    bucket_cands = [
        item for item in candidates if item["bucket"] == target_bucket
    ]
    return rng.choice(bucket_cands)


def calib_pool(
    staging: Path, manifest_rows: list[dict]
) -> tuple[list[dict], float, float]:
    """Return the eligible train images with a brightness bucket.

    Also return the luma tertile cutoffs q33 and q67.
    """
    train_dir = staging / "train"
    eligible: list[dict] = []

    for row in manifest_rows:
        if row["split"] != "train" or row["action"] == "skipped":
            continue
        cw, ch = int(row["crop_w"]), int(row["crop_h"])
        if cw < CALIB_MIN_W or ch < CALIB_MIN_H:
            continue
        img_path = train_dir / "images" / row["filename"]
        lbl_path = train_dir / "labels" / f"{row['stem']}.txt"
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        assert bgr is not None, f"Cannot read {img_path}"
        b_ch, g_ch, r_ch = cv2.split(bgr)
        luma = float((0.299 * r_ch + 0.587 * g_ch + 0.114 * b_ch).mean())
        classes = {
            int(line.split()[0])
            for line in lbl_path.read_text().splitlines()
            if len(line.split()) >= 5
        }
        eligible.append(
            {
                "stem": row["stem"],
                "img_path": img_path,
                "prefix": row["source_prefix"],
                "crop_w": cw,
                "crop_h": ch,
                "luma": luma,
                "classes": classes,
            }
        )

    lumas = np.array([item["luma"] for item in eligible], dtype=np.float64)
    q33, q67 = np.percentile(lumas, [100.0 / 3.0, 200.0 / 3.0])
    for item in eligible:
        if item["luma"] <= q33:
            item["bucket"] = 0
        elif item["luma"] <= q67:
            item["bucket"] = 1
        else:
            item["bucket"] = 2

    eligible.sort(key=lambda x: x["stem"])
    return eligible, q33, q67


def select_calib(
    eligible: list[dict], seed: int
) -> tuple[list[dict], list[int], Counter, Counter]:
    """Pick CALIB_COUNT images: prefix floors, class floors, buckets.

    Return the selection, bucket counts, images per class and per
    source prefix.
    """
    rng = random.Random(seed)
    selected: list[dict] = []
    selected_stems: set[str] = set()
    bucket_counts = [0, 0, 0]
    cls_img_counts = Counter()
    prefix_counts = Counter()

    def add_item(item: dict) -> None:
        selected.append(item)
        selected_stems.add(item["stem"])
        bucket_counts[item["bucket"]] += 1
        prefix_counts[item["prefix"]] += 1
        for c in item["classes"]:
            cls_img_counts[c] += 1

    # Step A: source floors matching the dataset (ne >= 15, b02 >= 30)
    for pref, floor_n in (("ne", 15), ("b02", 30)):
        while prefix_counts[pref] < floor_n:
            chosen = pick_calib_candidate(
                eligible,
                selected_stems,
                bucket_counts,
                rng,
                lambda x, p=pref: x["prefix"] == p,
            )
            assert chosen is not None, (
                f"Insufficient eligible images for prefix {pref}"
            )
            add_item(chosen)

    # Step B: class floors (>= 30 images per class, rarest first)
    eligible_cls_freq = Counter()
    for item in eligible:
        for c in item["classes"]:
            eligible_cls_freq[c] += 1
    for c in sorted(range(len(NAMES)), key=lambda cid: eligible_cls_freq[cid]):
        while cls_img_counts[c] < 30:
            chosen = pick_calib_candidate(
                eligible,
                selected_stems,
                bucket_counts,
                rng,
                lambda x, cid=c: cid in x["classes"] and x["prefix"] == "hc",
            )
            if chosen is None:
                chosen = pick_calib_candidate(
                    eligible,
                    selected_stems,
                    bucket_counts,
                    rng,
                    lambda x, cid=c: cid in x["classes"],
                )
            assert chosen is not None, (
                f"Insufficient eligible images for class {c}"
            )
            add_item(chosen)

    # Step C: Fill exact 100 / 100 / 100 brightness buckets from hc
    for b in (0, 1, 2):
        while bucket_counts[b] < CALIB_PER_BUCKET:
            chosen = pick_calib_candidate(
                eligible,
                selected_stems,
                bucket_counts,
                rng,
                lambda x, bkt=b: x["bucket"] == bkt and x["prefix"] == "hc",
            )
            if chosen is None:
                chosen = pick_calib_candidate(
                    eligible,
                    selected_stems,
                    bucket_counts,
                    rng,
                    lambda x, bkt=b: x["bucket"] == bkt,
                )
            assert chosen is not None, (
                f"Insufficient eligible images for bucket {b}"
            )
            add_item(chosen)

    assert len(selected) == CALIB_COUNT, (
        f"Expected 300 calib images, got {len(selected)}"
    )
    assert bucket_counts == [100, 100, 100], (
        f"Unexpected bucket counts: {bucket_counts}"
    )
    return selected, bucket_counts, cls_img_counts, prefix_counts


def write_calib(staging: Path, dst: Path, selected: list[dict]) -> Counter:
    """Write the 768x576 PNGs, calib.txt and manifest.csv.

    Return the count of each resize interpolation.
    """
    calib_dir = staging / "calib_576x768"
    calib_img_dir = calib_dir / "images"
    calib_img_dir.mkdir(parents=True, exist_ok=True)

    selected.sort(key=lambda x: x["stem"])
    calib_lines = []
    calib_rows = []
    interp_counts = Counter()
    final_img_dir = dst.resolve() / "calib_576x768" / "images"

    for item in selected:
        bgr = cv2.imread(str(item["img_path"]), cv2.IMREAD_COLOR)
        assert bgr is not None
        if item["crop_w"] > CALIB_TARGET_W or item["crop_h"] > CALIB_TARGET_H:
            interp_flag = cv2.INTER_AREA
            interp_name = "INTER_AREA"
        else:
            interp_flag = cv2.INTER_LINEAR
            interp_name = "INTER_LINEAR"
        interp_counts[interp_name] += 1

        resized = cv2.resize(
            bgr, (CALIB_TARGET_W, CALIB_TARGET_H), interpolation=interp_flag
        )
        out_name = f"{item['stem']}.png"
        assert cv2.imwrite(str(calib_img_dir / out_name), resized), (
            f"Failed writing calib {out_name}"
        )

        calib_lines.append(f"{final_img_dir / out_name}\n")
        calib_rows.append(
            {
                "stem": item["stem"],
                "source_prefix": item["prefix"],
                "crop_w": item["crop_w"],
                "crop_h": item["crop_h"],
                "luma_y": round(item["luma"], 3),
                "brightness_bucket": BUCKET_NAMES[item["bucket"]],
                "classes": ",".join(str(c) for c in sorted(item["classes"])),
                "interp": interp_name,
            }
        )

    (calib_dir / "calib.txt").write_text("".join(calib_lines))
    with (calib_dir / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "stem",
                "source_prefix",
                "crop_w",
                "crop_h",
                "luma_y",
                "brightness_bucket",
                "classes",
                "interp",
            ],
        )
        writer.writeheader()
        writer.writerows(calib_rows)
    return interp_counts


def build_calib(
    staging: Path, dst: Path, manifest_rows: list[dict], seed: int
) -> dict:
    """Write the 300-image 768x576 calibration set from clean train.

    Return the statistics written to summary.md.
    """
    eligible, q33, q67 = calib_pool(staging, manifest_rows)
    selected, bucket_counts, cls_img_counts, prefix_counts = select_calib(
        eligible, seed
    )
    interp_counts = write_calib(staging, dst, selected)
    return {
        "eligible_pool": len(eligible),
        "q33": float(q33),
        "q67": float(q67),
        "prefix_counts": dict(prefix_counts),
        "cls_img_counts": {
            NAMES[c]: cls_img_counts[c] for c in range(len(NAMES))
        },
        "bucket_counts": {BUCKET_NAMES[i]: bucket_counts[i] for i in range(3)},
        "interp_counts": dict(interp_counts),
    }


def write_summary(
    staging: Path, stats: dict, calib_stats: dict, seed: int
) -> None:
    """Write summary.md of the build into staging."""
    lines = [
        "# ppe_6class_4x3 Summary",
        "",
        f"Built deterministically (`seed={seed}`) from "
        "`ai/data/ppe_6class/` using unified `clean60_10` strict `4:3` "
        "cropping (`H*4 <= W*3`, even sides, min box side `>= 2.0 px`).",
        "",
        "## 1. Split Overview",
        "",
        "| Split | Source imgs | Kept imgs | Exact copy | Cropped | Skipped "
        "| Strict98 ok | H/W range | Boxes kept / src "
        "| NoHelmet kept / src | Clipped boxes |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for sp in SPLITS:
        s = stats[sp]
        sb = sum(s["src_boxes"].values())
        kb = sum(s["kept_boxes"].values())
        nh_s = s["src_boxes"][1]
        nh_k = s["kept_boxes"][1]
        kept_pct = 100 * s["kept_imgs"] / s["src_imgs"]
        lines.append(
            f"| {sp} | {s['src_imgs']} | {s['kept_imgs']} ({kept_pct:.1f}%) "
            f"| {s['exact_copy']} | {s['cropped']} | {s['skipped']} "
            f"| {s['strict98_ok']} "
            f"| [{s['ar_min']:.4f}, {s['ar_max']:.4f}] "
            f"| {kb} / {sb} ({100 * kb / sb:.1f}%) "
            f"| {nh_k} / {nh_s} ({100 * nh_k / nh_s:.1f}%) "
            f"| {s['clipped_boxes']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Boxes Per Class (Kept / Source)",
            "",
            "| Split | Helmet | NoHelmet | NoVest | Vest | RegularHat "
            "| Person |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for sp in SPLITS:
        s = stats[sp]
        cells = [
            f"{s['kept_boxes'][c]} / {s['src_boxes'][c]}"
            for c in range(len(NAMES))
        ]
        lines.append(f"| {sp} | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## 3. Calibration Set (`calib_576x768`, 300 images from "
            "`train`, `crop >= 480x360`)",
            "",
            f"- Eligible `train` pool: `{calib_stats['eligible_pool']}` "
            "images",
            "- Brightness tertile cutoffs (Rec.601 luma Y): "
            f"`q33 = {calib_stats['q33']:.2f}`, "
            f"`q67 = {calib_stats['q67']:.2f}`",
            f"- Brightness buckets: {calib_stats['bucket_counts']}",
            f"- Source prefix counts: {calib_stats['prefix_counts']}",
            f"- Class image coverage: {calib_stats['cls_img_counts']}",
            "- Direct resize `768x576` interpolation (`0%` gray-114 pad): "
            f"{calib_stats['interp_counts']}",
            "",
        ]
    )
    (staging / "summary.md").write_text("\n".join(lines))


def main() -> None:
    """Build the dataset into the staging directory."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST)
    parser.add_argument("--staging", type=Path, default=DEFAULT_STAGING)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    src = args.src.resolve()
    dst = args.dst.resolve()
    staging = args.staging.resolve()
    backup = dst.parent / ".ppe_6class_4x3_old"

    if backup.exists():
        raise SystemExit(
            f"ERROR: Backup directory already exists: {backup}. "
            "Resolve/recover before running."
        )
    if not src.exists():
        raise SystemExit(f"ERROR: Source dataset not found: {src}")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    manifest_rows, stats = build_splits(src, staging)

    with (staging / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split",
                "stem",
                "filename",
                "source_prefix",
                "action",
                "src_w",
                "src_h",
                "x0",
                "y0",
                "crop_w",
                "crop_h",
                "n_boxes_src",
                "n_boxes_kept",
                "n_clipped",
                "strict98_ok",
                "sha256",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    data_yaml = {
        "nc": 6,
        "names": NAMES,
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
    }
    (staging / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False)
    )

    calib_stats = build_calib(staging, dst, manifest_rows, args.seed)
    write_summary(staging, stats, calib_stats, args.seed)

    print("BUILD_STAGING_OK:", staging)
    for sp in SPLITS:
        s = stats[sp]
        nh_pct = 100.0 * s["kept_boxes"][1] / s["src_boxes"][1]
        print(
            f"  {sp:5s}: kept={s['kept_imgs']}/{s['src_imgs']} "
            f"(copy={s['exact_copy']}, crop={s['cropped']}, "
            f"skip={s['skipped']}), "
            f"NoHelmet={s['kept_boxes'][1]}/{s['src_boxes'][1]} "
            f"({nh_pct:.1f}%), "
            f"ar=[{s['ar_min']:.4f}, {s['ar_max']:.4f}]"
        )
    print(
        "  calib:",
        calib_stats["bucket_counts"],
        calib_stats["prefix_counts"],
        calib_stats["cls_img_counts"],
    )


if __name__ == "__main__":
    main()
