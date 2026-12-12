"""Build the split folders of ppe_6class from raw/.

raw/images and raw/labels hold every file once. raw/manifest.csv
(name, split, sha256 of the image) is the frozen split record.
train/, valid/ and test/ hold relative symlinks into raw/ and are
rebuilt by `build`. Both are git-ignored; only DATA_CARD.md is
tracked.

Commands, run from the rk3588-ai root:
    ../.venv/bin/python -m scripts.data.prepare_ppe6 import
        one time: move the real files of the old layout (train/
        valid/ test/) into raw/ and write the manifest, after
        checking every SHA-256 against DATASET_EXPORT_REPORT.json,
        then build and verify
    ../.venv/bin/python -m scripts.data.prepare_ppe6 build
        rebuild the symlinks of train/ valid/ test/ from the manifest
    ../.venv/bin/python -m scripts.data.prepare_ppe6 verify
        check raw/ against the report and the manifest
    ../.venv/bin/python -m scripts.data.prepare_ppe6 add <dir> <prefix>
            [--dry-run]
        add a batch (<dir>/images, <dir>/labels, <dir>/classes.txt)
        to raw/ as <prefix>_00001.jpg, ... Old rows of the manifest
        never change. The batch is split so the whole set ends 8/1/1,
        by cluster of nearby numbers in the file names of one source
        (same scene stays in one split), seed 42. It stops on an
        exact or near duplicate (dHash) of any image in raw/ or in
        the batch.
"""

import csv
import hashlib
import json
import os
import random
import re
import shutil
import sys
from pathlib import Path

from PIL import Image

from ai.paths import DATA_DIR

ROOT = DATA_DIR / "ppe_6class"
SPLITS = ("train", "valid", "test")
REPORT = "DATASET_EXPORT_REPORT.json"
RATIOS = {"train": 0.8, "valid": 0.1, "test": 0.1}
SEED = 42
CLUSTER_GAP = 10  # file numbers this close belong to one scene
NEAR_DUP_BITS = 6  # dHash distance up to this counts as a duplicate
MANIFEST_FIELDS = ["name", "split", "sha256", "source"]


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def report_entries(root: Path) -> list[dict]:
    """Return the per-image entries of the export report."""
    return json.loads((root / REPORT).read_text())["original_paths"]


def read_manifest(root: Path) -> dict[str, str]:
    """Return {image name: split} from raw/manifest.csv."""
    with (root / "raw" / "manifest.csv").open(newline="") as f:
        return {row["name"]: row["split"] for row in csv.DictReader(f)}


def check_old_layout(root: Path, entries: list[dict]) -> None:
    """Check every file of the old layout against the report hashes."""
    for e in entries:
        for key in ("image", "label"):
            path = root / e[key]
            if not path.is_file() or path.is_symlink():
                raise FileNotFoundError(f"{path}: not a real file")
            if sha256(path) != e[f"{key}_sha256"]:
                raise ValueError(f"{path}: SHA-256 differs from the report")


def import_layout(root: Path) -> None:
    """Move the real files of train/ valid/ test/ to raw/ (one time)."""
    raw = root / "raw"
    if raw.exists():
        raise FileExistsError(f"{raw} exists: already imported")
    entries = report_entries(root)
    check_old_layout(root, entries)
    names = [Path(e["image"]).name for e in entries]
    if len(set(names)) != len(names):
        raise ValueError("image names repeat across splits")
    for sub in ("images", "labels"):
        (raw / sub).mkdir(parents=True)
    with (raw / "manifest.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "split", "sha256"])
        for e in entries:
            writer.writerow(
                [
                    Path(e["image"]).name,
                    e["image"].split("/")[0],
                    e["image_sha256"],
                ]
            )
    for e in entries:
        for key, sub in (("image", "images"), ("label", "labels")):
            src = root / e[key]
            src.rename(raw / sub / src.name)
    for split in SPLITS:  # real folders are empty now
        for sub in ("images", "labels"):
            (root / split / sub).rmdir()
        (root / split / "labels.cache").unlink(missing_ok=True)


def build(root: Path) -> None:
    """Rebuild the symlinks of train/ valid/ test/ from the manifest."""
    manifest = read_manifest(root)
    for split in SPLITS:
        for sub in ("images", "labels"):
            d = root / split / sub
            d.mkdir(parents=True, exist_ok=True)
            for p in d.iterdir():
                if not p.is_symlink():
                    raise FileExistsError(f"{p}: real file, not a link")
                p.unlink()
        (root / split / "labels.cache").unlink(missing_ok=True)
    for name, split in manifest.items():
        for sub, file in (
            ("images", name),
            ("labels", f"{Path(name).stem}.txt"),
        ):
            target = root / "raw" / sub / file
            if not target.is_file():
                raise FileNotFoundError(target)
            link = root / split / sub / file
            link.symlink_to(os.path.relpath(target, link.parent))


def dhash(path: Path) -> int:
    """Return the 64-bit difference hash of an image."""
    with Image.open(path) as im:
        px = im.convert("L").resize((9, 8), Image.LANCZOS).tobytes()
    bits = 0
    for r in range(8):
        for c in range(8):
            bits = bits << 1 | (px[r * 9 + c] > px[r * 9 + c + 1])
    return bits


def scene_key(path: Path) -> tuple[str, int]:
    """Return (source prefix, frame number) from a file name."""
    match = re.match(r"(\D*)(\d+)", path.name)
    if not match:
        raise ValueError(f"{path.name}: no number to cluster by")
    return match.group(1), int(match.group(2))


def clusters_of(images: list[Path]) -> list[list[Path]]:
    """Group images of one source with numbers within CLUSTER_GAP."""
    ordered = sorted(images, key=lambda p: (*scene_key(p), p.name))
    clusters = [[ordered[0]]]
    for p in ordered[1:]:
        (prefix, n), (last_prefix, last_n) = (
            scene_key(p),
            scene_key(clusters[-1][-1]),
        )
        if prefix != last_prefix or n - last_n > CLUSTER_GAP:
            clusters.append([])
        clusters[-1].append(p)
    return clusters


def assign_splits(
    clusters: list[list[Path]], existing: dict[str, int] | None = None
) -> dict[Path, str]:
    """Give each cluster to the split furthest below its 8/1/1 target.

    existing = images already in each split; the target is the share of
    the total after the batch, so the split sizes end exact if possible.
    """
    count = dict.fromkeys(SPLITS, 0) | (existing or {})
    n = sum(map(len, clusters))
    target = {s: (sum(count.values()) + n) * RATIOS[s] for s in SPLITS}
    order = clusters[:]
    random.Random(SEED).shuffle(order)
    order.sort(key=len, reverse=True)  # stable: big clusters first
    out = {}
    for cluster in order:
        split = max(SPLITS, key=lambda s: (target[s] - count[s]) / target[s])
        count[split] += len(cluster)
        out.update(dict.fromkeys(cluster, split))
    return out


def read_label_rows(path: Path, n_classes: int) -> list[list[str]]:
    """Read a YOLO label file and check class and box ranges."""
    rows = [x.split() for x in path.read_text().splitlines() if x.strip()]
    if not rows:
        raise ValueError(f"{path}: empty label")
    for row in rows:
        if len(row) != 5 or not 0 <= int(row[0]) < n_classes:
            raise ValueError(f"{path}: bad row {row}")
        x, y, w, h = map(float, row[1:])
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"{path}: box out of range {row}")
    return rows


def batch_images(root: Path, batch: Path) -> list[Path]:
    """Return the batch images after checking classes and labels."""
    classes = (root / "classes.txt").read_text().split()
    if (batch / "classes.txt").read_text().split() != classes:
        raise ValueError("batch classes.txt differs from the dataset")
    images = sorted(p for p in (batch / "images").iterdir() if p.is_file())
    for p in images:
        read_label_rows(batch / "labels" / f"{p.stem}.txt", len(classes))
    if len(images) != len(list((batch / "labels").iterdir())):
        raise ValueError("images and labels differ in count")
    return images


def check_no_duplicates(
    root: Path, images: list[Path], manifest: dict[str, str]
) -> None:
    """Stop on an exact or near (dHash) duplicate in raw/ or batch."""
    with (root / "raw" / "manifest.csv").open(newline="") as f:
        old_sha = {row["sha256"]: row["name"] for row in csv.DictReader(f)}
    for p in images:
        if (name := old_sha.get(sha256(p))) is not None:
            raise ValueError(f"{p.name}: same bytes as {name}")
    hashes = {n: dhash(root / "raw" / "images" / n) for n in manifest}
    hashes |= {str(p): dhash(p) for p in images}
    for p in images:
        for other, h in hashes.items():
            if other != str(p) and (hashes[str(p)] ^ h).bit_count() <= (
                NEAR_DUP_BITS
            ):
                raise ValueError(f"{p.name}: near duplicate of {other}")


def write_batch(
    root: Path, batch: Path, plan: list[tuple[Path, str, str]]
) -> None:
    """Copy the planned files into raw/, append them to the manifest."""
    copied = []
    try:
        for p, name, _ in plan:
            label = batch / "labels" / f"{p.stem}.txt"
            for src, dst in (
                (p, root / "raw" / "images" / name),
                (label, root / "raw" / "labels" / f"{Path(name).stem}.txt"),
            ):
                shutil.copy2(src, dst)
                copied.append(dst)
    except BaseException:
        for dst in copied:
            dst.unlink(missing_ok=True)
        raise
    path = root / "raw" / "manifest.csv"
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    rows += [
        {
            "name": name,
            "split": split,
            "sha256": sha256(root / "raw" / "images" / name),
            "source": f"{batch.name}/{p.name}",
        }
        for p, name, split in plan
    ]
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, MANIFEST_FIELDS, restval="")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def add_batch(
    root: Path, batch: Path, prefix: str, dry_run: bool = False
) -> list[tuple[Path, str, str]]:
    """Add a batch to raw/; return (source image, name, split) rows."""
    images = batch_images(root, batch)
    manifest = read_manifest(root)
    check_no_duplicates(root, images, manifest)
    used = [
        int(m.group(1))
        for n in manifest
        if (m := re.fullmatch(rf"{re.escape(prefix)}_(\d+)\..+", n))
    ]
    first = max(used, default=0) + 1
    existing = dict.fromkeys(SPLITS, 0)
    for split in manifest.values():
        existing[split] += 1
    splits = assign_splits(clusters_of(images), existing)
    plan = []
    ordered = sorted(images, key=lambda q: (*scene_key(q), q.name))
    for i, p in enumerate(ordered):
        name = f"{prefix}_{first + i:05d}{p.suffix.lower()}"
        if name in manifest:
            raise FileExistsError(name)
        plan.append((p, name, splits[p]))
    if dry_run:
        return plan
    write_batch(root, batch, plan)
    return plan


def verify(root: Path) -> None:
    """Check raw/ against the report hashes and the manifest names."""
    manifest = read_manifest(root)
    entries = report_entries(root)
    with (root / "raw" / "manifest.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            path = root / "raw" / "images" / row["name"]
            if sha256(path) != row["sha256"]:
                raise ValueError(f"{path}: SHA-256 differs from the manifest")
    for e in entries:
        for key, sub in (("image", "images"), ("label", "labels")):
            path = root / "raw" / sub / Path(e[key]).name
            if sha256(path) != e[f"{key}_sha256"]:
                raise ValueError(f"{path}: SHA-256 differs from the report")
        name = Path(e["image"]).name
        if manifest.get(name) != e["image"].split("/")[0]:
            raise ValueError(f"{name}: manifest split differs from report")
    images = {p.name for p in (root / "raw" / "images").iterdir()}
    labels = {p.stem for p in (root / "raw" / "labels").iterdir()}
    if images != set(manifest) or labels != {Path(n).stem for n in images}:
        raise ValueError("raw/ files and manifest names differ")


def main(argv: list[str]) -> None:
    """Run one command and print the image count of each split."""
    commands = {"import": import_layout, "build": build, "verify": verify}
    if argv[:1] == ["add"] and len(argv) in (3, 4):
        dry_run = argv[3:] == ["--dry-run"]
        if len(argv) == 4 and not dry_run:
            raise SystemExit(__doc__)
        plan = add_batch(ROOT, Path(argv[1]), argv[2], dry_run)
        counts = {s: sum(1 for *_, sp in plan if sp == s) for s in SPLITS}
        print("batch", counts, "(dry run, nothing written)" * dry_run)
        if dry_run:
            return
        build(ROOT)
        verify(ROOT)
    elif len(argv) == 1 and argv[0] in commands:
        commands[argv[0]](ROOT)
        if argv[0] == "import":  # leave the split folders usable
            build(ROOT)
            verify(ROOT)
    else:
        raise SystemExit(__doc__)
    if argv[0] != "verify":
        for split in SPLITS:
            print(split, len(list((ROOT / split / "images").iterdir())))


if __name__ == "__main__":
    main(sys.argv[1:])
