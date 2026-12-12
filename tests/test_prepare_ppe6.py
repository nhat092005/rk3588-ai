"""Tests for scripts.data.prepare_ppe6 on a tiny fake dataset."""

import hashlib
import json
import random
from pathlib import Path

import pytest
from PIL import Image
from scripts.data import prepare_ppe6 as prep


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def root(tmp_path):
    entries = []
    for i, split in enumerate(prep.SPLITS):
        (tmp_path / split / "images").mkdir(parents=True)
        (tmp_path / split / "labels").mkdir()
        image, label = f"img{i}".encode(), f"0 0.5 0.5 0.1 0.1 {i}".encode()
        (tmp_path / split / "images" / f"a{i}.jpg").write_bytes(image)
        (tmp_path / split / "labels" / f"a{i}.txt").write_bytes(label)
        (tmp_path / split / "labels.cache").write_bytes(b"x")
        entries.append(
            {
                "image": f"{split}/images/a{i}.jpg",
                "label": f"{split}/labels/a{i}.txt",
                "image_sha256": _sha(image),
                "label_sha256": _sha(label),
            }
        )
    (tmp_path / prep.REPORT).write_text(
        json.dumps({"original_paths": entries})
    )
    return tmp_path


def test_import_then_build_keeps_split_and_bytes(root):
    prep.import_layout(root)
    prep.build(root)
    prep.verify(root)
    for i, split in enumerate(prep.SPLITS):
        link = root / split / "images" / f"a{i}.jpg"
        assert link.is_symlink()
        assert not link.readlink().is_absolute()
        assert link.read_bytes() == f"img{i}".encode()
        assert (root / split / "labels" / f"a{i}.txt").is_file()
    assert not (root / "train" / "labels.cache").exists()


def test_build_is_idempotent(root):
    prep.import_layout(root)
    prep.build(root)
    prep.build(root)
    assert len(list((root / "valid" / "images").iterdir())) == 1


def test_import_refuses_changed_file(root):
    (root / "train" / "images" / "a0.jpg").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        prep.import_layout(root)
    assert not (root / "raw").exists()


def test_build_refuses_real_file(root):
    prep.import_layout(root)
    (root / "test" / "images").mkdir(exist_ok=True)
    (root / "test" / "images" / "real.jpg").write_bytes(b"x")
    with pytest.raises(FileExistsError):
        prep.build(root)


def test_verify_detects_corruption(root):
    prep.import_layout(root)
    (root / "raw" / "images" / "a1.jpg").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        prep.verify(root)


def _noise(path, seed):
    rng = random.Random(seed)
    Image.frombytes("L", (32, 32), rng.randbytes(1024)).save(path)


def _batch(tmp_path, numbers, classes="a\nb\n", name="batch"):
    batch = tmp_path / name
    (batch / "images").mkdir(parents=True)
    (batch / "labels").mkdir()
    (batch / "classes.txt").write_text(classes)
    for n in numbers:
        _noise(batch / "images" / f"IMG_{n}.JPG", n)
        (batch / "labels" / f"IMG_{n}.txt").write_text("1 0.5 0.5 0.2 0.2\n")
    return batch


@pytest.fixture
def imported(root):
    for i, split in enumerate(prep.SPLITS):  # real images for dHash
        _noise(root / split / "images" / f"a{i}.jpg", 1000 + i)
    entries = json.loads((root / prep.REPORT).read_text())
    for e in entries["original_paths"]:
        path = root / e["image"]
        e["image_sha256"] = _sha(path.read_bytes())
    (root / prep.REPORT).write_text(json.dumps(entries))
    (root / "classes.txt").write_text("a\nb\n")
    prep.import_layout(root)
    return root


def test_add_keeps_old_rows_and_names_continue(imported):
    before = prep.read_manifest(imported)
    prep.add_batch(imported, _batch(imported, [10, 11, 50, 90]), "ne")
    prep.build(imported)
    prep.verify(imported)
    after = prep.read_manifest(imported)
    assert {k: after[k] for k in before} == before
    assert sorted(set(after) - set(before)) == [
        f"ne_0000{i}.jpg" for i in range(1, 5)
    ]
    assert all(
        (imported / "raw" / "labels" / f"ne_0000{i}.txt").is_file()
        for i in range(1, 5)
    )
    prep.add_batch(imported, _batch(imported, [200], name="b2"), "ne")
    assert "ne_00005.jpg" in prep.read_manifest(imported)


def test_add_dry_run_writes_nothing(imported):
    before = (imported / "raw" / "manifest.csv").read_text()
    plan = prep.add_batch(imported, _batch(imported, [1, 2]), "ne", True)
    assert len(plan) == 2
    assert (imported / "raw" / "manifest.csv").read_text() == before
    assert len(list((imported / "raw" / "images").iterdir())) == 3


def test_add_keeps_cluster_in_one_split():
    paths = [  # 40 scenes of 3 frames each, scenes 100 apart
        Path(f"IMG_{s * 100 + k}.JPG") for s in range(40) for k in (0, 2, 4)
    ]
    clusters = prep.clusters_of(paths)
    assert len(clusters) == 40
    assert all(len(c) == 3 for c in clusters)
    out = prep.assign_splits(clusters)
    for c in clusters:
        assert len({out[p] for p in c}) == 1
    counts = {s: list(out.values()).count(s) for s in prep.SPLITS}
    assert counts["valid"] > 0
    assert counts["test"] > 0
    assert out == prep.assign_splits(prep.clusters_of(paths))


def test_add_stops_on_exact_duplicate(imported):
    batch = _batch(imported, [1])
    (batch / "images" / "IMG_1.JPG").write_bytes(
        (imported / "raw" / "images" / "a0.jpg").read_bytes()
    )
    with pytest.raises(ValueError, match="same bytes"):
        prep.add_batch(imported, batch, "ne")


def test_add_stops_on_near_duplicate(imported):
    batch = _batch(imported, [1])
    im = Image.open(imported / "raw" / "images" / "a0.jpg")
    im.point(lambda v: min(v + 1, 255)).save(batch / "images" / "IMG_1.JPG")
    with pytest.raises(ValueError, match="near duplicate"):
        prep.add_batch(imported, batch, "ne")
    assert len(list((imported / "raw" / "images").iterdir())) == 3


def test_add_rejects_bad_label_and_classes(imported):
    batch = _batch(imported, [1])
    (batch / "labels" / "IMG_1.txt").write_text("5 0.5 0.5 0.2 0.2\n")
    with pytest.raises(ValueError, match="bad row"):
        prep.add_batch(imported, batch, "ne")
    with pytest.raises(ValueError, match=r"classes\.txt"):
        prep.add_batch(
            imported, _batch(imported, [2], "a\nc\n", "other"), "ne"
        )


def test_clusters_split_by_source_prefix():
    paths = [Path("hd10.jpg"), Path("hpdr12.jpg"), Path("hd13.jpg")]
    clusters = prep.clusters_of(paths)
    assert sorted(sorted(p.name for p in c) for c in clusters) == [
        ["hd10.jpg", "hd13.jpg"],
        ["hpdr12.jpg"],
    ]


def test_assign_counts_existing_images():
    paths = [Path(f"IMG_{s * 100}.JPG") for s in range(14)]  # 14 scenes
    out = prep.assign_splits(
        prep.clusters_of(paths), {"train": 70, "valid": 8, "test": 8}
    )  # 86 + 14 = 100 images, so 80 / 10 / 10
    counts = {s: list(out.values()).count(s) for s in prep.SPLITS}
    assert counts == {"train": 10, "valid": 2, "test": 2}
