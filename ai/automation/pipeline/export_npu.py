"""CLI to export a trained run to RKNN FP16/INT8 and plain FP32 ONNX.

Writes runs/<run_id>/weights/rknn_<precision>/ (.rknn + metadata,
git-ignored) and best.onnx (board CPU baseline, Table H), plus tracked
runs/<run_id>/export_<precision>.json. With --split6: INT8 with the
six-output split head at the run's input size (config.yaml imgsz),
weights/rknn_int8_6out/ and export_int8_6out.json, no best.onnx.
"""

import argparse
import hashlib
import json
import shutil
from importlib.metadata import version
from pathlib import Path

import yaml

from ai.core.dataset import load_dataset_yaml
from ai.core.provenance import code_repos
from ai.core.rknn.baseline import ExportConfig, export_onnx, export_rknn
from ai.core.rknn.calibration import (
    sample_calibration_images,
    write_letterboxed_calib,
)
from ai.core.rknn.split6 import export_split6
from ai.paths import RUNS_DIR
from rk3588_common.model_io import IMGSZ, input_hw
from rk3588_common.provenance import file_sha256, provenance

# Calibration set (protocol v1): 300 train images, >=20/class, seed 0.
# 300 avoids Ultralytics ">300 images recommended" INT8 warning.
CALIB_N = 300
CALIB_MIN_PER_CLASS = 20
CALIB_SEED = 0


def build_calibration(dataset: str, out_dir: Path) -> dict:
    """Sample and write letterboxed calibration PNGs for dataset."""
    data = load_dataset_yaml(dataset)
    images_dir = Path(data["path"]) / data["train"]
    labels_dir = images_dir.parent / "labels"
    stems = sorted(
        sample_calibration_images(
            labels_dir,
            n=CALIB_N,
            min_per_class=CALIB_MIN_PER_CLASS,
            seed=CALIB_SEED,
        )
    )
    by_stem = {p.stem: p for p in images_dir.iterdir()}
    shutil.rmtree(
        out_dir, ignore_errors=True
    )  # no leftovers from a previous export
    write_letterboxed_calib([by_stem[s] for s in stems], out_dir)
    return {
        "source": f"{dataset}/train",
        "n": len(stems),
        "min_per_class": CALIB_MIN_PER_CLASS,
        "seed": CALIB_SEED,
        "preprocess": "LetterBox 640 (same as evaluator), PNG",
        "images": stems,
    }


def reuse_calibration(src_run: str, out_dir: Path) -> dict:
    """Copy another run's calibration images (standard G3)."""
    src = json.loads((RUNS_DIR / src_run / "export_int8.json").read_text())[
        "calibration"
    ]
    src_dir = RUNS_DIR / src_run / "weights" / "calib_int8"
    # exporting the source run itself must not delete its own images
    if src_dir.resolve() != out_dir.resolve():
        shutil.rmtree(out_dir, ignore_errors=True)
        shutil.copytree(src_dir, out_dir)
    pngs = sorted((out_dir / "images").glob("*.png"))
    assert [p.stem for p in pngs] == sorted(src["images"]), (
        "copied calibration images differ from the source list"
    )
    return {
        **src,
        "reused_from": src_run,
        "stems_md5": hashlib.md5(
            "\n".join(sorted(src["images"])).encode()
        ).hexdigest(),
        "png_md5": hashlib.md5(
            "\n".join(f"{p.name} {file_sha256(p)}" for p in pngs).encode()
        ).hexdigest(),
    }


def dataset_calibration(
    dataset: str, imgsz: tuple[int, int]
) -> tuple[Path, dict]:
    """Return calib.txt and record of data/<dataset>/calib_<H>x<W>/.

    The dataset's own calibration set at the input size (see its
    DATA_CARD.md), used as is.
    """
    h, w = imgsz
    name = f"calib_{h}x{w}"
    calib_txt = Path(load_dataset_yaml(dataset)["path"]) / name / "calib.txt"
    if not calib_txt.exists():
        raise SystemExit(f"{calib_txt} does not exist")
    images = [Path(p) for p in calib_txt.read_text().split()]
    return calib_txt, {
        "source": f"{dataset}/{name}",
        "n": len(images),
        "calib_txt_sha256": file_sha256(calib_txt),
        "png_md5": hashlib.md5(
            "\n".join(f"{p.name} {file_sha256(p)}" for p in images).encode()
        ).hexdigest(),
    }


def export_run_split6(run_id: str, train_cfg: dict) -> Path:
    """Export a run as INT8 split6 RKNN; return its JSON record path."""
    run_dir = RUNS_DIR / run_id
    imgsz = input_hw(train_cfg.get("imgsz", IMGSZ))
    calib_txt, calib = dataset_calibration(train_cfg["dataset"], imgsz)
    weights = run_dir / "weights" / "best.pt"
    facts = export_split6(
        weights, imgsz, calib_txt, run_dir / "weights" / "rknn_int8_6out"
    )
    rknn_path, onnx_path = facts.pop("rknn_file"), facts.pop("onnx_file")
    record = {
        "run_id": run_id,
        "precision": "int8",
        "head": "split6",
        "export_tier": "rknn_toolkit2_api",
        "weights_sha256": file_sha256(weights),
        "rknn_path": str(rknn_path.relative_to(run_dir)),
        "rknn_size_mb": round(rknn_path.stat().st_size / 2**20, 3),
        "onnx_path": str(onnx_path.relative_to(run_dir)),
        **facts,
        **provenance(code_repos()),
        "rknn_toolkit2_version": version("rknn-toolkit2"),
        "onnx_version": version("onnx"),
        "calibration": calib,
    }
    out_path = run_dir / "export_int8_6out.json"
    out_path.write_text(json.dumps(record, indent=2) + "\n")
    return out_path


def main() -> None:
    """Export a run to RKNN and ONNX and write export metadata JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "run_id", help="an existing directory under experiments/runs/"
    )
    parser.add_argument(
        "--quantize",
        type=int,
        choices=[8, 16],
        default=8,
        help="8 = INT8 (w8a8), 16 = FP16",
    )
    parser.add_argument(
        "--calib-from",
        help="INT8 only: run id whose calibration images are reused",
    )
    parser.add_argument(
        "--recipe",
        choices=["h5"],
        help=(
            "INT8 only: hybrid recipe, written as precision int8h5 "
            "(float16 box-decode tail, the standard INT8)"
        ),
    )
    parser.add_argument(
        "--split6",
        action="store_true",
        help=(
            "INT8 with the six-output split head at the run's input size, "
            "calibrated on the dataset's calib_<H>x<W>/ set"
        ),
    )
    args = parser.parse_args()

    run_dir = RUNS_DIR / args.run_id
    weights_dir = run_dir / "weights"
    train_cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    if args.split6:
        if args.quantize != 8 or args.recipe or args.calib_from:
            parser.error(
                "--split6 takes no --quantize 16, --recipe or --calib-from"
            )
        print(f"Done: {export_run_split6(args.run_id, train_cfg)}")
        return
    if input_hw(train_cfg.get("imgsz", IMGSZ)) != (IMGSZ, IMGSZ):
        parser.error("a run at another input size needs --split6")
    if args.recipe and args.quantize != 8:
        parser.error("--recipe needs --quantize 8")
    precision = (
        ("int8h5" if args.recipe else "int8") if args.quantize == 8 else "fp16"
    )
    out_dir = weights_dir / f"rknn_{precision}"

    calib = None
    calib_dir = None
    if args.quantize == 8:
        calib_dir = (
            weights_dir / "calib_int8"
        )  # shared by int8 and int8h5, the same calibration images
        calib = (
            reuse_calibration(args.calib_from, calib_dir)
            if args.calib_from
            else build_calibration(train_cfg["dataset"], calib_dir)
        )

    _, float16_layers = export_rknn(
        ExportConfig(
            weights=str(weights_dir / "best.pt"),
            quantize=args.quantize,
            calib_images_dir=str(calib_dir / "images") if calib_dir else None,
            recipe=args.recipe,
        ),
        out_dir,
    )
    onnx_path = export_onnx(str(weights_dir / "best.pt"))
    rknn_path = next(out_dir.glob("*.rknn"))

    record = {
        "run_id": args.run_id,
        "precision": precision,
        "export_tier": "baseline_native_api",
        "rknn_path": str(rknn_path.relative_to(run_dir)),
        "rknn_size_mb": round(rknn_path.stat().st_size / 2**20, 3),
        "rknn_sha256": file_sha256(rknn_path),
        "onnx_path": str(onnx_path.relative_to(run_dir)),
        "onnx_size_mb": round(onnx_path.stat().st_size / 2**20, 3),
        "onnx_sha256": file_sha256(onnx_path),
        **provenance(code_repos()),
        "ultralytics_version": version("ultralytics"),
        "rknn_toolkit2_version": version("rknn-toolkit2"),
        "onnx_version": version("onnx"),
        "onnxslim_version": version("onnxslim"),
        "calibration": calib,
        "recipe": args.recipe,
        "float16_layers": float16_layers,
    }
    out_path = run_dir / f"export_{precision}.json"
    out_path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Done: {out_path}")


if __name__ == "__main__":
    main()
