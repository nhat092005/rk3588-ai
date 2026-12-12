"""Crash-safe helpers of the Colab Pro runs: COCO2017 then PPE.

Drive sync and restore, checkpoint state, architecture and transfer
checks, manifests, paper figures and the COCO / PPE evaluations.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import os
import platform
import shutil
from contextlib import redirect_stdout, suppress
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics.cfg import get_cfg
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.data.augment import LetterBox
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.utils import DEFAULT_CFG, nms
from ultralytics.utils.metrics import DetMetrics, box_iou
from ultralytics.utils.ops import xywh2xyxy

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["DejaVu Serif", "STIXGeneral", "Times New Roman"]
plt.rcParams["axes.linewidth"] = 0.8

SYNC_SUFFIXES = {
    ".pt",
    ".csv",
    ".yaml",
    ".yml",
    ".json",
    ".md",
    ".txt",
    ".png",
    ".pdf",
    ".jpg",
    ".jpeg",
}
STRICT_MTIME_NS_NAMES = {"last.pt", "best.pt", "results.csv", "last_prev.pt"}


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    """Write text through a temporary file, fsync, then rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def atomic_write_json(path: Path, obj: object) -> None:
    """Write obj as indented JSON with atomic_write_text."""
    atomic_write_text(
        path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
    )


def atomic_copy_file(src: Path, dst: Path) -> None:
    """Copy src to dst through a temporary file, keeping the mtime."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    with src.open("rb") as fin, tmp.open("wb") as fout:
        shutil.copyfileobj(fin, fout, length=4 << 20)
        fout.flush()
        os.fsync(fout.fileno())
    os.utime(tmp, ns=(src.stat().st_atime_ns, src.stat().st_mtime_ns))
    tmp.replace(dst)


def _should_sync_file(p: Path) -> bool:
    if p.name.startswith(".") and p.name != ".COMPLETE":
        return False
    if p.name.endswith(".tmp"):
        return False
    return p.name == ".COMPLETE" or p.suffix.lower() in SYNC_SUFFIXES


def sync_run_to_drive(
    local_dir: Path,
    drive_dir: Path | None,
    keep_last_backup: bool = True,
) -> dict[str, int]:
    """Mirror run artifacts from the local SSD to Drive, atomically.

    Only new or changed files are copied.
    """
    if drive_dir is None:
        return {"copied": 0, "skipped": 0}
    if not local_dir.exists():
        return {"copied": 0, "skipped": 0}

    copied = 0
    skipped = 0
    drive_dir.mkdir(parents=True, exist_ok=True)

    for src in sorted(local_dir.rglob("*")):
        if not src.is_file() or not _should_sync_file(src):
            continue
        rel = src.relative_to(local_dir)
        dst = drive_dir / rel
        src_st = src.stat()

        need_copy = True
        if dst.exists():
            dst_st = dst.stat()
            if src.name in STRICT_MTIME_NS_NAMES:
                need_copy = not (
                    src_st.st_size == dst_st.st_size
                    and src_st.st_mtime_ns == dst_st.st_mtime_ns
                )
            else:
                need_copy = not (
                    src_st.st_size == dst_st.st_size
                    and int(src_st.st_mtime) == int(dst_st.st_mtime)
                )

        if not need_copy:
            skipped += 1
            continue

        if (
            keep_last_backup
            and rel.as_posix() == "weights/last.pt"
            and dst.exists()
        ):
            prev_dst = dst.with_name("last_prev.pt")
            with suppress(OSError):
                atomic_copy_file(dst, prev_dst)

        atomic_copy_file(src, dst)
        copied += 1

    with suppress(OSError):
        os.sync()
    return {"copied": copied, "skipped": skipped}


def _try_load_ckpt(pt_path: Path) -> dict[str, Any] | None:
    if not pt_path.exists() or pt_path.stat().st_size == 0:
        return None
    try:
        ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    # Record of the code that ran: a torn file can raise any error type
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(ckpt, dict) or (
        "model" not in ckpt and "ema" not in ckpt
    ):
        return None
    return ckpt


def restore_run_from_drive(drive_dir: Path | None, local_dir: Path) -> str:
    """Restore the run from Drive to the local SSD if Drive is newer."""
    if drive_dir is None or not drive_dir.exists():
        return "none"

    has_drive_artifacts = any(
        p.is_file() and not p.name.endswith(".tmp")
        for p in drive_dir.rglob("*")
    )
    if not has_drive_artifacts:
        return "empty_drive"

    local_last = local_dir / "weights/last.pt"
    drive_last = drive_dir / "weights/last.pt"
    drive_complete = (drive_dir / ".COMPLETE").exists()
    local_complete = (local_dir / ".COMPLETE").exists()

    should_restore = (
        not local_dir.exists()
        or (drive_complete and not local_complete)
        or (drive_last.exists() and not local_last.exists())
        or (
            drive_last.exists()
            and local_last.exists()
            and drive_last.stat().st_mtime_ns > local_last.stat().st_mtime_ns
        )
    )

    if should_restore:
        copied = 0
        for src in sorted(drive_dir.rglob("*")):
            if (
                not src.is_file()
                or src.name.endswith(".tmp")
                or (src.name.startswith(".") and src.name != ".COMPLETE")
            ):
                continue
            rel = src.relative_to(drive_dir)
            atomic_copy_file(src, local_dir / rel)
            copied += 1
        print(
            f"[RESTORE_DRIVE] Restored {copied} files: "
            f"{drive_dir} -> {local_dir}",
            flush=True,
        )

    # Validate last.pt; fall back to last_prev.pt if corrupted
    if local_last.exists():
        if _try_load_ckpt(local_last) is None:
            prev = local_dir / "weights/last_prev.pt"
            if _try_load_ckpt(prev) is not None:
                print(
                    "[RESTORE_DRIVE] WARNING: last.pt corrupt; "
                    "recovered from last_prev.pt",
                    flush=True,
                )
                atomic_copy_file(prev, local_last)
                return "recovered_from_prev"
            print(
                "[RESTORE_DRIVE] WARNING: both last.pt and last_prev.pt "
                "unreadable",
                flush=True,
            )
            return "corrupt"
    else:
        prev = local_dir / "weights/last_prev.pt"
        if _try_load_ckpt(prev) is not None:
            print(
                "[RESTORE_DRIVE] Restored missing last.pt from last_prev.pt",
                flush=True,
            )
            atomic_copy_file(prev, local_last)
            return "recovered_from_prev"

    return "restored" if should_restore else "local_up_to_date"


def count_csv_rows(results_csv: Path) -> int:
    """Return the number of data rows of a CSV file (0 if missing)."""
    if not results_csv.exists():
        return 0
    with results_csv.open("r", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    return len(rows)


def inspect_checkpoint_state(
    run_dir: Path, target_epochs: int
) -> tuple[str, Path | None, int]:
    """Return (state, checkpoint_path, epoch_idx) of a run.

    state is 'complete', 'resume' or 'fresh'.
    """
    complete_flag = run_dir / ".COMPLETE"
    best_pt = run_dir / "weights/best.pt"
    last_pt = run_dir / "weights/last.pt"
    results_csv = run_dir / "results.csv"

    if complete_flag.exists() and (best_pt.exists() or last_pt.exists()):
        winner = best_pt if best_pt.exists() else last_pt
        return "complete", winner, target_epochs

    ckpt = _try_load_ckpt(last_pt)
    if ckpt is not None:
        ep = int(ckpt.get("epoch", -1))
        n_rows = count_csv_rows(results_csv)
        if ep == -1 and n_rows >= target_epochs:
            winner = best_pt if best_pt.exists() else last_pt
            return "complete", winner, target_epochs
        if ep >= 0:
            return "resume", last_pt, ep

    return "fresh", None, -1


def verify_anc1_slim_arch(model: torch.nn.Module, expected_nc: int) -> None:
    """Assert the ANC1_Slim invariants of the model.

    Unfused, LeakyReLU 0.1 only, reg_max=1, end2end=False, expected nc.
    """
    assert not getattr(model, "is_fused", lambda: False)(), (
        "Model must be unfused during training"
    )
    act_types = {
        type(m.act).__name__ for m in model.modules() if hasattr(m, "act")
    }
    slopes = [
        float(m.act.negative_slope)
        for m in model.modules()
        if hasattr(m, "act") and hasattr(m.act, "negative_slope")
    ]
    assert act_types == {"LeakyReLU"}, (
        f"Expected LeakyReLU only, got {act_types}"
    )
    assert slopes, "Expected LeakyReLU(negative_slope=0.1)"
    assert all(abs(s - 0.1) < 1e-6 for s in slopes), (
        "Expected LeakyReLU(negative_slope=0.1)"
    )
    head = model.model[-1]
    assert int(head.reg_max) == 1, f"Expected reg_max=1, got {head.reg_max}"
    assert getattr(head, "end2end", False) is False, "Expected end2end=False"
    assert int(head.nc) == int(expected_nc), (
        f"Expected nc={expected_nc}, got {head.nc}"
    )


def verify_pretrained_transfer(
    model: torch.nn.Module,
    ckpt_path: Path,
    expected_shared_keys: int,
) -> dict[str, Any]:
    """Assert the exact weight transfer from ckpt_path before step 1."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    src_mod = (ckpt.get("ema") or ckpt["model"]).float()
    src_sd = src_mod.state_dict()
    cur_sd = model.float().state_dict()

    shared_keys = [
        k for k in cur_sd if k in src_sd and cur_sd[k].shape == src_sd[k].shape
    ]
    assert len(shared_keys) == int(expected_shared_keys), (
        f"Expected {expected_shared_keys} shared state_dict keys, "
        f"got {len(shared_keys)} "
        f"(total cur={len(cur_sd)}, ckpt={ckpt_path})"
    )
    max_abs_diff = max(
        float((cur_sd[k].cpu() - src_sd[k].cpu()).abs().max().item())
        for k in shared_keys
        if cur_sd[k].is_floating_point()
    )
    assert max_abs_diff < 1e-5, (
        f"Pretrained weights NOT loaded! max_abs_diff={max_abs_diff}"
    )

    info: dict[str, Any] = {
        "ckpt_path": str(ckpt_path),
        "total_keys": len(cur_sd),
        "shared_keys": len(shared_keys),
        "max_abs_diff": max_abs_diff,
    }

    if expected_shared_keys == 426:
        k_cls0 = "model.29.cv3.0.2.weight"
        if k_cls0 in cur_sd and k_cls0 in src_sd:
            diff_person = float(
                (cur_sd[k_cls0][5].cpu() - src_sd[k_cls0][0].cpu())
                .abs()
                .max()
                .item()
            )
            info["cls_remap_person_max_diff"] = diff_person
            info["cls_remap_person_matched"] = diff_person < 1e-5

    return info


def write_env_manifest(out_path: Path, extra: dict[str, Any]) -> None:
    """Write host, library and GPU versions plus extra as JSON."""
    import ultralytics

    gpu_info: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            gpu_info.append(
                {
                    "index": i,
                    "name": p.name,
                    "vram_gb": round(p.total_memory / (1024**3), 2),
                }
            )
    payload = {
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "hostname": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "ultralytics": ultralytics.__version__,
        "gpus": gpu_info,
        **extra,
    }
    atomic_write_json(out_path, payload)


def append_session_log(jsonl_path: Path, record: dict[str, Any]) -> None:
    """Append record with a UTC timestamp to a JSON-lines log."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        **record,
    }
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_artifact_manifest(root_dir: Path, out_json: Path) -> dict[str, Any]:
    """Write the size and SHA-256 of every file under root_dir."""
    entries = []
    total_bytes = 0
    for p in sorted(root_dir.rglob("*")):
        if not p.is_file() or p == out_json or p.name.endswith(".tmp"):
            continue
        sz = p.stat().st_size
        total_bytes += sz
        entries.append(
            {
                "path": p.relative_to(root_dir).as_posix(),
                "bytes": sz,
                "sha256": sha256_file(p),
            }
        )
    manifest = {
        "root": str(root_dir),
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "file_count": len(entries),
        "total_mb": round(total_bytes / (1024**2), 3),
        "files": entries,
    }
    atomic_write_json(out_json, manifest)
    return manifest


def _load_results_csv(results_csv: Path) -> dict[str, np.ndarray]:
    with results_csv.open("r", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    clean_rows = [
        {k.strip(): v.strip() for k, v in r.items() if k is not None}
        for r in rows
    ]
    cols: dict[str, list[float]] = {k: [] for k in clean_rows[0]}
    for r in clean_rows:
        for k, vals in cols.items():
            try:
                vals.append(float(r.get(k, "nan")))
            except ValueError:
                vals.append(float("nan"))
    return {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}


def _save_fig_dual(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for ext in ("png", "pdf"):
        out_p = out_dir / f"{stem}.{ext}"
        tmp_p = out_dir / f".{stem}.tmp.{ext}"
        kw = {"dpi": 300} if ext == "png" else {}
        fig.savefig(
            tmp_p, bbox_inches="tight", pad_inches=0.05, format=ext, **kw
        )
        tmp_p.replace(out_p)
        saved.append(out_p)
    plt.close(fig)
    return saved


def _style_ax(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# Long function kept as it ran on Colab (record of the run code)
def plot_paper_training_curves(  # noqa: PLR0912, PLR0915
    results_csv: Path,
    out_dir: Path,
    title_prefix: str,
    close_mosaic_epoch: int | None = None,
) -> list[Path]:
    """Draw loss, mAP/P/R and LR curves as 300-DPI PNG and PDF."""
    cols = _load_results_csv(results_csv)
    if not cols or "epoch" not in cols or cols["epoch"].size == 0:
        return []

    ep = cols["epoch"]
    saved: list[Path] = []

    # 1. Loss curves
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    for ax, (tr_k, va_k, label) in zip(
        axes,
        [
            ("train/box_loss", "val/box_loss", "Box Loss"),
            ("train/cls_loss", "val/cls_loss", "Classification Loss"),
        ],
        strict=False,
    ):
        if tr_k in cols:
            ax.plot(
                ep, cols[tr_k], label="Train", color="#1f77b4", linewidth=1.6
            )
        if va_k in cols:
            ax.plot(
                ep,
                cols[va_k],
                label="Val",
                color="#d62728",
                linewidth=1.6,
                linestyle="--",
            )
        if close_mosaic_epoch and ep[-1] >= close_mosaic_epoch > 0:
            ax.axvline(
                close_mosaic_epoch,
                color="#555555",
                linestyle=":",
                linewidth=1.1,
                label="close_mosaic",
            )
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(f"{title_prefix}: {label}", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        _style_ax(ax)
    fig.tight_layout()
    saved.extend(_save_fig_dual(fig, out_dir, "fig_loss_curves"))

    # 2. Validation mAP & Precision/Recall
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    ax0, ax1 = axes
    if "metrics/mAP50-95(B)" in cols:
        y95 = cols["metrics/mAP50-95(B)"]
        ax0.plot(ep, y95, label="mAP50-95", color="#2ca02c", linewidth=1.8)
        if np.any(np.isfinite(y95)):
            bi = int(np.nanargmax(y95))
            ax0.scatter(
                [ep[bi]],
                [y95[bi]],
                color="#2ca02c",
                edgecolor="black",
                zorder=5,
                s=36,
            )
            ax0.annotate(
                f"best {y95[bi]:.4f} @ep{int(ep[bi])}",
                (ep[bi], y95[bi]),
                xytext=(0, -14),
                textcoords="offset points",
                ha="center",
                fontsize=7.5,
            )
    if "metrics/mAP50(B)" in cols:
        ax0.plot(
            ep,
            cols["metrics/mAP50(B)"],
            label="mAP50",
            color="#ff7f0e",
            linewidth=1.5,
            linestyle="--",
        )
    if close_mosaic_epoch and ep[-1] >= close_mosaic_epoch > 0:
        ax0.axvline(
            close_mosaic_epoch,
            color="#555555",
            linestyle=":",
            linewidth=1.1,
            label="close_mosaic",
        )
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("AP")
    ax0.set_title(f"{title_prefix}: Validation mAP", fontsize=10)
    ax0.legend(frameon=False, fontsize=8, loc="lower right")
    _style_ax(ax0)

    if "metrics/precision(B)" in cols:
        ax1.plot(
            ep,
            cols["metrics/precision(B)"],
            label="Precision",
            color="#1f77b4",
            linewidth=1.6,
        )
    if "metrics/recall(B)" in cols:
        ax1.plot(
            ep,
            cols["metrics/recall(B)"],
            label="Recall",
            color="#9467bd",
            linewidth=1.6,
        )
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Score")
    ax1.set_title(f"{title_prefix}: Precision & Recall", fontsize=10)
    ax1.legend(frameon=False, fontsize=8, loc="lower right")
    _style_ax(ax1)
    fig.tight_layout()
    saved.extend(_save_fig_dual(fig, out_dir, "fig_map_curves"))

    # 3. Learning rate schedule
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    for k, col in (
        ("lr/pg0", "#1f77b4"),
        ("lr/pg1", "#ff7f0e"),
        ("lr/pg2", "#2ca02c"),
    ):
        if k in cols:
            ax.plot(ep, cols[k], label=k, color=col, linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_title(f"{title_prefix}: LR Schedule", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    _style_ax(ax)
    fig.tight_layout()
    saved.extend(_save_fig_dual(fig, out_dir, "fig_lr_schedule"))

    return saved


def plot_per_class_ap(
    per_class_ap: dict[str, float],
    out_dir: Path,
    stem: str,
    title: str,
    highlight: set[str] | None = None,
    ref_mean: tuple[str, float] | None = None,
) -> list[Path]:
    """Generate 300-DPI PNG + PDF per-class AP50-95 chart."""
    valid_items = [
        (k, float(v))
        for k, v in per_class_ap.items()
        if v is not None and np.isfinite(v)
    ]
    if not valid_items:
        return []

    highlight = highlight or set()
    if len(valid_items) > 12:
        items = sorted(valid_items, key=lambda kv: kv[1])
        fig, ax = plt.subplots(figsize=(7.6, max(5.2, 0.19 * len(items))))
        labels = [k for k, _ in items]
        vals = [v for _, v in items]
        colors = ["#d62728" if k in highlight else "#4477AA" for k in labels]
        y = np.arange(len(items))
        ax.barh(
            y,
            vals,
            color=colors,
            edgecolor="black",
            linewidth=0.4,
            height=0.72,
        )
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=6.5)
        ax.set_xlabel("AP50-95")
        if ref_mean is not None:
            ax.axvline(
                ref_mean[1],
                color="#2ca02c",
                linestyle="--",
                linewidth=1.2,
                label=f"{ref_mean[0]} ({ref_mean[1]:.4f})",
            )
            ax.legend(frameon=False, fontsize=8, loc="lower right")
        ax.set_title(title, fontsize=10)
        _style_ax(ax)
        ax.grid(axis="y", visible=False)
    else:
        items = valid_items
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        labels = [k for k, _ in items]
        vals = [v for _, v in items]
        colors = ["#d62728" if k in highlight else "#4477AA" for k in labels]
        x = np.arange(len(items))
        bars = ax.bar(
            x, vals, width=0.58, color=colors, edgecolor="black", linewidth=0.6
        )
        for b, v in zip(bars, vals, strict=False):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.012,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
        if ref_mean is not None:
            ax.axhline(
                ref_mean[1],
                color="#2ca02c",
                linestyle="--",
                linewidth=1.2,
                label=f"{ref_mean[0]} ({ref_mean[1]:.4f})",
            )
            ax.legend(frameon=False, fontsize=8, loc="upper right")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5, rotation=15, ha="right")
        ax.set_ylim(0.0, min(1.05, max(vals) + 0.14))
        ax.set_ylabel("AP50-95")
        ax.set_title(title, fontsize=10)
        _style_ax(ax)
        ax.grid(axis="x", visible=False)

    fig.tight_layout()
    return _save_fig_dual(fig, out_dir, stem)


def run_official_coco_eval(pred_json: Path, anno_json: Path) -> dict[str, Any]:
    """Run pycocotools COCOeval on pred_json.

    Return the 12 global stats and the AP50-95 of each class.
    """
    preds = (
        json.loads(pred_json.read_text(encoding="utf-8"))
        if pred_json.exists()
        else []
    )
    buf = io.StringIO()
    with redirect_stdout(buf):
        coco_gt = COCO(str(anno_json))
        if preds:
            coco_dt = coco_gt.loadRes(preds)
        else:
            coco_dt = COCO()
            coco_dt.dataset = {
                "images": coco_gt.dataset.get("images", []),
                "annotations": [],
                "categories": coco_gt.dataset.get("categories", []),
            }
            coco_dt.createIndex()
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    stat_names = (
        "AP",
        "AP50",
        "AP75",
        "AP_S",
        "AP_M",
        "AP_L",
        "AR1",
        "AR10",
        "AR100",
        "AR_S",
        "AR_M",
        "AR_L",
    )
    summary = {}
    for k, v in zip(stat_names, ev.stats.tolist(), strict=False):
        summary[k] = round(float(v), 4) if np.isfinite(v) and v >= 0 else None

    prec = ev.eval["precision"]  # [T, R, K, A, M]
    cat_ids = coco_gt.getCatIds()
    cats = coco_gt.loadCats(cat_ids)
    per_class: dict[str, float | None] = {}
    for k_idx, c in enumerate(cats):
        p_slice = prec[:, :, k_idx, 0, 2]
        valid = p_slice[p_slice > -1]
        per_class[str(c["name"])] = (
            round(float(np.mean(valid)), 4) if valid.size else None
        )

    return {
        "summary": summary,
        "per_class_ap50_95": per_class,
        "coco_stdout": buf.getvalue().strip(),
    }


def _load_yaml_dataset(data_yaml: Path) -> dict[str, Any]:
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    raw_path = data.get("path", ".")
    p = Path(raw_path)
    data["path"] = str(
        p.resolve() if p.is_absolute() else (data_yaml.parent / p).resolve()
    )
    names = data["names"]
    data["names"] = (
        dict(enumerate(names))
        if isinstance(names, list)
        else {int(k): str(v) for k, v in names.items()}
    )
    data["channels"] = int(data.get("channels", 3))
    return data


def _unscale_xyxy(
    boxes: torch.Tensor,
    r_w: float,
    r_h: float,
    p_w: float,
    p_h: float,
    w0: int,
    h0: int,
) -> np.ndarray:
    if boxes.numel() == 0:
        return np.zeros((0, 4), dtype=np.float32)
    arr = boxes.clone().float()
    arr[:, [0, 2]] = ((arr[:, [0, 2]] - p_w) / r_w).clamp(0.0, float(w0))
    arr[:, [1, 3]] = ((arr[:, [1, 3]] - p_h) / r_h).clamp(0.0, float(h0))
    return arr.cpu().numpy()


@torch.no_grad()
# Long function kept as it ran on Colab (record of the run code)
def eval_ppe_rect_576x768(  # noqa: PLR0912, PLR0915
    pt_path: Path,
    data_yaml: Path,
    split: str = "val",
    workers: int = 2,
    device: str = "0",
) -> dict[str, Any]:
    """Evaluate a .pt at (576, 768) in FP32 like local Protocol v2.

    Scores are computed with COCOeval in the original image space.
    """
    th, tw = 576, 768
    data = _load_yaml_dataset(data_yaml)
    if split not in data:
        raise KeyError(f"{data_yaml} missing split '{split}'")
    img_path = str(Path(data["path"]) / data[split])
    cfg = get_cfg(
        DEFAULT_CFG,
        {"imgsz": max(th, tw), "rect": False, "task": "detect", "mode": "val"},
    )
    dataset = build_yolo_dataset(cfg, img_path, 1, data, mode="val", stride=32)
    dataset.transforms.transforms[0] = LetterBox(
        new_shape=(th, tw), scaleup=False
    )
    loader = build_dataloader(dataset, batch=1, workers=workers, shuffle=False)
    names: dict[int, str] = data["names"]

    dev_str = (
        f"cuda:{device}"
        if (torch.cuda.is_available() and device != "cpu")
        else "cpu"
    )
    backend = AutoBackend(
        str(pt_path),
        device=torch.device(dev_str),
        fp16=False,
        fuse=True,
        verbose=False,
    )
    backend.eval()
    iou_thresholds = torch.linspace(0.5, 0.95, 10)

    stats: list[dict[str, Any]] = []
    coco_images: list[dict[str, Any]] = []
    coco_anns: list[dict[str, Any]] = []
    coco_dets: list[dict[str, Any]] = []
    ann_id = 1

    for img_id, batch in enumerate(loader, start=1):
        img = (
            batch["img"].to(backend.device, non_blocking=True).float() / 255.0
        )
        preds = backend(img)
        if isinstance(preds, (tuple, list)):
            preds = preds[0]
        preds = preds.float().cpu()
        det = nms.non_max_suppression(
            preds,
            0.001,
            0.7,
            nc=0,
            multi_label=True,
            agnostic=False,
            max_det=300,
            max_time_img=60.0,
        )[0].cpu()

        cls = batch["cls"].squeeze(-1)
        gt_in = (
            xywh2xyxy(batch["bboxes"])
            * torch.tensor(img.shape[2:])[[1, 0, 1, 0]]
        )
        pc = det[:, 5]
        if cls.shape[0] and det.shape[0]:
            iou_mat = (
                (box_iou(gt_in, det[:, :4]) * (cls[:, None] == pc))
                .cpu()
                .numpy()
            )
            tp = np.zeros((pc.shape[0], iou_thresholds.numel()), dtype=bool)
            for i, thr in enumerate(iou_thresholds.tolist()):
                matches = np.array(np.nonzero(iou_mat >= thr)).T
                if matches.shape[0]:
                    if matches.shape[0] > 1:
                        matches = matches[
                            iou_mat[matches[:, 0], matches[:, 1]].argsort()[
                                ::-1
                            ]
                        ]
                        matches = matches[
                            np.unique(matches[:, 1], return_index=True)[1]
                        ]
                        matches = matches[
                            np.unique(matches[:, 0], return_index=True)[1]
                        ]
                    tp[matches[:, 1].astype(int), i] = True
        else:
            tp = np.zeros((det.shape[0], iou_thresholds.numel()), dtype=bool)

        im_file = batch["im_file"][0]
        stats.append(
            {
                "tp": tp,
                "conf": det[:, 4].numpy(),
                "pred_cls": pc.numpy(),
                "target_cls": cls.numpy(),
                "target_img": np.unique(cls.numpy()),
                "im_name": Path(im_file).name,
            }
        )

        h0, w0 = int(batch["ori_shape"][0][0]), int(batch["ori_shape"][0][1])
        rp = batch["ratio_pad"][0]
        r_w, r_h = float(rp[0][0]), float(rp[0][1])
        p_w, p_h = float(rp[1][0]), float(rp[1][1])
        coco_images.append(
            {
                "id": img_id,
                "file_name": Path(im_file).name,
                "width": w0,
                "height": h0,
            }
        )

        gt_orig = _unscale_xyxy(gt_in, r_w, r_h, p_w, p_h, w0, h0)
        for box, c in zip(gt_orig, cls.tolist(), strict=False):
            bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
            if bw > 0 and bh > 0:
                coco_anns.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": int(c),
                        "bbox": [float(box[0]), float(box[1]), bw, bh],
                        "area": bw * bh,
                        "iscrowd": 0,
                    }
                )
                ann_id += 1

        det_orig = _unscale_xyxy(det[:, :4], r_w, r_h, p_w, p_h, w0, h0)
        for box, score_val, cid in zip(
            det_orig, det[:, 4].tolist(), pc.tolist(), strict=False
        ):
            bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
            if bw > 0 and bh > 0:
                coco_dets.append(
                    {
                        "image_id": img_id,
                        "category_id": int(cid),
                        "bbox": [float(box[0]), float(box[1]), bw, bh],
                        "score": float(score_val),
                    }
                )

    m = DetMetrics(names=names)
    for s in stats:
        m.update_stats(dict(s))
    m.process()
    b = m.box
    per_cls = {
        names[int(c)]: round(float(b.all_ap[i].mean()), 4)
        for i, c in enumerate(b.ap_class_index)
    }
    nh = per_cls.get("NoHelmet", float("nan"))
    nv = per_cls.get("NoVest", float("nan"))

    categories = [
        {"id": int(cid), "name": str(cname)}
        for cid, cname in sorted(names.items())
    ]
    with redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = {
            "images": coco_images,
            "annotations": coco_anns,
            "categories": categories,
        }
        coco_gt.createIndex()
        if coco_dets:
            coco_dt = coco_gt.loadRes(coco_dets)
        else:
            coco_dt = COCO()
            coco_dt.dataset = {
                "images": coco_images,
                "annotations": [],
                "categories": categories,
            }
            coco_dt.createIndex()
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.maxDets = [1, 10, 300]
        ev.evaluate()
        ev.accumulate()

    prec = ev.eval["precision"]
    iou_thrs = ev.params.iouThrs
    area_lbls = ev.params.areaRngLbl
    t50 = int(np.where(np.isclose(iou_thrs, 0.50))[0][0])
    t75 = int(np.where(np.isclose(iou_thrs, 0.75))[0][0])
    mind = ev.params.maxDets.index(300)

    def _mv(arr: np.ndarray) -> float | None:
        valid = arr[arr > -1]
        return round(float(np.mean(valid)), 4) if valid.size else None

    return {
        "split": split,
        "imgsz": [th, tw],
        "n_images": len(stats),
        "n_boxes": int(sum(len(s["target_cls"]) for s in stats)),
        "map50_95": round(float(b.map), 4),
        "map50": round(float(b.map50), 4),
        "safety": round(float((nh + nv) * 0.5), 4)
        if (np.isfinite(nh) and np.isfinite(nv))
        else None,
        "nohelmet": round(float(nh), 4) if np.isfinite(nh) else None,
        "novest": round(float(nv), 4) if np.isfinite(nv) else None,
        "per_class_ap50_95": per_cls,
        "coco_AP": _mv(prec[:, :, :, area_lbls.index("all"), mind]),
        "coco_AP50": _mv(prec[t50, :, :, area_lbls.index("all"), mind]),
        "coco_AP75": _mv(prec[t75, :, :, area_lbls.index("all"), mind]),
        "AP_S": _mv(prec[:, :, :, area_lbls.index("small"), mind]),
        "AP_M": _mv(prec[:, :, :, area_lbls.index("medium"), mind]),
        "AP_L": _mv(prec[:, :, :, area_lbls.index("large"), mind]),
    }
