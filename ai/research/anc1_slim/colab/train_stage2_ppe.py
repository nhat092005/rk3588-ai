"""Stage 2: crash-safe 2-phase PPE fine-tuning of ANC1_Slim, 3 seeds.

Phase 2a on ppe_6class, then phase 2b on ppe_6class_4x3 at 768x576.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))

from colab_utils import (  # noqa: E402
    _save_fig_dual,
    _style_ax,
    append_session_log,
    atomic_copy_file,
    atomic_write_json,
    atomic_write_text,
    eval_ppe_rect_576x768,
    inspect_checkpoint_state,
    plot_paper_training_curves,
    plot_per_class_ap,
    restore_run_from_drive,
    sync_run_to_drive,
    verify_anc1_slim_arch,
    verify_pretrained_transfer,
    write_artifact_manifest,
    write_env_manifest,
)

CLASSES = ("Helmet", "NoHelmet", "NoVest", "Vest", "RegularHat", "Person")


def _finalize_phase_artifacts(
    local_run_dir: Path,
    drive_run_dir: Path | None,
    title_prefix: str,
) -> None:
    best_pt = local_run_dir / "weights/best.pt"
    last_pt = local_run_dir / "weights/last.pt"
    ref_pt = best_pt if best_pt.exists() else last_pt
    assert ref_pt.exists(), (
        f"Missing phase weights in {local_run_dir / 'weights'}"
    )
    csv_p = local_run_dir / "results.csv"
    if csv_p.exists():
        plot_paper_training_curves(
            csv_p, local_run_dir / "paper_figures", title_prefix=title_prefix
        )
    atomic_write_text(
        local_run_dir / ".COMPLETE", f"complete\nweights={ref_pt}\n"
    )
    write_artifact_manifest(
        local_run_dir, local_run_dir / "artifact_manifest.json"
    )
    sync_run_to_drive(local_run_dir, drive_run_dir, keep_last_backup=True)


def run_phase_2a(args: argparse.Namespace, seed: int) -> None:
    """Run or resume phase 2a (ppe_6class) of one seed."""
    assert args.data_p2a is not None, "--data-p2a is required for phase 2a"
    assert args.pretrained is not None, (
        f"Missing Stage 1 weights: {args.pretrained}"
    )
    assert args.pretrained.exists(), (
        f"Missing Stage 1 weights: {args.pretrained}"
    )

    local_root = args.local_root.resolve()
    drive_root = args.drive_root.resolve() if args.drive_root else None
    run_name = f"{args.tag}_768_p2a_s{seed}"
    local_run_dir = local_root / run_name
    drive_run_dir = (drive_root / "runs" / run_name) if drive_root else None

    restore_state = restore_run_from_drive(drive_run_dir, local_run_dir)
    ckpt_state, ckpt_path, ckpt_epoch = inspect_checkpoint_state(
        local_run_dir, args.epochs_p2a
    )
    print(
        f"[STAGE2A s{seed}] restore={restore_state} state={ckpt_state} "
        f"ep={ckpt_epoch}",
        flush=True,
    )

    if ckpt_state == "complete":
        _finalize_phase_artifacts(
            local_run_dir, drive_run_dir, f"{args.tag} P2A (s{seed}, 768)"
        )
        return

    def on_train_start(trainer: DetectionTrainer) -> None:
        verify_anc1_slim_arch(trainer.model, expected_nc=6)
        opt_name = type(trainer.optimizer).__name__
        assert opt_name == "AdamW", f"Expected AdamW, got {opt_name}"
        lr0 = float(trainer.optimizer.param_groups[0]["lr"])
        transfer_info: dict[str, Any] = {}
        if ckpt_state == "fresh":
            assert abs(lr0 - 5e-4) < 1e-9, f"Expected lr0=5e-4, got {lr0}"
            transfer_info = verify_pretrained_transfer(
                trainer.model, args.pretrained, expected_shared_keys=426
            )

        write_env_manifest(
            local_run_dir / "env_manifest.json",
            {
                "stage": "stage2_p2a",
                "seed": seed,
                "mode": ckpt_state,
                "epochs": args.epochs_p2a,
                "batch": args.batch,
                "transfer": transfer_info,
            },
        )
        append_session_log(
            local_run_dir / "sessions_history.jsonl",
            {
                "stage": "stage2_p2a",
                "seed": seed,
                "mode": ckpt_state,
                "resume_epoch": ckpt_epoch,
            },
        )
        print(
            f"[STAGE2A_ASSERT_OK] s={seed} mode={ckpt_state} opt=AdamW "
            f"lr={lr0:.2e} "
            f"shared={transfer_info.get('shared_keys', 'resume')} "
            "cls_remap_person="
            f"{transfer_info.get('cls_remap_person_matched', 'n/a')}",
            flush=True,
        )

    def on_fit_epoch_end(trainer: DetectionTrainer) -> None:
        ep_done = int(trainer.epoch) + 1
        if ep_done % 10 == 0 or ep_done >= args.epochs_p2a:
            csv_p = local_run_dir / "results.csv"
            if csv_p.exists():
                plot_paper_training_curves(
                    csv_p,
                    local_run_dir / "paper_figures",
                    title_prefix=f"{args.tag} P2A (s{seed}, 768)",
                )
        sync_run_to_drive(local_run_dir, drive_run_dir, keep_last_backup=True)

    def on_train_end(trainer: DetectionTrainer) -> None:
        sync_run_to_drive(local_run_dir, drive_run_dir, keep_last_backup=True)

    if ckpt_state == "resume":
        assert ckpt_path is not None
        model = YOLO(str(ckpt_path))
        model.add_callback("on_train_start", on_train_start)
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        model.add_callback("on_train_end", on_train_end)
        model.train(
            resume=str(ckpt_path),
            data=str(args.data_p2a),
            save_dir=str(local_run_dir),
            batch=args.batch,
            imgsz=768,
            workers=args.workers,
            save_period=args.save_period,
            patience=args.epochs_p2a,
            plots=True,
            device=args.device,
        )
    else:
        local_run_dir.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(args.yaml))
        model.add_callback("on_train_start", on_train_start)
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        model.add_callback("on_train_end", on_train_end)
        model.train(
            data=str(args.data_p2a),
            pretrained=str(args.pretrained),
            resume=False,
            epochs=args.epochs_p2a,
            patience=args.epochs_p2a,
            batch=args.batch,
            nbs=64,
            imgsz=768,
            rect=False,
            mosaic=1.0,
            close_mosaic=0,
            optimizer="AdamW",
            lr0=5e-4,
            lrf=0.01,
            momentum=0.9,
            weight_decay=0.0005,
            warmup_epochs=3.0,
            warmup_bias_lr=0.0,
            cos_lr=True,
            erasing=0.4,
            amp=True,
            deterministic=True,
            plots=True,
            save=True,
            save_period=args.save_period,
            workers=args.workers,
            device=args.device,
            seed=seed,
            project=str(local_root),
            name=run_name,
            exist_ok=True,
        )

    _finalize_phase_artifacts(
        local_run_dir, drive_run_dir, f"{args.tag} P2A (s{seed}, 768)"
    )


# Long function kept as it ran on Colab (record of the run code)
def run_phase_2b(args: argparse.Namespace, seed: int) -> None:  # noqa: PLR0915
    """Run or resume phase 2b (ppe_6class_4x3, 576x768) of one seed."""
    assert args.data_p2b is not None, "--data-p2b is required for phase 2b"
    local_root = args.local_root.resolve()
    drive_root = args.drive_root.resolve() if args.drive_root else None

    p2a_name = f"{args.tag}_768_p2a_s{seed}"
    local_p2a_dir = local_root / p2a_name
    drive_p2a_dir = (drive_root / "runs" / p2a_name) if drive_root else None
    restore_run_from_drive(drive_p2a_dir, local_p2a_dir)
    p2a_best = local_p2a_dir / "weights/best.pt"
    if not p2a_best.exists():
        p2a_best = local_p2a_dir / "weights/last.pt"
    assert p2a_best.exists(), f"Missing Phase 2A weights: {p2a_best}"

    run_name = f"{args.tag}_768_p2b_s{seed}"
    local_run_dir = local_root / run_name
    drive_run_dir = (drive_root / "runs" / run_name) if drive_root else None

    restore_state = restore_run_from_drive(drive_run_dir, local_run_dir)
    ckpt_state, ckpt_path, ckpt_epoch = inspect_checkpoint_state(
        local_run_dir, args.epochs_p2b
    )
    print(
        f"[STAGE2B s{seed}] restore={restore_state} state={ckpt_state} "
        f"ep={ckpt_epoch}",
        flush=True,
    )

    if ckpt_state == "complete":
        _finalize_phase_artifacts(
            local_run_dir, drive_run_dir, f"{args.tag} P2B (s{seed}, 768x576)"
        )
        return

    def on_train_start(trainer: DetectionTrainer) -> None:
        verify_anc1_slim_arch(trainer.model, expected_nc=6)
        opt_name = type(trainer.optimizer).__name__
        assert opt_name == "AdamW", f"Expected AdamW, got {opt_name}"
        lr0 = float(trainer.optimizer.param_groups[0]["lr"])
        transfer_info: dict[str, Any] = {}
        if ckpt_state == "fresh":
            assert abs(lr0 - 5e-5) < 1e-9, f"Expected lr0=5e-5, got {lr0}"
            transfer_info = verify_pretrained_transfer(
                trainer.model, p2a_best, expected_shared_keys=432
            )

        shapes = np.unique(
            trainer.train_loader.dataset.batch_shapes, axis=0
        ).tolist()
        assert shapes == [[576, 768]], (
            f"Expected rect batch_shapes [[576, 768]], got {shapes}"
        )
        sampler_name = type(trainer.train_loader.sampler).__name__
        assert sampler_name == "RandomSampler", (
            f"Expected RandomSampler, got {sampler_name}"
        )

        write_env_manifest(
            local_run_dir / "env_manifest.json",
            {
                "stage": "stage2_p2b",
                "seed": seed,
                "mode": ckpt_state,
                "epochs": args.epochs_p2b,
                "batch": args.batch,
                "batch_shapes": shapes,
                "sampler": sampler_name,
                "transfer": transfer_info,
            },
        )
        append_session_log(
            local_run_dir / "sessions_history.jsonl",
            {
                "stage": "stage2_p2b",
                "seed": seed,
                "mode": ckpt_state,
                "resume_epoch": ckpt_epoch,
            },
        )
        print(
            f"[STAGE2B_ASSERT_OK] s={seed} mode={ckpt_state} opt=AdamW "
            f"lr={lr0:.2e} "
            f"shared={transfer_info.get('shared_keys', 'resume')} "
            f"batch_shapes={shapes} sampler={sampler_name}",
            flush=True,
        )

    def on_fit_epoch_end(trainer: DetectionTrainer) -> None:
        ep_done = int(trainer.epoch) + 1
        if ep_done % 5 == 0 or ep_done >= args.epochs_p2b:
            csv_p = local_run_dir / "results.csv"
            if csv_p.exists():
                plot_paper_training_curves(
                    csv_p,
                    local_run_dir / "paper_figures",
                    title_prefix=f"{args.tag} P2B (s{seed}, 768x576)",
                )
        sync_run_to_drive(local_run_dir, drive_run_dir, keep_last_backup=True)

    def on_train_end(trainer: DetectionTrainer) -> None:
        sync_run_to_drive(local_run_dir, drive_run_dir, keep_last_backup=True)

    if ckpt_state == "resume":
        assert ckpt_path is not None
        model = YOLO(str(ckpt_path))
        model.add_callback("on_train_start", on_train_start)
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        model.add_callback("on_train_end", on_train_end)
        model.train(
            resume=str(ckpt_path),
            data=str(args.data_p2b),
            save_dir=str(local_run_dir),
            batch=args.batch,
            imgsz=768,
            workers=args.workers,
            save_period=args.save_period,
            patience=args.epochs_p2b,
            plots=True,
            device=args.device,
        )
    else:
        local_run_dir.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(args.yaml))
        model.add_callback("on_train_start", on_train_start)
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        model.add_callback("on_train_end", on_train_end)
        model.train(
            data=str(args.data_p2b),
            pretrained=str(p2a_best),
            resume=False,
            epochs=args.epochs_p2b,
            patience=args.epochs_p2b,
            batch=args.batch,
            nbs=64,
            imgsz=768,
            rect=True,
            mosaic=0.0,
            mixup=0.0,
            cutmix=0.0,
            close_mosaic=0,
            optimizer="AdamW",
            lr0=5e-5,
            lrf=0.1,
            momentum=0.9,
            weight_decay=0.0005,
            warmup_epochs=2.0,
            warmup_bias_lr=0.0,
            cos_lr=True,
            scale=0.25,
            translate=0.05,
            erasing=0.0,
            fliplr=0.5,
            amp=True,
            deterministic=True,
            plots=True,
            save=True,
            save_period=args.save_period,
            workers=args.workers,
            device=args.device,
            seed=seed,
            project=str(local_root),
            name=run_name,
            exist_ok=True,
        )

    _finalize_phase_artifacts(
        local_run_dir, drive_run_dir, f"{args.tag} P2B (s{seed}, 768x576)"
    )


def run_eval_valid_seed(args: argparse.Namespace, seed: int) -> dict[str, Any]:
    """Evaluate the 2b weights of one seed on valid, pick the winner."""
    assert args.data_p2b is not None, "--data-p2b is required for eval_only"
    local_root = args.local_root.resolve()
    drive_root = args.drive_root.resolve() if args.drive_root else None
    run_name = f"{args.tag}_768_p2b_s{seed}"
    local_run_dir = local_root / run_name
    drive_run_dir = (drive_root / "runs" / run_name) if drive_root else None

    restore_run_from_drive(drive_run_dir, local_run_dir)
    p2b_best = local_run_dir / "weights/best.pt"
    p2b_last = local_run_dir / "weights/last.pt"
    candidates = []
    if p2b_best.exists():
        candidates.append(("p2_best", p2b_best))
    if p2b_last.exists():
        candidates.append(("p2_last", p2b_last))
    assert candidates, f"No checkpoints found in {local_run_dir / 'weights'}"

    val_scores: dict[str, Any] = {}
    for cname, wpath in candidates:
        res = eval_ppe_rect_576x768(
            wpath,
            args.data_p2b,
            split="val",
            workers=min(args.workers, 2),
            device=args.device,
        )
        val_scores[cname] = res
        print(
            f"[STAGE2_VAL s{seed}] {cname}: AP50-95={res['map50_95']:.4f} "
            f"Safety={res['safety']} AP_S={res['AP_S']}",
            flush=True,
        )

    winner_name = max(
        val_scores.keys(),
        key=lambda k: (
            val_scores[k]["map50_95"],
            val_scores[k]["safety"] or -1.0,
        ),
    )
    winner_pt = p2b_best if winner_name == "p2_best" else p2b_last
    winner_metrics = val_scores[winner_name]

    # Ultralytics val diagnostic plots (PR, F1, confusion, val_batch)
    YOLO(str(winner_pt)).val(
        data=str(args.data_p2b),
        split="val",
        imgsz=768,
        rect=True,
        batch=min(args.batch, 32),
        conf=0.001,
        iou=0.7,
        max_det=300,
        save_json=True,
        plots=True,
        project=str(local_run_dir),
        name="eval_valid_plots",
        exist_ok=True,
        workers=args.workers,
        device=args.device,
    )

    per_cls = winner_metrics.get("per_class_ap50_95", {})
    if per_cls:
        plot_per_class_ap(
            per_cls,
            local_run_dir / "paper_figures",
            stem="fig_per_class_ap_valid",
            title=(
                f"{args.tag} 768x576 Valid Per-Class AP "
                f"(s{seed}, {winner_name})"
            ),
            highlight={"NoHelmet", "NoVest"},
            ref_mean=("mAP50-95", winner_metrics["map50_95"]),
        )

    sel_payload = {
        "seed": seed,
        "tag": args.tag,
        "winner_name": winner_name,
        "winner_pt": str(winner_pt),
        "scores": val_scores,
    }
    sel_json = local_run_dir / "val_selection.json"
    atomic_write_json(sel_json, sel_payload)
    write_artifact_manifest(
        local_run_dir, local_run_dir / "artifact_manifest.json"
    )

    for root_base in (
        [local_root, drive_root] if drive_root is not None else [local_root]
    ):
        exp_dir = root_base / f"export_ready/{args.tag}_768_p2_s{seed}"
        atomic_copy_file(winner_pt, exp_dir / "best.pt")
        atomic_copy_file(sel_json, exp_dir / "val_selection.json")

    sync_run_to_drive(local_run_dir, drive_run_dir, keep_last_backup=True)
    return sel_payload


def _aggregate_3seed_valid(
    args: argparse.Namespace,
    seeds: list[int],
    selections: dict[int, dict[str, Any]],
) -> None:
    local_root = args.local_root.resolve()
    drive_root = args.drive_root.resolve() if args.drive_root else None
    out_dir = local_root / "results/stage2_ppe"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        selections[s]["scores"][selections[s]["winner_name"]] for s in seeds
    ]

    def ms(vals: list[float | None]) -> tuple[float | None, float | None]:
        clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
        if not clean:
            return None, None
        arr = np.asarray(clean, dtype=np.float64)
        return round(float(arr.mean()), 4), round(float(arr.std(ddof=0)), 4)

    metrics = {
        k: ms([r.get(k) for r in rows])
        for k in (
            "map50_95",
            "map50",
            "safety",
            "nohelmet",
            "novest",
            "AP_S",
            "AP_M",
            "AP_L",
            "coco_AP75",
        )
    }
    per_cls = {
        c: ms([r.get("per_class_ap50_95", {}).get(c) for r in rows])
        for c in CLASSES
    }

    summary = {
        "tag": args.tag,
        "seeds": seeds,
        "winners_on_valid": {
            f"s{s}": selections[s]["winner_name"] for s in seeds
        },
        "per_seed": {
            f"s{s}": selections[s]["scores"][selections[s]["winner_name"]]
            for s in seeds
        },
        "aggregate_mean_std": metrics,
        "per_class_mean_std": per_cls,
    }
    atomic_write_json(out_dir / "summary_3seed_fp32_valid.json", summary)

    # 3-seed per-class error-bar plot
    valid_cls = [c for c in CLASSES if per_cls[c][0] is not None]
    if valid_cls:
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        means = [per_cls[c][0] for c in valid_cls]
        stds = [per_cls[c][1] or 0.0 for c in valid_cls]
        colors = [
            "#d62728" if c in {"NoHelmet", "NoVest"} else "#4477AA"
            for c in valid_cls
        ]
        x = np.arange(len(valid_cls))
        bars = ax.bar(
            x,
            means,
            yerr=stds,
            capsize=3,
            width=0.58,
            color=colors,
            edgecolor="black",
            linewidth=0.6,
        )
        for b, m_val, s_val in zip(bars, means, stds, strict=False):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                m_val + s_val + 0.012,
                f"{m_val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(valid_cls, fontsize=8.5, rotation=15, ha="right")
        ax.set_ylim(
            0.0,
            min(
                1.05,
                max(m + s for m, s in zip(means, stds, strict=False)) + 0.14,
            ),
        )
        ax.set_ylabel("FP32 AP50-95 (576x768 valid)")
        ax.set_title(
            f"{args.tag}: {len(seeds)}-Seed Valid Per-Class AP50-95",
            fontsize=10,
        )
        _style_ax(ax)
        ax.grid(axis="x", visible=False)
        fig.tight_layout()
        _save_fig_dual(
            fig, out_dir / "paper_figures", "fig_3seed_valid_per_class"
        )

    lines = [
        f"# Stage 2 FP32 Valid Summary (`{args.tag}`, seeds={seeds})",
        "",
        f"- Valid winners: `{summary['winners_on_valid']}`",
        "",
        "## 1. Aggregate `ppe_6class_4x3/valid` Metrics "
        "(Exact 576x768 Original-Space COCOeval)",
        "",
        "| Seed | Winner | AP50-95 | AP50 | Safety AP | NoHelmet | NoVest "
        "| AP_S (orig) | AP75 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in seeds:
        r = summary["per_seed"][f"s{s}"]
        lines.append(
            f"| s{s} | {selections[s]['winner_name']} | {r['map50_95']} "
            f"| {r['map50']} | {r['safety']} "
            f"| {r['nohelmet']} | {r['novest']} | {r['AP_S']} "
            f"| {r['coco_AP75']} |"
        )
    lines.append(
        "| **Mean +- Std** | - "
        f"| **{metrics['map50_95'][0]} +- {metrics['map50_95'][1]}** "
        f"| **{metrics['map50'][0]} +- {metrics['map50'][1]}** "
        f"| **{metrics['safety'][0]} +- {metrics['safety'][1]}** "
        f"| **{metrics['nohelmet'][0]} +- {metrics['nohelmet'][1]}** "
        f"| **{metrics['novest'][0]} +- {metrics['novest'][1]}** "
        f"| **{metrics['AP_S'][0]} +- {metrics['AP_S'][1]}** "
        f"| **{metrics['coco_AP75'][0]} +- {metrics['coco_AP75'][1]}** |"
    )
    lines.extend(
        [
            "",
            "## 2. Per-Class Mean +- Std (`AP50-95` on valid)",
            "",
            "| Class | Mean +- Std |",
            "|---|---:|",
        ]
    )
    lines.extend(
        f"| {c} | {per_cls[c][0]} +- {per_cls[c][1]} |" for c in CLASSES
    )

    atomic_write_text(
        out_dir / "summary_3seed_fp32_valid.md", "\n".join(lines) + "\n"
    )
    write_artifact_manifest(out_dir, out_dir / "artifact_manifest.json")

    if drive_root is not None:
        sync_run_to_drive(
            out_dir, drive_root / "results/stage2_ppe", keep_last_backup=False
        )
    print(
        f"[STAGE2_SUMMARY_OK] {out_dir / 'summary_3seed_fp32_valid.md'}",
        flush=True,
    )


def _spawn_phase(args: argparse.Namespace, phase: str, seed: int) -> None:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--phase",
        phase,
        "--seeds",
        str(seed),
        "--yaml",
        str(args.yaml),
        "--epochs-p2a",
        str(args.epochs_p2a),
        "--epochs-p2b",
        str(args.epochs_p2b),
        "--batch",
        str(args.batch),
        "--workers",
        str(args.workers),
        "--save-period",
        str(args.save_period),
        "--device",
        str(args.device),
        "--tag",
        str(args.tag),
        "--local-root",
        str(args.local_root),
    ]
    if args.pretrained is not None:
        cmd.extend(["--pretrained", str(args.pretrained)])
    if args.data_p2a is not None:
        cmd.extend(["--data-p2a", str(args.data_p2a)])
    if args.data_p2b is not None:
        cmd.extend(["--data-p2b", str(args.data_p2b)])
    if args.drive_root is not None:
        cmd.extend(["--drive-root", str(args.drive_root)])
    subprocess.run(cmd, check=True)


def main() -> None:
    """Run the phases and seeds asked for, each in its own process."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--pretrained", type=Path, default=None)
    parser.add_argument("--data-p2a", type=Path, default=None)
    parser.add_argument("--data-p2b", type=Path, default=None)
    parser.add_argument(
        "--yaml", type=Path, default=CUR_DIR / "yamls/ANC1_Slim_ppe6.yaml"
    )
    parser.add_argument("--epochs-p2a", type=int, default=100)
    parser.add_argument("--epochs-p2b", type=int, default=20)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--save-period", type=int, default=25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--tag", default="ANC1_Slim_coco300")
    parser.add_argument(
        "--local-root", type=Path, default=Path("/content/runs")
    )
    parser.add_argument("--drive-root", type=Path, default=None)
    parser.add_argument(
        "--phase", choices=["both", "2a", "2b", "eval_only"], default="both"
    )
    args = parser.parse_args()

    if args.phase == "both":
        for s in args.seeds:
            _spawn_phase(args, "2a", s)
            _spawn_phase(args, "2b", s)
            _spawn_phase(args, "eval_only", s)
        selections = {}
        local_root = args.local_root.resolve()
        for s in args.seeds:
            sel_p = (
                local_root / f"{args.tag}_768_p2b_s{s}" / "val_selection.json"
            )
            selections[s] = json.loads(sel_p.read_text(encoding="utf-8"))
        _aggregate_3seed_valid(args, list(args.seeds), selections)
    elif args.phase == "2a":
        for s in args.seeds:
            run_phase_2a(args, s)
    elif args.phase == "2b":
        for s in args.seeds:
            run_phase_2b(args, s)
    elif args.phase == "eval_only":
        selections = {}
        for s in args.seeds:
            selections[s] = run_eval_valid_seed(args, s)
        _aggregate_3seed_valid(args, list(args.seeds), selections)


if __name__ == "__main__":
    main()
