"""Stage 1: crash-safe COCO2017 pretraining of ANC1_Slim (nc=80).

Standard YOLO recipe (SGD lr0 0.01, 300 epochs, close_mosaic 10).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))

from colab_utils import (  # noqa: E402
    append_session_log,
    atomic_copy_file,
    atomic_write_json,
    atomic_write_text,
    inspect_checkpoint_state,
    plot_paper_training_curves,
    plot_per_class_ap,
    restore_run_from_drive,
    run_official_coco_eval,
    sync_run_to_drive,
    verify_anc1_slim_arch,
    write_artifact_manifest,
    write_env_manifest,
)


def _resolve_anno_json(
    data_yaml: Path, explicit_anno: Path | None
) -> Path | None:
    if explicit_anno is not None:
        return explicit_anno if explicit_anno.exists() else None
    import yaml

    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    raw_path = cfg.get("path", ".")
    p = Path(raw_path)
    base = p.resolve() if p.is_absolute() else (data_yaml.parent / p).resolve()
    cand = base / "annotations/instances_val2017.json"
    return cand if cand.exists() else None


def _write_coco_report(
    metrics: dict[str, Any], out_md: Path, out_json: Path
) -> None:
    atomic_write_json(out_json, metrics)
    official = metrics.get("official_coco", {})
    summ = official.get("summary", {})
    per_cls = official.get("per_class_ap50_95", {})

    lines = [
        f"# Stage 1 COCO2017 Pretraining Report (`{metrics['run_name']}`)",
        "",
        f"- Target epochs: `{metrics['epochs']}`, "
        f"Image size: `{metrics['imgsz']}x{metrics['imgsz']}`, "
        f"Seed: `{metrics['seed']}`",
        f"- Best weights: `{metrics['best_pt']}`",
        "",
        "## 1. Official COCO `val2017` Summary (`pycocotools`)",
        "",
        "| Metric | AP50-95 | AP50 | AP75 | AP_S | AP_M | AP_L | AR100 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| ANC1_Slim (`val2017`) | {summ.get('AP')} "
            f"| {summ.get('AP50')} | {summ.get('AP75')} "
            f"| {summ.get('AP_S')} | {summ.get('AP_M')} "
            f"| {summ.get('AP_L')} | {summ.get('AR100')} |"
        ),
        "",
        "- Ultralytics `val`: "
        f"`mAP50-95={metrics.get('ultralytics_map50_95')}`, "
        f"`mAP50={metrics.get('ultralytics_map50')}`",
        f"- `person` class AP50-95: `{per_cls.get('person')}`",
    ]

    valid_cls = sorted(
        [(k, v) for k, v in per_cls.items() if v is not None],
        key=lambda kv: kv[1],
        reverse=True,
    )
    if valid_cls:
        lines.extend(
            [
                "",
                "## 2. Top-10 and Bottom-10 COCO Classes (`AP50-95`)",
                "",
                "| Rank | Class | AP50-95 |",
                "|---:|---|---:|",
            ]
        )
        for i, (cname, ap) in enumerate(valid_cls[:10], 1):
            lines.append(f"| Top {i} | {cname} | {ap:.4f} |")
        for i, (cname, ap) in enumerate(reversed(valid_cls[-10:]), 1):
            lines.append(f"| Bottom {i} | {cname} | {ap:.4f} |")

    atomic_write_text(out_md, "\n".join(lines) + "\n")


def _finalize_stage1_artifacts(
    args: argparse.Namespace,
    local_root: Path,
    local_run_dir: Path,
    drive_root: Path | None,
    drive_run_dir: Path | None,
) -> None:
    best_pt = local_run_dir / "weights/best.pt"
    last_pt = local_run_dir / "weights/last.pt"
    if not best_pt.exists():
        best_pt = last_pt
    assert best_pt.exists(), (
        f"Missing Stage 1 weights in {local_run_dir / 'weights'}"
    )

    close_ep = (
        args.epochs - args.close_mosaic if args.close_mosaic > 0 else None
    )
    results_csv = local_run_dir / "results.csv"
    paper_fig_dir = local_run_dir / "paper_figures"
    if results_csv.exists():
        plot_paper_training_curves(
            results_csv,
            paper_fig_dir,
            title_prefix=f"ANC1_Slim COCO2017 ({args.epochs}ep)",
            close_mosaic_epoch=close_ep,
        )

    metrics_json = local_run_dir / "coco_val2017_metrics.json"
    eval_dir = local_run_dir / "eval_coco_val2017"
    if not metrics_json.exists():
        val_batch = min(int(args.batch), 64)
        model = YOLO(str(best_pt))
        val_res = model.val(
            data=str(args.data),
            split="val",
            imgsz=args.imgsz,
            batch=val_batch,
            conf=0.001,
            iou=0.7,
            max_det=300,
            save_json=True,
            plots=True,
            project=str(local_run_dir),
            name="eval_coco_val2017",
            exist_ok=True,
            workers=args.workers,
            device=args.device,
        )
        pred_json = eval_dir / "predictions.json"
        anno_json = _resolve_anno_json(args.data, args.anno_json)

        official_coco: dict[str, Any] = {}
        if anno_json is not None:
            official_coco = run_official_coco_eval(pred_json, anno_json)
            per_cls = official_coco.get("per_class_ap50_95", {})
            ap_mean = official_coco.get("summary", {}).get("AP")
            if per_cls:
                plot_per_class_ap(
                    {k: v for k, v in per_cls.items() if v is not None},
                    paper_fig_dir,
                    stem="fig_per_class_ap_coco80",
                    title=(
                        "ANC1_Slim COCO val2017 Per-Class AP50-95 "
                        f"({args.epochs}ep)"
                    ),
                    highlight={"person"},
                    ref_mean=("COCO AP", float(ap_mean))
                    if ap_mean is not None
                    else None,
                )

        metrics_payload = {
            "run_name": args.name,
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "seed": args.seed,
            "best_pt": str(best_pt),
            "last_pt": str(last_pt) if last_pt.exists() else None,
            "ultralytics_map50_95": round(float(val_res.box.map), 4),
            "ultralytics_map50": round(float(val_res.box.map50), 4),
            "official_coco": official_coco,
        }
        _write_coco_report(
            metrics_payload,
            local_run_dir / "coco_val2017_report.md",
            metrics_json,
        )

    # Copy to export_ready on local and Drive
    for root_base in (
        [local_root, drive_root] if drive_root is not None else [local_root]
    ):
        exp_dir = root_base / "export_ready/stage1_coco"
        atomic_copy_file(best_pt, exp_dir / "best.pt")
        if last_pt.exists():
            atomic_copy_file(last_pt, exp_dir / "last.pt")
        if metrics_json.exists():
            atomic_copy_file(
                metrics_json, exp_dir / "coco_val2017_metrics.json"
            )
        if (local_run_dir / "coco_val2017_report.md").exists():
            atomic_copy_file(
                local_run_dir / "coco_val2017_report.md",
                exp_dir / "coco_val2017_report.md",
            )

    atomic_write_text(
        local_run_dir / ".COMPLETE", f"complete\nweights={best_pt}\n"
    )
    write_artifact_manifest(
        local_run_dir, local_run_dir / "artifact_manifest.json"
    )
    sync_stats = sync_run_to_drive(
        local_run_dir, drive_run_dir, keep_last_backup=True
    )
    print(f"[STAGE1_FINALIZED] synced_to_drive={sync_stats}", flush=True)


# Long function kept as it ran on Colab (record of the run code)
def main() -> None:  # noqa: PLR0915
    """Run or resume stage 1, then evaluate and export."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--yaml", type=Path, default=CUR_DIR / "yamls/ANC1_Slim_coco80.yaml"
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--close-mosaic", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--save-period", type=int, default=25)
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--local-root", type=Path, default=Path("/content/runs")
    )
    parser.add_argument("--drive-root", type=Path, default=None)
    parser.add_argument("--name", default="ANC1_Slim_coco300")
    parser.add_argument("--anno-json", type=Path, default=None)
    parser.add_argument("--stop-after-epoch", type=int, default=None)
    args = parser.parse_args()

    local_root = args.local_root.resolve()
    local_run_dir = local_root / args.name
    drive_root = args.drive_root.resolve() if args.drive_root else None
    drive_run_dir = (drive_root / "runs" / args.name) if drive_root else None

    restore_state = restore_run_from_drive(drive_run_dir, local_run_dir)
    ckpt_state, ckpt_path, ckpt_epoch = inspect_checkpoint_state(
        local_run_dir, args.epochs
    )
    print(
        f"[STAGE1_INIT] restore={restore_state} state={ckpt_state} "
        f"ckpt={ckpt_path} epoch={ckpt_epoch}",
        flush=True,
    )

    if ckpt_state == "complete":
        print(
            f"[STAGE1_SKIP] Run already complete: {local_run_dir}", flush=True
        )
        _finalize_stage1_artifacts(
            args, local_root, local_run_dir, drive_root, drive_run_dir
        )
        return

    close_ep = (
        args.epochs - args.close_mosaic if args.close_mosaic > 0 else None
    )

    def on_train_start(trainer: DetectionTrainer) -> None:
        verify_anc1_slim_arch(trainer.model, expected_nc=80)
        opt_name = type(trainer.optimizer).__name__
        assert opt_name == "SGD", f"Expected SGD optimizer, got {opt_name}"
        lr0 = float(trainer.optimizer.param_groups[0]["lr"])
        write_env_manifest(
            local_run_dir / "env_manifest.json",
            {
                "stage": "stage1_coco",
                "mode": ckpt_state,
                "epochs": args.epochs,
                "batch": args.batch,
                "imgsz": args.imgsz,
                "seed": args.seed,
            },
        )
        append_session_log(
            local_run_dir / "sessions_history.jsonl",
            {
                "stage": "stage1_coco",
                "mode": ckpt_state,
                "resume_epoch": ckpt_epoch,
                "target_epochs": args.epochs,
                "batch": args.batch,
            },
        )
        print(
            f"[STAGE1_ASSERT_OK] mode={ckpt_state} opt={opt_name} "
            f"lr={lr0:.6f} batch={trainer.batch_size} "
            f"imgsz={trainer.args.imgsz} epochs={trainer.epochs}",
            flush=True,
        )

    def on_fit_epoch_end(trainer: DetectionTrainer) -> None:
        ep_done = min(int(trainer.epoch) + 1, int(trainer.epochs))
        should_stop = bool(
            args.stop_after_epoch and ep_done >= args.stop_after_epoch
        )
        if ep_done % 10 == 0 or ep_done >= args.epochs or should_stop:
            csv_p = local_run_dir / "results.csv"
            if csv_p.exists():
                plot_paper_training_curves(
                    csv_p,
                    local_run_dir / "paper_figures",
                    title_prefix=f"ANC1_Slim COCO2017 ({args.epochs}ep)",
                    close_mosaic_epoch=close_ep,
                )
        sync_stats = sync_run_to_drive(
            local_run_dir, drive_run_dir, keep_last_backup=True
        )
        print(
            f"[STAGE1_EPOCH_SYNC] epoch={ep_done}/{trainer.epochs} "
            f"copied={sync_stats['copied']} skipped={sync_stats['skipped']}",
            flush=True,
        )
        if should_stop:
            print(
                f"[STAGE1_STOP_HOOK] Cleanly stopped after epoch {ep_done}",
                flush=True,
            )
            raise SystemExit(0)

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
            data=str(args.data),
            save_dir=str(local_run_dir),
            batch=args.batch,
            imgsz=args.imgsz,
            close_mosaic=args.close_mosaic,
            workers=args.workers,
            save_period=args.save_period,
            patience=args.epochs,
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
            data=str(args.data),
            epochs=args.epochs,
            patience=args.epochs,
            batch=args.batch,
            nbs=64,
            imgsz=args.imgsz,
            rect=False,
            mosaic=1.0,
            close_mosaic=args.close_mosaic,
            mixup=0.0,
            scale=0.5,
            translate=0.1,
            fliplr=0.5,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            optimizer="SGD",
            lr0=0.01,
            lrf=0.01,
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=3.0,
            warmup_momentum=0.8,
            warmup_bias_lr=0.1,
            amp=True,
            deterministic=True,
            pretrained=False,
            plots=True,
            save=True,
            save_period=args.save_period,
            workers=args.workers,
            device=args.device,
            seed=args.seed,
            project=str(local_root),
            name=args.name,
            exist_ok=True,
        )

    _finalize_stage1_artifacts(
        args, local_root, local_run_dir, drive_root, drive_run_dir
    )
    print(
        f"STAGE1_COMPLETE | best={local_run_dir / 'weights/best.pt'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
