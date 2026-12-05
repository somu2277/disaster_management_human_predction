"""Phase 4: Train YOLOv8s building detector (damage-service Stage A)."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import torch
import yaml
from ultralytics import YOLO

from ml.data.common import IMAGE_EXTENSIONS, REPO_ROOT
from ml.training.common import (
    atomic_copy,
    build_yolo_smoke_subset,
    mark_yolo_stage_done,
    prepare_yolo_resume,
    resolve_device,
    restore_completed_outputs,
    save_completed_outputs,
    save_run_metadata,
    seed_everything,
    sync_yolo_stage_to_checkpoint_dir,
)


def _save_prediction_samples(
    model: YOLO,
    val_images_dir: Path,
    out_dir: Path,
    max_samples: int = 10,
    conf: float = 0.25,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs = sorted(
        p for p in val_images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )[:max_samples]
    saved: list[str] = []
    for img_path in imgs:
        results = model.predict(source=str(img_path), conf=conf, verbose=False)
        plotted = results[0].plot() if results else cv2.imread(str(img_path))
        if plotted is not None:
            dest = out_dir / f"pred_{img_path.stem}.jpg"
            cv2.imwrite(str(dest), plotted)
            saved.append(dest.relative_to(REPO_ROOT).as_posix())
    return saved


def train_building_detector(
    config_path: Path,
    force_smoke: bool = False,
    resume: bool = False,
    checkpoint_dir: Path | None = None,
    epochs_override: int | None = None,
    imgsz_override: int | None = None,
    batch_override: int | None = None,
) -> dict[str, object]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)

    has_cuda = torch.cuda.is_available()
    is_smoke = force_smoke or (not has_cuda and bool(cfg.get("smoke_test", {}).get("enabled_on_cpu", True)))
    device = resolve_device(str(cfg.get("device", "auto")))

    out_dir = REPO_ROOT / cfg["output_dir"]
    report_dir = REPO_ROOT / cfg["report_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    if resume and checkpoint_dir is not None:
        restored = restore_completed_outputs(checkpoint_dir, out_dir, report_dir, ("best.pt",), is_smoke)
        if restored is not None:
            return restored

    data_yaml = REPO_ROOT / cfg["data_yaml"]
    if is_smoke:
        smoke_cfg = cfg["smoke_test"]
        epochs = int(smoke_cfg.get("epochs", 1))
        imgsz = int(smoke_cfg.get("imgsz", 640))
        batch = int(smoke_cfg.get("batch", 4))
        max_samples = int(smoke_cfg.get("max_samples", 50))
        subset_dir = REPO_ROOT / "data" / "processed" / "_smoke_xbd_buildings"
        data_yaml = build_yolo_smoke_subset(data_yaml, subset_dir, max_samples=max_samples, seed=seed)
        print(
            f"[building_detector] No CUDA GPU -> CPU smoke test ({max_samples} max samples, {epochs} epoch)",
            flush=True,
        )
    else:
        epochs = int(epochs_override) if epochs_override is not None else int(cfg.get("epochs", 50))
        imgsz = int(imgsz_override) if imgsz_override is not None else int(cfg.get("imgsz", 1024))
        batch = int(batch_override) if batch_override is not None else int(cfg.get("batch", 8))

    run_project = REPO_ROOT / cfg.get("project", "runs/building_detector")
    run_name = f"{cfg.get('name', 'train')}{'_smoke' if is_smoke else ''}"
    local_stage_dir = run_project / run_name
    ckpt_stage_dir = (checkpoint_dir / run_name) if checkpoint_dir is not None else None

    stage_done = False
    resume_or_best: Path | None = None
    if resume:
        stage_done, resume_or_best = prepare_yolo_resume(local_stage_dir, ckpt_stage_dir)

    if stage_done and resume_or_best is not None:
        best_src = resume_or_best
    else:
        if resume and resume_or_best is not None:
            model = YOLO(str(resume_or_best))
            if ckpt_stage_dir is not None:
                model.add_callback(
                    "on_fit_epoch_end",
                    lambda trainer, d=ckpt_stage_dir: sync_yolo_stage_to_checkpoint_dir(trainer, d),
                )
            model.train(
                resume=str(resume_or_best),
                data=str(data_yaml),
                imgsz=imgsz,
                batch=batch,
                device=device,
                workers=0 if not has_cuda else 2,
            )
        else:
            model_weights = REPO_ROOT / ".cache" / "ultralytics" / str(cfg.get("model", "yolov8s.pt"))
            model_source = str(model_weights) if model_weights.is_file() else str(cfg.get("model", "yolov8s.pt"))
            model = YOLO(model_source)
            if ckpt_stage_dir is not None:
                model.add_callback(
                    "on_fit_epoch_end",
                    lambda trainer, d=ckpt_stage_dir: sync_yolo_stage_to_checkpoint_dir(trainer, d),
                )
            model.train(
                data=str(data_yaml),
                epochs=epochs,
                imgsz=imgsz,
                batch=batch,
                patience=int(cfg.get("patience", 10)),
                amp=bool(cfg.get("amp", True)) and has_cuda,
                device=device,
                seed=seed,
                project=str(run_project),
                name=run_name,
                exist_ok=True,
                workers=0 if not has_cuda else 2,
            )

        trainer_dir = Path(model.trainer.save_dir)
        best_src = trainer_dir / "weights" / "best.pt"
        if not best_src.is_file():
            best_src = trainer_dir / "weights" / "last.pt"
        mark_yolo_stage_done(ckpt_stage_dir, best_src)

    best_dst = out_dir / "best.pt"
    atomic_copy(best_src, best_dst)

    # Copy PR curve if generated by Ultralytics
    pr_copied = None
    for pr_name in ("BoxPR_curve.png", "PR_curve.png"):
        pr_src = local_stage_dir / pr_name
        if pr_src.is_file():
            pr_dst = report_dir / "pr_curve.png"
            shutil.copy2(pr_src, pr_dst)
            pr_copied = pr_dst.relative_to(REPO_ROOT).as_posix()
            break

    # Validate explicitly with best checkpoint
    best_model = YOLO(str(best_dst))
    val_res = best_model.val(data=str(data_yaml), imgsz=imgsz, batch=batch, device=device, workers=0)

    data_meta = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    val_img_dir = Path(data_meta["path"]) / data_meta["val"]
    sample_paths = _save_prediction_samples(best_model, val_img_dir, report_dir / "samples", max_samples=10)

    metrics = {
        "mAP50": round(float(val_res.box.map50), 4),
        "mAP50_95": round(float(val_res.box.map), 4),
        "precision": round(float(val_res.box.mp), 4),
        "recall": round(float(val_res.box.mr), 4),
        "epochs_run": epochs,
        "imgsz": imgsz,
        "device": device,
        "pr_curve_path": pr_copied,
        "sample_predictions": sample_paths,
        "status": "NOT TESTED (CPU smoke test only)" if is_smoke else "PASSED",
    }
    save_run_metadata(out_dir, cfg, metrics, is_smoke_test=is_smoke)
    save_run_metadata(report_dir, cfg, metrics, is_smoke_test=is_smoke)
    save_completed_outputs(checkpoint_dir, out_dir, ("best.pt",), is_smoke)
    print(f"[building_detector] Finished. Metrics: {metrics}", flush=True)
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Train YOLOv8s building detector.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "ml" / "training" / "configs" / "building_detector.yaml",
    )
    parser.add_argument("--smoke-test", action="store_true", help="Force <=50-sample CPU smoke test")
    parser.add_argument("--resume", action="store_true", help="Resume from last epoch or completed checkpoint")
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Directory for persistent per-epoch sync (e.g. Drive)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    args = parser.parse_args()
    train_building_detector(
        args.config,
        force_smoke=args.smoke_test,
        resume=args.resume,
        checkpoint_dir=args.checkpoint_dir,
        epochs_override=args.epochs,
        imgsz_override=args.imgsz,
        batch_override=args.batch,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
