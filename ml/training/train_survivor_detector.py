"""Phase 6: Two-stage YOLOv8s survivor detector (VisDrone -> SARD), threshold tuning, and tiled inference."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.ops as tv_ops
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


def _extract_val_metrics(val_res) -> dict[str, float]:
    return {
        "mAP50": round(float(val_res.box.map50), 4),
        "mAP50_95": round(float(val_res.box.map), 4),
        "precision": round(float(val_res.box.mp), 4),
        "recall": round(float(val_res.box.mr), 4),
    }


def _select_threshold_from_val(val_res, min_precision: float = 0.5, fallback: float = 0.25) -> dict[str, object]:
    """Select confidence threshold maximizing recall subject to precision >= min_precision."""
    try:
        curves = getattr(val_res.box, "curves_results", None) or []
        # Ultralytics curves_results[2] = [px, p_curve, ...], curves_results[3] = [px, r_curve, ...]
        if len(curves) >= 4:
            px = np.asarray(curves[2][0], dtype=float)
            p_vals = np.asarray(curves[2][1], dtype=float).mean(axis=0)
            r_vals = np.asarray(curves[3][1], dtype=float).mean(axis=0)
            valid = np.where(p_vals >= min_precision)[0]
            if len(valid) > 0:
                best_idx = valid[int(np.argmax(r_vals[valid]))]
                return {
                    "confidence_threshold": round(float(px[best_idx]), 4),
                    "val_precision_at_threshold": round(float(p_vals[best_idx]), 4),
                    "val_recall_at_threshold": round(float(r_vals[best_idx]), 4),
                    "rule": f"maximize recall subject to precision >= {min_precision}",
                    "used_fallback": False,
                }
    except Exception:  # noqa: BLE001
        pass

    return {
        "confidence_threshold": fallback,
        "val_precision_at_threshold": round(float(val_res.box.mp), 4),
        "val_recall_at_threshold": round(float(val_res.box.mr), 4),
        "rule": f"fallback={fallback} (precision never reached >= {min_precision} on val curve)",
        "used_fallback": True,
    }


def tiled_predict_image(
    model: YOLO,
    img_bgr: np.ndarray,
    conf: float = 0.25,
    tile_size: int = 640,
    overlap: float = 0.20,
    iou_threshold: float = 0.45,
) -> list[tuple[list[float], float]]:
    """SAHI-style sliced inference + NMS across overlapping image tiles."""
    h, w = img_bgr.shape[:2]
    if h <= tile_size and w <= tile_size:
        res = model.predict(source=img_bgr, conf=conf, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        return [(box.tolist(), float(c)) for box, c in zip(xyxy, confs, strict=True)]

    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    xs = list(range(0, max(1, w - tile_size + 1), stride))
    if not xs or xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))
    ys = list(range(0, max(1, h - tile_size + 1), stride))
    if not ys or ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))

    all_boxes: list[list[float]] = []
    all_scores: list[float] = []

    for y0 in ys:
        for x0 in xs:
            x1 = min(w, x0 + tile_size)
            y1 = min(h, y0 + tile_size)
            tile = img_bgr[y0:y1, x0:x1]
            res = model.predict(source=tile, conf=conf, verbose=False)[0]
            if res.boxes is None or len(res.boxes) == 0:
                continue
            for box, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), strict=True):
                all_boxes.append([
                    float(box[0] + x0),
                    float(box[1] + y0),
                    float(box[2] + x0),
                    float(box[3] + y0),
                ])
                all_scores.append(float(c))

    if not all_boxes:
        return []

    boxes_t = torch.tensor(all_boxes, dtype=torch.float32)
    scores_t = torch.tensor(all_scores, dtype=torch.float32)
    keep = tv_ops.nms(boxes_t, scores_t, iou_threshold).tolist()
    return [(all_boxes[i], all_scores[i]) for i in keep]


def _compare_tiled_vs_standard(
    model: YOLO,
    val_img_dir: Path,
    conf: float,
    tile_size: int,
    overlap: float,
    iou_threshold: float,
    max_images: int = 8,
) -> dict[str, object]:
    imgs = sorted(
        p for p in val_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )[:max_images]
    std_dets = 0
    tiled_dets = 0
    std_ms = []
    tiled_ms = []

    for img_p in imgs:
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        t0 = time.perf_counter()
        res = model.predict(source=img, conf=conf, verbose=False)[0]
        std_ms.append((time.perf_counter() - t0) * 1000.0)
        std_dets += 0 if res.boxes is None else len(res.boxes)

        t1 = time.perf_counter()
        t_res = tiled_predict_image(
            model, img, conf=conf, tile_size=tile_size, overlap=overlap, iou_threshold=iou_threshold
        )
        tiled_ms.append((time.perf_counter() - t1) * 1000.0)
        tiled_dets += len(t_res)

    return {
        "images_evaluated": len(std_ms),
        "confidence_threshold": conf,
        "standard_total_detections": std_dets,
        "tiled_total_detections": tiled_dets,
        "standard_avg_ms": round(float(np.mean(std_ms)), 2) if std_ms else 0.0,
        "tiled_avg_ms": round(float(np.mean(tiled_ms)), 2) if tiled_ms else 0.0,
    }


def _save_prediction_samples(
    model: YOLO,
    val_dirs: list[Path],
    out_dir: Path,
    conf: float,
    max_samples: int = 10,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs: list[Path] = []
    for d in val_dirs:
        if d.is_dir():
            imgs.extend(
                sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)[
                    : max_samples // len(val_dirs) + 1
                ]
            )
    imgs = imgs[:max_samples]
    saved: list[str] = []
    for img_path in imgs:
        res = model.predict(source=str(img_path), conf=conf, verbose=False)[0]
        plotted = res.plot()
        dest = out_dir / f"pred_{img_path.stem}.jpg"
        cv2.imwrite(str(dest), plotted)
        saved.append(dest.relative_to(REPO_ROOT).as_posix())
    return saved


def train_survivor_detector(
    config_path: Path,
    force_smoke: bool = False,
    resume: bool = False,
    checkpoint_dir: Path | None = None,
    stage1_epochs_override: int | None = None,
    stage2_epochs_override: int | None = None,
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
        restored = restore_completed_outputs(
            checkpoint_dir, out_dir, report_dir, ("best.pt", "config.json"), is_smoke
        )
        if restored is not None:
            return restored

    vis_yaml = REPO_ROOT / cfg["stage1"]["data_yaml"]
    sard_yaml = REPO_ROOT / cfg["stage2"]["data_yaml"]

    if is_smoke:
        smoke_cfg = cfg["smoke_test"]
        max_samples = int(smoke_cfg.get("max_samples", 50))
        epochs_s1 = int(smoke_cfg.get("epochs", 1))
        epochs_s2 = int(smoke_cfg.get("epochs", 1))
        imgsz = int(smoke_cfg.get("imgsz", 640))
        batch = int(smoke_cfg.get("batch", 4))
        vis_yaml = build_yolo_smoke_subset(
            vis_yaml,
            REPO_ROOT / "data" / "processed" / "_smoke_visdrone_person",
            max_samples=max_samples,
            seed=seed,
        )
        sard_yaml = build_yolo_smoke_subset(
            sard_yaml,
            REPO_ROOT / "data" / "processed" / "_smoke_sard_person",
            max_samples=max_samples,
            seed=seed,
        )
        print(
            f"[survivor_detector] No CUDA GPU -> CPU smoke test ({max_samples} max samples, 1 epoch/stage)",
            flush=True,
        )
    else:
        epochs_s1 = (
            int(stage1_epochs_override) if stage1_epochs_override is not None else int(cfg["stage1"]["epochs"])
        )
        epochs_s2 = (
            int(stage2_epochs_override) if stage2_epochs_override is not None else int(cfg["stage2"]["epochs"])
        )
        imgsz = int(imgsz_override) if imgsz_override is not None else int(cfg["stage1"]["imgsz"])
        batch = int(batch_override) if batch_override is not None else int(cfg["stage1"]["batch"])

    run_project = REPO_ROOT / "runs" / "survivor_detector"
    s1_name = "stage1_visdrone" + ("_smoke" if is_smoke else "")
    s2_name = "stage2_sard" + ("_smoke" if is_smoke else "")
    s1_local_dir = run_project / s1_name
    s2_local_dir = run_project / s2_name
    s1_ckpt_dir = (checkpoint_dir / s1_name) if checkpoint_dir is not None else None
    s2_ckpt_dir = (checkpoint_dir / s2_name) if checkpoint_dir is not None else None

    base_weights = REPO_ROOT / ".cache" / "ultralytics" / str(cfg.get("base_model", "yolov8s.pt"))
    base_src = str(base_weights) if base_weights.is_file() else str(cfg.get("base_model", "yolov8s.pt"))

    # Stage 1: VisDrone person
    s1_done = False
    s1_resume_or_best: Path | None = None
    if resume:
        s1_done, s1_resume_or_best = prepare_yolo_resume(s1_local_dir, s1_ckpt_dir)

    if s1_done and s1_resume_or_best is not None:
        s1_best = s1_resume_or_best
        print(f"[survivor_detector] Stage 1 already completed; using {s1_best}", flush=True)
    else:
        if resume and s1_resume_or_best is not None:
            stage1_model = YOLO(str(s1_resume_or_best))
            if s1_ckpt_dir is not None:
                stage1_model.add_callback(
                    "on_fit_epoch_end",
                    lambda trainer, d=s1_ckpt_dir: sync_yolo_stage_to_checkpoint_dir(trainer, d),
                )
            stage1_model.train(
                resume=str(s1_resume_or_best),
                data=str(vis_yaml),
                imgsz=imgsz,
                batch=batch,
                device=device,
                workers=0 if not has_cuda else 2,
            )
        else:
            stage1_model = YOLO(base_src)
            if s1_ckpt_dir is not None:
                stage1_model.add_callback(
                    "on_fit_epoch_end",
                    lambda trainer, d=s1_ckpt_dir: sync_yolo_stage_to_checkpoint_dir(trainer, d),
                )
            stage1_model.train(
                data=str(vis_yaml),
                epochs=epochs_s1,
                imgsz=imgsz,
                batch=batch,
                lr0=float(cfg["stage1"].get("lr0", 0.01)),
                patience=int(cfg["stage1"].get("patience", 8)),
                amp=has_cuda,
                device=device,
                seed=seed,
                project=str(run_project),
                name=s1_name,
                exist_ok=True,
                workers=0 if not has_cuda else 2,
            )
        s1_dir = Path(stage1_model.trainer.save_dir)
        s1_best = s1_dir / "weights" / "best.pt"
        if not s1_best.is_file():
            s1_best = s1_dir / "weights" / "last.pt"
        mark_yolo_stage_done(s1_ckpt_dir, s1_best)

    # Stage 2: SARD fine-tuning from Stage 1 weights
    s2_done = False
    s2_resume_or_best: Path | None = None
    if resume:
        s2_done, s2_resume_or_best = prepare_yolo_resume(s2_local_dir, s2_ckpt_dir)

    if s2_done and s2_resume_or_best is not None:
        s2_best = s2_resume_or_best
        print(f"[survivor_detector] Stage 2 already completed; using {s2_best}", flush=True)
    else:
        if resume and s2_resume_or_best is not None:
            stage2_model = YOLO(str(s2_resume_or_best))
            if s2_ckpt_dir is not None:
                stage2_model.add_callback(
                    "on_fit_epoch_end",
                    lambda trainer, d=s2_ckpt_dir: sync_yolo_stage_to_checkpoint_dir(trainer, d),
                )
            stage2_model.train(
                resume=str(s2_resume_or_best),
                data=str(sard_yaml),
                imgsz=imgsz,
                batch=batch,
                device=device,
                workers=0 if not has_cuda else 2,
            )
        else:
            stage2_model = YOLO(str(s1_best))
            if s2_ckpt_dir is not None:
                stage2_model.add_callback(
                    "on_fit_epoch_end",
                    lambda trainer, d=s2_ckpt_dir: sync_yolo_stage_to_checkpoint_dir(trainer, d),
                )
            stage2_model.train(
                data=str(sard_yaml),
                epochs=epochs_s2,
                imgsz=imgsz,
                batch=batch,
                lr0=float(cfg["stage2"].get("lr0", 0.002)),
                patience=int(cfg["stage2"].get("patience", 8)),
                amp=has_cuda,
                device=device,
                seed=seed,
                project=str(run_project),
                name=s2_name,
                exist_ok=True,
                workers=0 if not has_cuda else 2,
            )
        s2_dir = Path(stage2_model.trainer.save_dir)
        s2_best = s2_dir / "weights" / "best.pt"
        if not s2_best.is_file():
            s2_best = s2_dir / "weights" / "last.pt"
        mark_yolo_stage_done(s2_ckpt_dir, s2_best)

    final_best = out_dir / "best.pt"
    atomic_copy(s2_best, final_best)

    # Separate evaluations on VisDrone val and SARD val
    eval_model = YOLO(str(final_best))
    vis_val = eval_model.val(data=str(vis_yaml), imgsz=imgsz, batch=batch, device=device, workers=0)
    sard_val = eval_model.val(data=str(sard_yaml), imgsz=imgsz, batch=batch, device=device, workers=0)

    thr_cfg = cfg.get("threshold_tuning", {})
    thr_info = _select_threshold_from_val(
        sard_val,
        min_precision=float(thr_cfg.get("min_precision", 0.50)),
        fallback=float(thr_cfg.get("default_threshold", 0.25)),
    )
    chosen_conf = float(thr_info["confidence_threshold"])

    tiled_cfg = cfg.get("tiled_inference", {})
    vis_meta = yaml.safe_load(vis_yaml.read_text(encoding="utf-8"))
    sard_meta = yaml.safe_load(sard_yaml.read_text(encoding="utf-8"))
    vis_val_dir = Path(vis_meta["path"]) / vis_meta["val"]
    sard_val_dir = Path(sard_meta["path"]) / sard_meta["val"]

    tiled_cmp = _compare_tiled_vs_standard(
        eval_model,
        vis_val_dir,
        conf=chosen_conf,
        tile_size=int(tiled_cfg.get("tile_size", 640)),
        overlap=float(tiled_cfg.get("overlap", 0.20)),
        iou_threshold=float(tiled_cfg.get("iou_threshold", 0.45)),
    )
    (report_dir / "tiled_comparison.json").write_text(json.dumps(tiled_cmp, indent=2), encoding="utf-8")

    sample_paths = _save_prediction_samples(
        eval_model, [vis_val_dir, sard_val_dir], report_dir / "samples", conf=chosen_conf, max_samples=10
    )

    model_cfg = {
        "class_names": ["person"],
        "confidence_threshold": chosen_conf,
        "threshold_selection": thr_info,
        "tiled_inference": {
            "tile_size": int(tiled_cfg.get("tile_size", 640)),
            "overlap": float(tiled_cfg.get("overlap", 0.20)),
            "iou_threshold": float(tiled_cfg.get("iou_threshold", 0.45)),
        },
        "smoke_test": is_smoke,
    }
    (out_dir / "config.json").write_text(json.dumps(model_cfg, indent=2), encoding="utf-8")

    metrics = {
        "visdrone_val": _extract_val_metrics(vis_val),
        "sard_val": _extract_val_metrics(sard_val),
        "threshold_selection": thr_info,
        "tiled_vs_standard_val": tiled_cmp,
        "sample_predictions": sample_paths,
        "stage1_epochs": epochs_s1,
        "stage2_epochs": epochs_s2,
        "imgsz": imgsz,
        "status": "NOT TESTED (CPU smoke test only)" if is_smoke else "PASSED",
    }
    save_run_metadata(out_dir, cfg, metrics, is_smoke_test=is_smoke)
    save_run_metadata(report_dir, cfg, metrics, is_smoke_test=is_smoke)
    save_completed_outputs(checkpoint_dir, out_dir, ("best.pt", "config.json"), is_smoke)
    print(f"[survivor_detector] Finished. Metrics: {metrics}", flush=True)
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Train two-stage YOLOv8s survivor detector.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "ml" / "training" / "configs" / "survivor_detector.yaml",
    )
    parser.add_argument("--smoke-test", action="store_true", help="Force <=50-sample CPU smoke test")
    parser.add_argument("--resume", action="store_true", help="Resume from last epoch or completed checkpoint")
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Directory for persistent per-epoch sync (e.g. Drive)")
    parser.add_argument("--stage1-epochs", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    args = parser.parse_args()
    train_survivor_detector(
        args.config,
        force_smoke=args.smoke_test,
        resume=args.resume,
        checkpoint_dir=args.checkpoint_dir,
        stage1_epochs_override=args.stage1_epochs,
        stage2_epochs_override=args.stage2_epochs,
        imgsz_override=args.imgsz,
        batch_override=args.batch,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
