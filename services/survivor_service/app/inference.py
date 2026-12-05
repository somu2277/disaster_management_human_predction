"""Aerial person/survivor detection pipeline with optional SAHI-style tiled inference."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.ops as tv_ops
from fastapi import HTTPException
from PIL import Image
from ultralytics import YOLO

from disaster_shared import (
    ImageValidationError,
    ModelVersionInfo,
    SurvivorDetection,
    SurvivorDetectResponse,
    sha256_short,
    validate_and_open_image,
)


def validate_and_load_image(
    raw_bytes: bytes,
    max_bytes: int = 25 * 1024 * 1024,
    max_side: int = 8000,
) -> Image.Image:
    """Validate uploaded bytes via shared helper and convert failures into HTTPException."""
    try:
        img, _ = validate_and_open_image(raw_bytes, max_bytes=max_bytes, max_side=max_side)
        return img
    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


def tiled_yolo_detect(
    model: YOLO,
    img_bgr: np.ndarray,
    conf: float,
    tile_size: int = 640,
    overlap: float = 0.20,
    iou_threshold: float = 0.45,
    classes: list[int] | None = None,
) -> list[tuple[list[float], float]]:
    """Run sliced tile inference and merge boxes via torchvision NMS."""
    allowed_cls = set(classes) if classes is not None else {0}
    h, w = img_bgr.shape[:2]
    if h <= tile_size and w <= tile_size:
        res = model.predict(source=img_bgr, conf=conf, classes=list(allowed_cls), verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []
        cls_vals = (
            res.boxes.cls.cpu().numpy().tolist()
            if getattr(res.boxes, "cls", None) is not None
            else [0.0] * len(res.boxes)
        )
        out: list[tuple[list[float], float]] = []
        for box, c, cls_id in zip(
            res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), cls_vals, strict=True
        ):
            if int(cls_id) in allowed_cls:
                out.append((box.tolist(), float(c)))
        return out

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
            res = model.predict(source=tile, conf=conf, classes=list(allowed_cls), verbose=False)[0]
            if res.boxes is None or len(res.boxes) == 0:
                continue
            cls_vals = (
                res.boxes.cls.cpu().numpy().tolist()
                if getattr(res.boxes, "cls", None) is not None
                else [0.0] * len(res.boxes)
            )
            for box, c, cls_id in zip(
                res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), cls_vals, strict=True
            ):
                if int(cls_id) not in allowed_cls:
                    continue
                all_boxes.append(
                    [
                        float(box[0] + x0),
                        float(box[1] + y0),
                        float(box[2] + x0),
                        float(box[3] + y0),
                    ]
                )
                all_scores.append(float(c))

    if not all_boxes:
        return []

    keep = tv_ops.nms(
        torch.tensor(all_boxes, dtype=torch.float32),
        torch.tensor(all_scores, dtype=torch.float32),
        iou_threshold,
    ).tolist()
    return [(all_boxes[i], all_scores[i]) for i in keep]


class SurvivorPipeline:
    """YOLOv8 person/survivor detector."""

    def __init__(
        self,
        weights_path: Path,
        config_path: Path,
        tiled_inference: bool = False,
        mock_mode: bool = False,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.config_path = Path(config_path)
        self.tiled_inference = tiled_inference
        self.mock_mode = mock_mode

        self.model: YOLO | None = None
        self.model_loaded = False
        self.class_names: list[str] = ["person"]
        self.filter_classes: list[int] = [0]
        self.conf_threshold = 0.25
        self.tile_size = 640
        self.tile_overlap = 0.20
        self.tile_iou = 0.45
        self.model_version = "unknown"
        self.model_info = ModelVersionInfo(
            model_name="unknown",
            checkpoint_hash="missing",
            training_date="unknown",
            class_names=self.class_names,
        )

    def load(self) -> None:
        """Load checkpoint and threshold config at startup unless MOCK_MODE=true."""
        if self.mock_mode:
            self.model_loaded = False
            self.model_version = "mock-yolov8s-survivor"
            self.model_info = ModelVersionInfo(
                model_name=self.model_version,
                checkpoint_hash="mock",
                training_date="mock",
                class_names=self.class_names,
            )
            return

        if not self.config_path.is_file():
            raise RuntimeError(
                f"Cannot start survivor-service with MOCK_MODE=false; missing files: {[str(self.weights_path), str(self.config_path)]}"
            )

        cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.class_names = list(cfg.get("class_names", ["person"]))
        self.filter_classes = [int(c) for c in cfg.get("classes", [0])]
        self.conf_threshold = float(cfg.get("confidence_threshold", 0.25))
        tiled = cfg.get("tiled_inference", {})
        self.tile_size = int(tiled.get("tile_size", 640))
        self.tile_overlap = float(tiled.get("overlap", 0.20))
        self.tile_iou = float(tiled.get("iou_threshold", 0.45))

        resolved_weights = self.weights_path
        if not resolved_weights.is_file() and cfg.get("weights_path"):
            repo_root = Path(__file__).resolve().parents[3]
            cand = Path(str(cfg["weights_path"]))
            if not cand.is_absolute():
                cand = repo_root / cand
            if cand.is_file():
                resolved_weights = cand

        if not resolved_weights.is_file():
            raise RuntimeError(
                f"Cannot start survivor-service with MOCK_MODE=false; missing files: {[str(resolved_weights)]}"
            )

        self.model = YOLO(str(resolved_weights))
        self.model_loaded = True

        ckpt_hash = sha256_short(resolved_weights)
        provenance = str(cfg.get("provenance", ""))
        is_coco_pretrained = "coco" in provenance.lower() or resolved_weights.name == "yolov8s.pt"
        smoke_tag = "-smoke" if cfg.get("smoke_test", False) else ""
        if is_coco_pretrained:
            self.model_version = f"yolov8s-coco-pretrained-person-{ckpt_hash}{smoke_tag}"
            model_label = f"yolov8s-coco-pretrained{smoke_tag}"
        else:
            self.model_version = f"yolov8s-survivor-{ckpt_hash}{smoke_tag}"
            model_label = f"yolov8s-survivor{smoke_tag}"

        metrics_file = resolved_weights.parent / "metrics.json"
        if not metrics_file.is_file():
            metrics_file = self.config_path.parent / "metrics.json"
        train_date = provenance if is_coco_pretrained and provenance else "unknown"
        if not is_coco_pretrained and metrics_file.is_file():
            train_date = str(json.loads(metrics_file.read_text(encoding="utf-8")).get("saved_at", "unknown"))

        self.model_info = ModelVersionInfo(
            model_name=model_label,
            checkpoint_hash=ckpt_hash,
            training_date=train_date,
            class_names=self.class_names,
        )

    def detect(self, img: Image.Image) -> SurvivorDetectResponse:
        t0 = time.perf_counter()

        if self.mock_mode:
            w, h = img.size
            det = SurvivorDetection(
                bbox=[round(w * 0.4, 1), round(h * 0.4, 1), round(w * 0.46, 1), round(h * 0.52, 1)],
                confidence=0.81,
            )
            ms = int(round((time.perf_counter() - t0) * 1000))
            return SurvivorDetectResponse(
                status="ok",
                count=1,
                detections=[det],
                model_version=self.model_version,
                mock_mode=True,
                inference_ms=ms,
            )

        assert self.model is not None
        img_bgr = np.asarray(img)[:, :, ::-1].copy()

        if self.tiled_inference:
            raw_dets = tiled_yolo_detect(
                self.model,
                img_bgr,
                conf=self.conf_threshold,
                tile_size=self.tile_size,
                overlap=self.tile_overlap,
                iou_threshold=self.tile_iou,
                classes=self.filter_classes,
            )
            detections = [
                SurvivorDetection(
                    bbox=[round(float(v), 2) for v in box],
                    confidence=float(conf),
                )
                for box, conf in raw_dets
            ]
        else:
            allowed_cls = set(self.filter_classes)
            res = self.model.predict(
                source=img_bgr,
                conf=self.conf_threshold,
                classes=self.filter_classes,
                verbose=False,
            )[0]
            detections = []
            if res.boxes is not None and len(res.boxes) > 0:
                cls_vals = (
                    res.boxes.cls.cpu().numpy().tolist()
                    if getattr(res.boxes, "cls", None) is not None
                    else [0.0] * len(res.boxes)
                )
                for box, conf, cls_id in zip(
                    res.boxes.xyxy.cpu().numpy().tolist(),
                    res.boxes.conf.cpu().numpy().tolist(),
                    cls_vals,
                    strict=True,
                ):
                    if int(cls_id) not in allowed_cls:
                        continue
                    detections.append(
                        SurvivorDetection(
                            bbox=[round(float(v), 2) for v in box],
                            confidence=float(conf),
                        )
                    )

        ms = int(round((time.perf_counter() - t0) * 1000))
        return SurvivorDetectResponse(
            status="ok",
            count=len(detections),
            detections=detections,
            model_version=self.model_version,
            mock_mode=False,
            inference_ms=ms,
        )
