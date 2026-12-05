"""Building detection + ResNet50 damage classification pipeline."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from fastapi import HTTPException
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO

from disaster_shared import (
    DAMAGE_CLASSES,
    SEVERITY_POINTS,
    BuildingDetection,
    DamageCounts,
    DamagePredictResponse,
    ImageValidationError,
    ModelVersionInfo,
    sha256_short,
    validate_and_open_image,
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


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


def crop_building_with_padding(
    img: Image.Image,
    bbox_xyxy: list[float],
    pad_ratio: float = 0.15,
) -> Image.Image:
    """Crop building bounding box with pad_ratio context padding."""
    w, h = img.size
    x1, y1, x2, y2 = bbox_xyxy
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * pad_ratio
    py = bh * pad_ratio

    cx1 = max(0, int(round(x1 - px)))
    cy1 = max(0, int(round(y1 - py)))
    cx2 = min(w, int(round(x2 + px)))
    cy2 = min(h, int(round(y2 + py)))
    if cx2 <= cx1:
        cx2 = min(w, cx1 + 1)
    if cy2 <= cy1:
        cy2 = min(h, cy1 + 1)
    return img.crop((cx1, cy1, cx2, cy2))


class DamagePipeline:
    """Two-stage building detector (YOLOv8) + damage classifier (ResNet50)."""

    def __init__(
        self,
        detector_weights: Path,
        classifier_weights: Path,
        class_names_path: Path,
        conf_threshold: float = 0.25,
        crop_padding: float = 0.15,
        mock_mode: bool = False,
    ) -> None:
        self.detector_weights = Path(detector_weights)
        self.classifier_weights = Path(classifier_weights)
        self.class_names_path = Path(class_names_path)
        self.conf_threshold = conf_threshold
        self.crop_padding = crop_padding
        self.mock_mode = mock_mode
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.class_names: list[str] = list(DAMAGE_CLASSES)
        self.detector: YOLO | None = None
        self.classifier: nn.Module | None = None
        self.model_loaded = False
        self.versions: dict[str, str] = {}
        self.model_infos: dict[str, ModelVersionInfo] = {}

        self.eval_tf = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    def load(self) -> None:
        """Load models at startup; fail loudly if checkpoints are missing unless MOCK_MODE=true."""
        if self.mock_mode:
            self.model_loaded = False
            self.versions = {
                "building_detector": "mock-yolov8s",
                "damage_classifier": "mock-resnet50",
            }
            self.model_infos = {
                "building_detector": ModelVersionInfo(
                    model_name="mock-yolov8s",
                    checkpoint_hash="mock",
                    training_date="mock",
                    class_names=["building"],
                ),
                "damage_classifier": ModelVersionInfo(
                    model_name="mock-resnet50",
                    checkpoint_hash="mock",
                    training_date="mock",
                    class_names=self.class_names,
                ),
            }
            return

        missing = [
            str(p)
            for p in (self.detector_weights, self.classifier_weights, self.class_names_path)
            if not p.is_file()
        ]
        if missing:
            raise RuntimeError(
                f"Cannot start damage-service with MOCK_MODE=false; missing checkpoint/config files: {missing}"
            )

        loaded_names = json.loads(self.class_names_path.read_text(encoding="utf-8"))
        if tuple(loaded_names) != DAMAGE_CLASSES:
            raise RuntimeError(
                f"class_names.json order {loaded_names} does not match fixed contract {list(DAMAGE_CLASSES)}"
            )
        self.class_names = list(loaded_names)

        self.detector = YOLO(str(self.detector_weights))

        ckpt = torch.load(self.classifier_weights, map_location=self.device, weights_only=True)
        ckpt_names = ckpt.get("class_names")
        if ckpt_names and tuple(ckpt_names) != DAMAGE_CLASSES:
            raise RuntimeError(
                f"Classifier checkpoint class_names {ckpt_names} mismatch fixed contract {list(DAMAGE_CLASSES)}"
            )

        resnet = models.resnet50(weights=None)
        resnet.fc = nn.Linear(resnet.fc.in_features, len(self.class_names))
        resnet.load_state_dict(ckpt["model_state_dict"])
        resnet.eval()
        resnet.to(self.device)
        self.classifier = resnet
        self.model_loaded = True

        det_hash = sha256_short(self.detector_weights)
        cls_hash = sha256_short(self.classifier_weights)
        cls_date = str(ckpt.get("training_date", "unknown"))
        smoke_tag = "-smoke" if ckpt.get("smoke_test", False) else ""

        self.versions = {
            "building_detector": f"yolov8s-{det_hash}{smoke_tag}",
            "damage_classifier": f"resnet50-{cls_hash}{smoke_tag}",
        }
        self.model_infos = {
            "building_detector": ModelVersionInfo(
                model_name=f"yolov8s-building{smoke_tag}",
                checkpoint_hash=det_hash,
                training_date=cls_date,
                class_names=["building"],
            ),
            "damage_classifier": ModelVersionInfo(
                model_name=f"resnet50-damage{smoke_tag}",
                checkpoint_hash=cls_hash,
                training_date=cls_date,
                class_names=self.class_names,
            ),
        }

    def predict(self, img: Image.Image) -> DamagePredictResponse:
        t0 = time.perf_counter()

        if self.mock_mode:
            w, h = img.size
            x1, y1, x2, y2 = round(w * 0.2, 1), round(h * 0.2, 1), round(w * 0.6, 1), round(h * 0.6, 1)
            det = BuildingDetection(
                bbox=[x1, y1, x2, y2],
                detector_confidence=0.88,
                damage_class="major_damage",
                class_probs={
                    "no_damage": 0.05,
                    "minor_damage": 0.15,
                    "major_damage": 0.65,
                    "destroyed": 0.15,
                },
            )
            ms = int(round((time.perf_counter() - t0) * 1000))
            return DamagePredictResponse(
                status="ok",
                building_count=1,
                counts=DamageCounts(major_damage=1),
                worst_class="major_damage",
                buildings=[det],
                model_versions=self.versions,
                mock_mode=True,
                inference_ms=ms,
            )

        assert self.detector is not None and self.classifier is not None
        img_rgb_np = np.asarray(img)
        img_bgr_np = img_rgb_np[:, :, ::-1].copy()

        det_results = self.detector.predict(
            source=img_bgr_np,
            conf=self.conf_threshold,
            verbose=False,
        )
        res = det_results[0]
        if res.boxes is None or len(res.boxes) == 0:
            ms = int(round((time.perf_counter() - t0) * 1000))
            return DamagePredictResponse(
                status="ok",
                building_count=0,
                counts=DamageCounts(),
                worst_class=None,
                buildings=[],
                model_versions=self.versions,
                mock_mode=False,
                inference_ms=ms,
            )

        boxes_xyxy = res.boxes.xyxy.cpu().numpy().tolist()
        confs = res.boxes.conf.cpu().numpy().tolist()

        # Crop all detected buildings and classify in a single batch
        crop_tensors: list[torch.Tensor] = []
        for bbox in boxes_xyxy:
            crop = crop_building_with_padding(img, bbox, pad_ratio=self.crop_padding)
            crop_tensors.append(self.eval_tf(crop))

        batch_tensor = torch.stack(crop_tensors, dim=0).to(self.device)
        with torch.no_grad():
            logits = self.classifier(batch_tensor)
            probs_batch = torch.softmax(logits, dim=1).cpu().numpy()

        counts_dict = {name: 0 for name in self.class_names}
        buildings: list[BuildingDetection] = []

        for bbox, det_conf, probs in zip(boxes_xyxy, confs, probs_batch, strict=True):
            best_idx = int(np.argmax(probs))
            damage_cls = self.class_names[best_idx]
            counts_dict[damage_cls] += 1
            prob_map = {
                cname: round(float(probs[i]), 4) for i, cname in enumerate(self.class_names)
            }
            buildings.append(
                BuildingDetection(
                    bbox=[round(float(v), 2) for v in bbox],
                    detector_confidence=round(float(det_conf), 4),
                    damage_class=damage_cls,  # type: ignore[arg-type]
                    class_probs=prob_map,  # type: ignore[arg-type]
                )
            )

        present_classes = [cls for cls, cnt in counts_dict.items() if cnt > 0]
        worst = max(present_classes, key=lambda c: SEVERITY_POINTS[c]) if present_classes else None
        ms = int(round((time.perf_counter() - t0) * 1000))

        return DamagePredictResponse(
            status="ok",
            building_count=len(buildings),
            counts=DamageCounts(**counts_dict),
            worst_class=worst,  # type: ignore[arg-type]
            buildings=buildings,
            model_versions=self.versions,
            mock_mode=False,
            inference_ms=ms,
        )
