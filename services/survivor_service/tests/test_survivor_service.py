"""Unit tests for survivor-service (Phase 8)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app import main as surv_main
from app.inference import SurvivorPipeline


def _make_png_bytes(width: int = 128, height: int = 128) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(50, 90, 50)).save(buf, format="PNG")
    return buf.getvalue()


class _FakeBoxes:
    def __init__(
        self,
        coords: list[list[float]],
        confs: list[float],
        cls_ids: list[float] | None = None,
    ) -> None:
        self.xyxy = torch.tensor(coords, dtype=torch.float32)
        self.conf = torch.tensor(confs, dtype=torch.float32)
        self.cls = torch.tensor(cls_ids if cls_ids is not None else [0.0] * len(coords), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.xyxy)


class _FakeYolo:
    def __init__(
        self,
        coords: list[list[float]],
        confs: list[float],
        cls_ids: list[float] | None = None,
    ) -> None:
        self._coords = coords
        self._confs = confs
        self._cls_ids = cls_ids

    def predict(self, **kwargs):
        if not self._coords:
            return [SimpleNamespace(boxes=None)]
        return [SimpleNamespace(boxes=_FakeBoxes(self._coords, self._confs, self._cls_ids))]


def test_refuses_to_start_when_weights_missing(tmp_path: Path) -> None:
    p = SurvivorPipeline(
        weights_path=tmp_path / "missing.pt",
        config_path=tmp_path / "config.json",
        mock_mode=False,
    )
    with pytest.raises(RuntimeError, match="missing files"):
        p.load()


def test_detect_uses_saved_threshold_and_handles_zero_detections(tmp_path: Path, monkeypatch) -> None:
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"placeholder")
    cfg = tmp_path / "config.json"
    cfg.write_text(
        json.dumps({"class_names": ["person"], "confidence_threshold": 0.42, "smoke_test": True}),
        encoding="utf-8",
    )

    seen_confs: list[float] = []

    class _RecordingYolo(_FakeYolo):
        def predict(self, **kwargs):
            seen_confs.append(float(kwargs["conf"]))
            return super().predict(**kwargs)

    monkeypatch.setattr(
        "app.inference.YOLO",
        lambda path: _RecordingYolo([[20.0, 25.0, 40.0, 65.0]], [0.77]),
    )

    pipeline = SurvivorPipeline(weights, cfg, tiled_inference=False, mock_mode=False)
    pipeline.load()
    monkeypatch.setattr(surv_main, "pipeline", pipeline)

    with TestClient(surv_main.app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["model_loaded"] is True

        v = client.get("/version")
        assert v.status_code == 200
        assert v.json()["class_names"] == ["person"]

        resp = client.post(
            "/detect",
            files={"file": ("drone.png", _make_png_bytes(), "image/png")},
        )
        assert resp.status_code == 200
        assert resp.json()["count"] == 1
        assert seen_confs[-1] == pytest.approx(0.42)

        pipeline.model = _FakeYolo([], [])  # type: ignore[assignment]
        empty = client.post(
            "/detect",
            files={"file": ("empty.png", _make_png_bytes(), "image/png")},
        )
        assert empty.status_code == 200
        assert empty.json()["count"] == 0


def test_filters_to_coco_class_zero_person_only_and_sets_coco_pretrained_version(
    tmp_path: Path, monkeypatch
) -> None:
    coco_weights = tmp_path / "yolov8s.pt"
    coco_weights.write_bytes(b"coco-pretrained-placeholder")
    cfg = tmp_path / "config.json"
    cfg.write_text(
        json.dumps(
            {
                "weights_path": str(coco_weights),
                "class_names": ["person"],
                "classes": [0],
                "confidence_threshold": 0.25,
                "provenance": "COCO-pretrained, NOT fine-tuned on aerial data",
                "smoke_test": False,
            }
        ),
        encoding="utf-8",
    )

    recorded_classes: list[list[int] | None] = []

    class _MixedClassYolo(_FakeYolo):
        def predict(self, **kwargs):
            recorded_classes.append(kwargs.get("classes"))
            return super().predict(**kwargs)

    # Box 0 is COCO class 2 (car), Box 1 is class 0 (person), Box 2 is class 56 (chair)
    mixed_yolo = _MixedClassYolo(
        coords=[
            [10.0, 10.0, 50.0, 50.0],
            [60.0, 20.0, 90.0, 80.0],
            [5.0, 5.0, 25.0, 30.0],
        ],
        confs=[0.9123456, 0.73456789, 0.8812345],
        cls_ids=[2.0, 0.0, 56.0],
    )
    monkeypatch.setattr("app.inference.YOLO", lambda path: mixed_yolo)

    pipeline = SurvivorPipeline(
        weights_path=tmp_path / "missing_best.pt",
        config_path=cfg,
        tiled_inference=False,
        mock_mode=False,
    )
    pipeline.load()
    monkeypatch.setattr(surv_main, "pipeline", pipeline)

    assert "coco-pretrained" in pipeline.model_version
    assert "-smoke" not in pipeline.model_version

    with TestClient(surv_main.app) as client:
        health_json = client.get("/health").json()
        assert health_json["mock_mode"] is False
        assert "coco-pretrained" in health_json["versions"]["survivor_detector"]

        # Standard path keeps only class 0 (person) and unrounded float confidence
        resp = client.post(
            "/detect",
            files={"file": ("scene.png", _make_png_bytes(128, 128), "image/png")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["count"] == 1
        assert body["detections"][0]["bbox"] == [60.0, 20.0, 90.0, 80.0]
        assert body["detections"][0]["confidence"] == pytest.approx(0.73456789)
        assert recorded_classes[-1] == [0]

        # Tiled path also enforces classes=[0]
        pipeline.tiled_inference = True
        resp_tiled = client.post(
            "/detect",
            files={"file": ("scene_tiled.png", _make_png_bytes(128, 128), "image/png")},
        )
        assert resp_tiled.status_code == 200
        assert resp_tiled.json()["count"] == 1
        assert recorded_classes[-1] == [0]
