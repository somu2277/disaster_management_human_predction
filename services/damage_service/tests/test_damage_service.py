"""Unit tests for damage-service (Phase 7)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from PIL import Image
from torchvision import models

from app import main as dmg_main
from app.inference import DamagePipeline
from disaster_shared import DAMAGE_CLASSES


def _make_jpeg_bytes(width: int = 128, height: int = 128) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(120, 140, 160)).save(buf, format="JPEG")
    return buf.getvalue()


def _create_tiny_classifier_ckpt(path: Path, class_names: list[str]) -> None:
    resnet = models.resnet50(weights=None)
    resnet.fc = nn.Linear(resnet.fc.in_features, len(class_names))
    torch.save(
        {
            "model_state_dict": resnet.state_dict(),
            "class_names": class_names,
            "training_date": "2026-12-04T00:00:00Z",
            "smoke_test": True,
        },
        path,
    )


class _FakeBoxes:
    def __init__(self, coords: list[list[float]], confs: list[float]) -> None:
        self.xyxy = torch.tensor(coords, dtype=torch.float32)
        self.conf = torch.tensor(confs, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.xyxy)


class _FakeYolo:
    def __init__(self, coords: list[list[float]], confs: list[float]) -> None:
        self._coords = coords
        self._confs = confs

    def predict(self, **kwargs):
        if not self._coords:
            return [SimpleNamespace(boxes=None)]
        return [SimpleNamespace(boxes=_FakeBoxes(self._coords, self._confs))]


def test_refuses_to_start_when_checkpoints_missing(tmp_path: Path) -> None:
    p = DamagePipeline(
        detector_weights=tmp_path / "missing_det.pt",
        classifier_weights=tmp_path / "missing_cls.pt",
        class_names_path=tmp_path / "missing_cls.json",
        mock_mode=False,
    )
    with pytest.raises(RuntimeError, match="missing checkpoint"):
        p.load()


def test_class_order_mismatch_raises(tmp_path: Path) -> None:
    det = tmp_path / "det.pt"
    det.write_bytes(b"placeholder")
    cls_ckpt = tmp_path / "cls.pt"
    _create_tiny_classifier_ckpt(cls_ckpt, list(DAMAGE_CLASSES))
    cls_json = tmp_path / "class_names.json"
    cls_json.write_text(json.dumps(list(reversed(DAMAGE_CLASSES))), encoding="utf-8")

    p = DamagePipeline(det, cls_ckpt, cls_json, mock_mode=False)
    with pytest.raises(RuntimeError, match="does not match fixed contract"):
        p.load()


def test_predict_with_buildings_and_zero_buildings(tmp_path: Path, monkeypatch) -> None:
    det = tmp_path / "det.pt"
    det.write_bytes(b"placeholder")
    cls_ckpt = tmp_path / "cls.pt"
    _create_tiny_classifier_ckpt(cls_ckpt, list(DAMAGE_CLASSES))
    cls_json = tmp_path / "class_names.json"
    cls_json.write_text(json.dumps(list(DAMAGE_CLASSES)), encoding="utf-8")

    monkeypatch.setattr(
        "app.inference.YOLO",
        lambda path: _FakeYolo([[10.0, 12.0, 50.0, 60.0]], [0.92]),
    )
    pipeline = DamagePipeline(det, cls_ckpt, cls_json, mock_mode=False)
    pipeline.load()
    monkeypatch.setattr(dmg_main, "pipeline", pipeline)

    with TestClient(dmg_main.app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["model_loaded"] is True
        assert h.json()["mock_mode"] is False

        v = client.get("/version")
        assert v.status_code == 200
        assert tuple(v.json()["class_names"]) == DAMAGE_CLASSES

        resp = client.post(
            "/predict",
            files={"file": ("scene.jpg", _make_jpeg_bytes(), "image/jpeg")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["building_count"] == 1
        assert len(body["buildings"]) == 1
        assert body["buildings"][0]["damage_class"] in DAMAGE_CLASSES
        assert np.isclose(sum(body["buildings"][0]["class_probs"].values()), 1.0, atol=0.01)

        # Zero buildings is valid
        pipeline.detector = _FakeYolo([], [])  # type: ignore[assignment]
        empty_resp = client.post(
            "/predict",
            files={"file": ("empty.jpg", _make_jpeg_bytes(), "image/jpeg")},
        )
        assert empty_resp.status_code == 200
        assert empty_resp.json()["building_count"] == 0
        assert empty_resp.json()["worst_class"] is None


def test_predict_rejects_invalid_image(monkeypatch) -> None:
    pipeline = DamagePipeline(Path("a"), Path("b"), Path("c"), mock_mode=True)
    monkeypatch.setattr(dmg_main, "pipeline", pipeline)
    with TestClient(dmg_main.app) as client:
        bad_fmt = client.post(
            "/predict",
            files={"file": ("bad.txt", b"not an image", "text/plain")},
        )
        assert bad_fmt.status_code in (400, 415)
