"""Tests for Colab checkpoint installer validation and resumable training helpers."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torchvision import models

from disaster_shared import DAMAGE_CLASSES
from ml.evaluation.xbd_acceptance_test import run_acceptance_test
from ml.training.common import (
    atomic_copy,
    mark_yolo_stage_done,
    prepare_yolo_resume,
    restore_completed_outputs,
    save_completed_outputs,
)
from scripts import install_checkpoints as installer
from scripts import prepare_hf_space as hf_stager


def _write_resnet_ckpt(path: Path, class_names: list[str], smoke_test: bool = False) -> None:
    resnet = models.resnet50(weights=None)
    resnet.fc = nn.Linear(resnet.fc.in_features, len(class_names))
    torch.save(
        {
            "model_state_dict": resnet.state_dict(),
            "class_names": class_names,
            "smoke_test": smoke_test,
        },
        path,
    )


def _create_fake_colab_bundle(base: Path, *, smoke_test: bool = False, bad_class_order: bool = False) -> Path:
    b_dir = base / "building_detector"
    d_dir = base / "damage_classifier"
    s_dir = base / "survivor_detector"
    for d in (b_dir, d_dir, s_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Real DetectionModel checkpoints saved via Ultralytics task graph for nc=1
    from ultralytics.nn.tasks import DetectionModel

    m_b = DetectionModel("yolov8n.yaml", nc=1, verbose=False)
    m_b.names = {0: "building"}
    torch.save({"model": m_b.half()}, b_dir / "best.pt")

    m_s = DetectionModel("yolov8n.yaml", nc=1, verbose=False)
    m_s.names = {0: "person"}
    torch.save({"model": m_s.half()}, s_dir / "best.pt")

    cls_names = list(reversed(DAMAGE_CLASSES)) if bad_class_order else list(DAMAGE_CLASSES)
    _write_resnet_ckpt(d_dir / "best.pt", cls_names, smoke_test=smoke_test)
    (d_dir / "class_names.json").write_text(json.dumps(cls_names), encoding="utf-8")

    (s_dir / "config.json").write_text(
        json.dumps({"class_names": ["person"], "confidence_threshold": 0.35, "smoke_test": smoke_test}),
        encoding="utf-8",
    )

    for d in (b_dir, d_dir, s_dir):
        (d / "metrics.json").write_text(json.dumps({"smoke_test": smoke_test, "metrics": {"ok": 1}}), encoding="utf-8")
        if smoke_test:
            (d / "SMOKE_TEST_ONLY.txt").write_text("smoke", encoding="utf-8")

    return base


def test_install_checkpoints_valid_zip_and_smoke_refusal(tmp_path: Path) -> None:
    # 1. Valid non-smoke bundle zipped -> installs cleanly and computes sha256 hashes
    src_real = _create_fake_colab_bundle(tmp_path / "src_real", smoke_test=False)
    zip_real = tmp_path / "disaster_ai_models_final.zip"
    with zipfile.ZipFile(zip_real, "w") as zf:
        for f in src_real.rglob("*"):
            if f.is_file():
                zf.write(f, arcname=f.relative_to(src_real).as_posix())

    target = tmp_path / "installed_models"
    res = installer.install_checkpoints(zip_real, target_models_dir=target, allow_smoke=False)
    assert set(res.keys()) == {"damage_classifier", "survivor_detector", "building_detector"}
    assert len(res["damage_classifier"]["sha256"]) == 64
    assert (target / "building_detector" / "best.pt").is_file()
    assert (target / "damage_classifier" / "best.pt").is_file()
    assert (target / "damage_classifier" / "class_names.json").is_file()
    assert (target / "survivor_detector" / "best.pt").is_file()
    assert (target / "survivor_detector" / "config.json").is_file()

    # 2. Smoke-test bundle MUST be refused by CLI unless --allow-smoke is passed
    src_smoke = _create_fake_colab_bundle(tmp_path / "src_smoke", smoke_test=True)
    smoke_target = tmp_path / "smoke_target"
    proc_refuse = subprocess.run(
        [
            sys.executable,
            "scripts/install_checkpoints.py",
            "--source",
            str(src_smoke),
            "--target-models-dir",
            str(smoke_target),
        ],
        capture_output=True,
        text=True,
    )
    assert proc_refuse.returncode != 0
    assert "smoke-test" in proc_refuse.stderr.lower()
    assert not (smoke_target / "damage_classifier" / "best.pt").exists()

    # 3. With --allow-smoke, CLI installs cleanly and prints hashes
    proc_allow = subprocess.run(
        [
            sys.executable,
            "scripts/install_checkpoints.py",
            "--source",
            str(src_smoke),
            "--target-models-dir",
            str(smoke_target),
            "--allow-smoke",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_allow.returncode == 0
    assert "sha256" in proc_allow.stdout
    assert (smoke_target / "damage_classifier" / "SMOKE_TEST_ONLY.txt").is_file()


def test_install_checkpoints_rejects_class_order_mismatch(tmp_path: Path) -> None:
    src_bad = _create_fake_colab_bundle(tmp_path / "src_bad", smoke_test=False, bad_class_order=True)
    target = tmp_path / "bad_target"
    with pytest.raises(installer.CheckpointValidationError, match="class_names.json"):
        installer.install_checkpoints(src_bad, target_models_dir=target, allow_smoke=False)
    assert not target.exists()


def test_training_resume_helpers_round_trip(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    report_dir = tmp_path / "rep"
    ckpt_dir = tmp_path / "drive_ckpt"
    out_dir.mkdir()
    (out_dir / "best.pt").write_bytes(b"weights")
    (out_dir / "class_names.json").write_text(json.dumps(list(DAMAGE_CLASSES)), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps({"metrics": {"macro_f1": 0.77}}), encoding="utf-8")

    save_completed_outputs(ckpt_dir, out_dir, ("best.pt", "class_names.json"), is_smoke=False)
    restored_target = tmp_path / "fresh_out"
    restored = restore_completed_outputs(
        ckpt_dir, restored_target, report_dir, ("best.pt", "class_names.json"), is_smoke=False
    )
    assert restored == {"macro_f1": 0.77}
    assert (restored_target / "best.pt").read_bytes() == b"weights"
    assert restore_completed_outputs(
        ckpt_dir, restored_target, report_dir, ("best.pt",), is_smoke=True
    ) is None

    # YOLO stage resume distinguishes unfinished epoch vs STAGE_DONE
    local_stage = tmp_path / "runs_stage1"
    ckpt_stage = tmp_path / "drive_stage1"
    (ckpt_stage / "weights").mkdir(parents=True)
    torch.save({"epoch": 4, "optimizer": {"state": {}}}, ckpt_stage / "weights" / "last.pt")
    done, resume_pt = prepare_yolo_resume(local_stage, ckpt_stage)
    assert done is False
    assert resume_pt == local_stage / "weights" / "last.pt"

    atomic_copy(ckpt_stage / "weights" / "last.pt", ckpt_stage / "weights" / "best.pt")
    mark_yolo_stage_done(ckpt_stage, ckpt_stage / "weights" / "best.pt")
    done2, best_pt = prepare_yolo_resume(local_stage, ckpt_stage)
    assert done2 is True
    assert best_pt == local_stage / "weights" / "best.pt"
    assert isinstance(SimpleNamespace(), SimpleNamespace)


def test_xbd_acceptance_marks_not_tested_when_checkpoints_missing(tmp_path: Path) -> None:
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    rep_dir = tmp_path / "rep"
    code, payload = run_acceptance_test(
        num_images=20,
        models_dir=empty_models,
        report_dir=rep_dir,
    )
    assert code == 2
    assert payload["status"] == "NOT TESTED"
    assert (rep_dir / "xbd_acceptance_report.json").is_file()
    assert (rep_dir / "xbd_acceptance_report.md").is_file()


def test_prepare_hf_space_preserves_git_and_writes_lf(tmp_path: Path) -> None:
    fake_repo = tmp_path / "repo"
    hf_src = fake_repo / "deploy" / "huggingface"
    hf_src.mkdir(parents=True)
    (hf_src / "Dockerfile").write_text("FROM python:3.11-slim\n", encoding="utf-8")
    (hf_src / "README.md").write_text("---\nsdk: docker\napp_port: 7860\n---\n", encoding="utf-8")
    (hf_src / ".gitattributes").write_text("*.pt filter=lfs\n", encoding="utf-8")
    (hf_src / "start_hf.sh").write_bytes(b"#!/usr/bin/env bash\r\necho ok\r\n")

    (fake_repo / "shared" / "disaster_shared").mkdir(parents=True)
    (fake_repo / "shared" / "disaster_shared" / "__init__.py").write_text("", encoding="utf-8")
    for svc in ("damage_service", "survivor_service", "gateway"):
        (fake_repo / "services" / svc / "app").mkdir(parents=True)
        (fake_repo / "services" / svc / "requirements.txt").write_text("fastapi\n", encoding="utf-8")
        (fake_repo / "services" / svc / "app" / "main.py").write_text("", encoding="utf-8")

    (fake_repo / "models" / "building_detector").mkdir(parents=True)
    (fake_repo / "models" / "building_detector" / "best.pt").write_bytes(b"b")
    (fake_repo / "models" / "damage_classifier").mkdir(parents=True)
    (fake_repo / "models" / "damage_classifier" / "best.pt").write_bytes(b"d")
    (fake_repo / "models" / "damage_classifier" / "class_names.json").write_text("[]", encoding="utf-8")
    (fake_repo / "models" / "survivor_detector").mkdir(parents=True)
    (fake_repo / "models" / "survivor_detector" / "best.pt").write_bytes(b"s")
    (fake_repo / "models" / "survivor_detector" / "config.json").write_text("{}", encoding="utf-8")

    dest = tmp_path / "hf_space"
    (dest / ".git").mkdir(parents=True)
    (dest / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (dest / "stale_file.txt").write_text("old", encoding="utf-8")

    summary = hf_stager.stage_hf_space(dest, repo_root=fake_repo)
    assert summary["file_count"] >= 11
    assert (dest / ".git" / "HEAD").is_file()
    assert not (dest / "stale_file.txt").exists()
    assert b"\r\n" not in (dest / "start_hf.sh").read_bytes()
    assert (dest / "models" / "damage_classifier" / "best.pt").is_file()


