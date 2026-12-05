"""Validate and install trained model checkpoints copied back from Google Colab."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision import models
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "shared") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "shared"))

from disaster_shared import DAMAGE_CLASSES  # noqa: E402


class CheckpointValidationError(RuntimeError):
    """Raised when Colab artifacts fail validation or smoke-test checks."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _locate_model_subdirs(source_root: Path) -> dict[str, Path]:
    required = ("building_detector", "damage_classifier", "survivor_detector")
    candidates = [
        source_root,
        source_root / "models",
        source_root / "disaster_ai_models",
    ]
    for base in candidates:
        if all((base / name).is_dir() for name in required):
            return {name: base / name for name in required}

    # Also support nested single wrapper dir from zip extraction
    subdirs = [d for d in source_root.iterdir() if d.is_dir()] if source_root.is_dir() else []
    if len(subdirs) == 1:
        nested = subdirs[0]
        if all((nested / name).is_dir() for name in required):
            return {name: nested / name for name in required}

    raise CheckpointValidationError(
        f"Could not find all 3 folders {list(required)} under '{source_root}'."
    )


def _check_not_smoke(model_key: str, model_dir: Path, allow_smoke: bool, extra_smoke_flag: bool = False) -> bool:
    smoke_reasons: list[str] = []
    if (model_dir / "SMOKE_TEST_ONLY.txt").is_file():
        smoke_reasons.append("SMOKE_TEST_ONLY.txt present")
    metrics_path = model_dir / "metrics.json"
    if metrics_path.is_file():
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        if bool(m.get("smoke_test", False)):
            smoke_reasons.append("metrics.json smoke_test=true")
    if extra_smoke_flag:
        smoke_reasons.append("checkpoint/config smoke_test=true")

    is_smoke = bool(smoke_reasons)
    if is_smoke and not allow_smoke:
        raise CheckpointValidationError(
            f"[{model_key}] Refusing smoke-test checkpoint ({', '.join(smoke_reasons)}). "
            "Pass --allow-smoke only if you intentionally want CPU smoke-test weights."
        )
    return is_smoke


def _validate_yolo_checkpoint(model_key: str, ckpt_path: Path, expected_label: str) -> list[str]:
    if not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
        raise CheckpointValidationError(f"[{model_key}] Missing or empty checkpoint: {ckpt_path}")
    try:
        model = YOLO(str(ckpt_path))
        names_raw = getattr(model, "names", None)
        if isinstance(names_raw, dict):
            names = [str(names_raw[k]) for k in sorted(names_raw.keys())]
        elif isinstance(names_raw, (list, tuple)):
            names = [str(n) for n in names_raw]
        else:
            names = []
    except Exception as exc:  # noqa: BLE001
        raise CheckpointValidationError(f"[{model_key}] Failed to load YOLO checkpoint {ckpt_path}: {exc}") from exc

    if expected_label not in names:
        raise CheckpointValidationError(
            f"[{model_key}] Expected class '{expected_label}' in YOLO names, found {names}"
        )
    return names


def _validate_damage_classifier(model_dir: Path, allow_smoke: bool) -> dict[str, Any]:
    ckpt_path = model_dir / "best.pt"
    names_path = model_dir / "class_names.json"
    if not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
        raise CheckpointValidationError(f"[damage_classifier] Missing or empty checkpoint: {ckpt_path}")
    if not names_path.is_file():
        raise CheckpointValidationError(f"[damage_classifier] Missing class_names.json: {names_path}")

    class_names = json.loads(names_path.read_text(encoding="utf-8"))
    if tuple(class_names) != DAMAGE_CLASSES:
        raise CheckpointValidationError(
            f"[damage_classifier] class_names.json order {class_names} != expected {list(DAMAGE_CLASSES)}"
        )

    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise CheckpointValidationError(f"[damage_classifier] torch.load failed for {ckpt_path}: {exc}") from exc

    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise CheckpointValidationError("[damage_classifier] Checkpoint dict missing 'model_state_dict'")

    ckpt_names = ckpt.get("class_names")
    if ckpt_names is not None and tuple(ckpt_names) != DAMAGE_CLASSES:
        raise CheckpointValidationError(
            f"[damage_classifier] Checkpoint class_names {ckpt_names} != class_names.json {class_names}"
        )

    is_smoke = _check_not_smoke(
        "damage_classifier",
        model_dir,
        allow_smoke,
        extra_smoke_flag=bool(ckpt.get("smoke_test", False)),
    )

    try:
        resnet = models.resnet50(weights=None)
        resnet.fc = nn.Linear(resnet.fc.in_features, len(DAMAGE_CLASSES))
        resnet.load_state_dict(ckpt["model_state_dict"], strict=True)
        resnet.eval()
        with torch.no_grad():
            out = resnet(torch.zeros((1, 3, 224, 224), dtype=torch.float32))
        if tuple(out.shape) != (1, len(DAMAGE_CLASSES)):
            raise CheckpointValidationError(
                f"[damage_classifier] Forward output shape {tuple(out.shape)} != (1, {len(DAMAGE_CLASSES)})"
            )
    except CheckpointValidationError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise CheckpointValidationError(f"[damage_classifier] Model instantiation/forward check failed: {exc}") from exc

    return {
        "model": "damage_classifier",
        "sha256": _sha256_file(ckpt_path),
        "size_bytes": ckpt_path.stat().st_size,
        "class_names": class_names,
        "smoke_test": is_smoke,
    }


def _validate_survivor_detector(model_dir: Path, allow_smoke: bool) -> dict[str, Any]:
    ckpt_path = model_dir / "best.pt"
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise CheckpointValidationError(f"[survivor_detector] Missing config.json: {cfg_path}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_names = cfg.get("class_names")
    if cfg_names != ["person"]:
        raise CheckpointValidationError(f"[survivor_detector] config.json class_names must be ['person'], got {cfg_names}")
    if not isinstance(cfg.get("confidence_threshold"), (int, float)):
        raise CheckpointValidationError("[survivor_detector] config.json missing numeric 'confidence_threshold'")

    is_smoke = _check_not_smoke(
        "survivor_detector",
        model_dir,
        allow_smoke,
        extra_smoke_flag=bool(cfg.get("smoke_test", False)),
    )
    yolo_names = _validate_yolo_checkpoint("survivor_detector", ckpt_path, "person")

    return {
        "model": "survivor_detector",
        "sha256": _sha256_file(ckpt_path),
        "size_bytes": ckpt_path.stat().st_size,
        "class_names": yolo_names,
        "confidence_threshold": float(cfg["confidence_threshold"]),
        "smoke_test": is_smoke,
    }


def _validate_building_detector(model_dir: Path, allow_smoke: bool) -> dict[str, Any]:
    ckpt_path = model_dir / "best.pt"
    is_smoke = _check_not_smoke("building_detector", model_dir, allow_smoke)
    yolo_names = _validate_yolo_checkpoint("building_detector", ckpt_path, "building")
    return {
        "model": "building_detector",
        "sha256": _sha256_file(ckpt_path),
        "size_bytes": ckpt_path.stat().st_size,
        "class_names": yolo_names,
        "smoke_test": is_smoke,
    }


def install_checkpoints(
    source: Path,
    target_models_dir: Path = REPO_ROOT / "models",
    allow_smoke: bool = False,
) -> dict[str, Any]:
    """Validate Colab checkpoints and atomically install them into target_models_dir."""
    source = Path(source)
    if not source.exists():
        raise CheckpointValidationError(f"Source path does not exist: {source}")

    temp_ctx = tempfile.TemporaryDirectory() if source.is_file() else None
    try:
        if temp_ctx is not None:
            if not zipfile.is_zipfile(source):
                raise CheckpointValidationError(f"Source file is not a valid zip archive: {source}")
            extract_root = Path(temp_ctx.name)
            with zipfile.ZipFile(source, "r") as zf:
                for member in zf.infolist():
                    dest = (extract_root / member.filename).resolve()
                    if not str(dest).startswith(str(extract_root.resolve())):
                        raise CheckpointValidationError(f"Unsafe zip member path: {member.filename}")
                zf.extractall(extract_root)
            src_root = extract_root
        else:
            src_root = source

        model_dirs = _locate_model_subdirs(src_root)

        # Validate ALL 3 models before modifying destination models/
        summary = {
            "damage_classifier": _validate_damage_classifier(model_dirs["damage_classifier"], allow_smoke),
            "survivor_detector": _validate_survivor_detector(model_dirs["survivor_detector"], allow_smoke),
            "building_detector": _validate_building_detector(model_dirs["building_detector"], allow_smoke),
        }

        copy_map = {
            "building_detector": ("best.pt", "metrics.json", "train_config_used.yaml"),
            "damage_classifier": ("best.pt", "class_names.json", "metrics.json", "train_config_used.yaml"),
            "survivor_detector": ("best.pt", "config.json", "metrics.json", "train_config_used.yaml"),
        }

        for model_key, filenames in copy_map.items():
            src_dir = model_dirs[model_key]
            dst_dir = target_models_dir / model_key
            dst_dir.mkdir(parents=True, exist_ok=True)
            for fname in filenames:
                src_file = src_dir / fname
                if src_file.is_file():
                    _atomic_copy(src_file, dst_dir / fname)

            smoke_dst = dst_dir / "SMOKE_TEST_ONLY.txt"
            smoke_src = src_dir / "SMOKE_TEST_ONLY.txt"
            if allow_smoke and smoke_src.is_file():
                _atomic_copy(smoke_src, smoke_dst)
            elif not allow_smoke and smoke_dst.exists():
                smoke_dst.unlink()

        return summary
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate and install Colab-trained checkpoints into models/."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to disaster_ai_models_final.zip or extracted folder containing the 3 model subdirectories.",
    )
    parser.add_argument(
        "--target-models-dir",
        type=Path,
        default=REPO_ROOT / "models",
        help="Destination models directory (default: ./models).",
    )
    parser.add_argument(
        "--allow-smoke",
        action="store_true",
        help="Allow installing smoke-test checkpoints (blocked by default).",
    )
    args = parser.parse_args()

    try:
        result = install_checkpoints(
            source=args.source,
            target_models_dir=args.target_models_dir,
            allow_smoke=args.allow_smoke,
        )
    except CheckpointValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("Checkpoints validated and installed successfully:")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
