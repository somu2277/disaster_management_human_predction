"""Evaluate COCO-pretrained YOLOv8s (class 0: person only) on VisDrone val as pre-training baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()[:12]


def evaluate_visdrone_baseline(
    weights_path: Path,
    data_yaml: Path,
    out_metrics_path: Path,
    imgsz: int = 640,
    batch: int = 8,
) -> dict[str, object]:
    """Run Ultralytics val restricted to class 0 (person) and save baseline metrics JSON."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    model = YOLO(str(weights_path))
    val_res = model.val(
        data=str(data_yaml),
        split="val",
        classes=[0],
        imgsz=imgsz,
        batch=batch,
        device="cpu",
        workers=0,
        plots=False,
        verbose=True,
    )

    p_cls, r_cls, ap50_cls, ap_cls = val_res.box.class_result(0)
    nt_per_class = getattr(val_res.box, "nt_per_class", None)
    instances = int(nt_per_class[0]) if nt_per_class is not None and len(nt_per_class) > 0 else None

    speed = getattr(val_res, "speed", {}) or {}
    payload: dict[str, object] = {
        "saved_at": datetime.now(UTC).isoformat(),
        "model_version": f"yolov8s-coco-pretrained-person-{_sha256_short(weights_path)}",
        "weights_path": weights_path.relative_to(REPO_ROOT).as_posix()
        if weights_path.is_relative_to(REPO_ROOT)
        else str(weights_path),
        "weights_sha256_short": _sha256_short(weights_path),
        "smoke_test": False,
        "fine_tuned": False,
        "provenance": "COCO-pretrained, NOT fine-tuned on aerial data",
        "baseline_note": (
            "Pretrained COCO yolov8s.pt (class 0: person only) baseline evaluated on "
            "VisDrone2019-DET val BEFORE fine-tuning. This is the baseline to beat after training."
        ),
        "dataset": data_yaml.relative_to(REPO_ROOT).as_posix()
        if data_yaml.is_relative_to(REPO_ROOT)
        else str(data_yaml),
        "split": "val",
        "eval_classes": [0],
        "imgsz": imgsz,
        "metrics": {
            "person_precision": round(float(p_cls), 6),
            "person_recall": round(float(r_cls), 6),
            "person_mAP50": round(float(ap50_cls), 6),
            "person_mAP50_95": round(float(ap_cls), 6),
            "gt_person_instances": instances,
            "speed_ms": {k: round(float(v), 2) for k, v in speed.items()},
        },
    }

    out_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    out_metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Mirror copy under reports/survivor_detector/
    report_copy = REPO_ROOT / "reports" / "survivor_detector" / "coco_baseline_metrics.json"
    report_copy.parent.mkdir(parents=True, exist_ok=True)
    report_copy.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate COCO-pretrained YOLOv8s on VisDrone person val.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=REPO_ROOT / ".cache" / "ultralytics" / "yolov8s.pt",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "visdrone_person" / "data.yaml",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "models" / "survivor_detector" / "metrics.json",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    res = evaluate_visdrone_baseline(args.weights, args.data, args.out, imgsz=args.imgsz, batch=args.batch)
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
