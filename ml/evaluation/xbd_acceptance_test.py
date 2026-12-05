"""Phase 1/2 Real-Mode Acceptance Test on >= 20 labelled xBD test tiles.

Compares real predictions (either via live gateway POST /api/analyze or in-process
real PyTorch/Ultralytics models with zero mock fallback) against ground-truth
xBD test building labels, computes a confusion matrix and per-class recall, and
writes reports under reports/real_mode_check/.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torchvision import models, transforms
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "shared") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "shared"))

from disaster_shared import DAMAGE_CLASSES, SEVERITY_POINTS  # noqa: E402

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _unpad_crop_bbox(bbox: list[float], pad_ratio: float = 0.15) -> list[float]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    shrink_x = w * (pad_ratio / (1.0 + 2.0 * pad_ratio))
    shrink_y = h * (pad_ratio / (1.0 + 2.0 * pad_ratio))
    return [x1 + shrink_x, y1 + shrink_y, max(x1 + shrink_x + 1.0, x2 - shrink_x), max(y1 + shrink_y + 1.0, y2 - shrink_y)]


def _iou_xyxy(a: list[float], b: list[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def select_labelled_test_tiles(
    metadata_csv: Path,
    test_images_dir: Path,
    min_images: int = 24,
) -> list[tuple[Path, list[dict[str, Any]]]]:
    """Select >= min_images diverse labelled xBD test tiles across all 4 damage classes."""
    by_tile: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with metadata_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] != "test":
                continue
            label = row["label"]
            if label not in DAMAGE_CLASSES:
                continue
            bbox = json.loads(row["bbox"])
            by_tile[row["source_image_id"]].append(
                {"label": label, "bbox": _unpad_crop_bbox(bbox)}
            )

    available: list[tuple[str, Path, list[dict[str, Any]]]] = []
    for tile_id, items in sorted(by_tile.items()):
        img_path = next(
            (test_images_dir / f"{tile_id}{ext}" for ext in (".png", ".jpg", ".jpeg") if (test_images_dir / f"{tile_id}{ext}").is_file()),
            None,
        )
        if img_path is not None:
            available.append((tile_id, img_path, items))

    if not available:
        raise FileNotFoundError(f"No labelled test tiles found pairing {metadata_csv} and {test_images_dir}")

    # Pick rare classes first so every class has ground-truth support
    chosen_ids: set[str] = set()
    chosen: list[tuple[Path, list[dict[str, Any]]]] = []

    for rare_cls in ("destroyed", "major_damage", "minor_damage", "no_damage"):
        ranked = sorted(
            available,
            key=lambda entry: (sum(1 for it in entry[2] if it["label"] == rare_cls), len(entry[2])),
            reverse=True,
        )
        added_for_cls = 0
        for tile_id, img_path, items in ranked:
            if tile_id in chosen_ids:
                continue
            if sum(1 for it in items if it["label"] == rare_cls) == 0 and rare_cls != "no_damage":
                continue
            chosen_ids.add(tile_id)
            chosen.append((img_path, items))
            added_for_cls += 1
            if added_for_cls >= max(6, min_images // 4):
                break

    for tile_id, img_path, items in available:
        if len(chosen) >= min_images:
            break
        if tile_id not in chosen_ids:
            chosen_ids.add(tile_id)
            chosen.append((img_path, items))

    return chosen


def _match_predictions_to_gt(
    gt_items: list[dict[str, Any]],
    pred_buildings: list[dict[str, Any]],
    iou_threshold: float = 0.35,
) -> tuple[list[int], list[int], int]:
    """Greedy 1-to-1 IoU matching returning (y_true_idx, y_pred_idx, unmatched_gt_count)."""
    cls_to_idx = {c: i for i, c in enumerate(DAMAGE_CLASSES)}
    pairs: list[tuple[float, int, int]] = []
    for gi, gt in enumerate(gt_items):
        for pi, pred in enumerate(pred_buildings):
            iou = _iou_xyxy(gt["bbox"], [float(v) for v in pred["bbox"]])
            if iou >= iou_threshold:
                pairs.append((iou, gi, pi))

    pairs.sort(key=lambda x: x[0], reverse=True)
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    y_true: list[int] = []
    y_pred: list[int] = []

    for _, gi, pi in pairs:
        if gi in used_gt or pi in used_pred:
            continue
        used_gt.add(gi)
        used_pred.add(pi)
        pred_cls = str(pred_buildings[pi]["damage_class"])
        if pred_cls in cls_to_idx:
            y_true.append(cls_to_idx[gt_items[gi]["label"]])
            y_pred.append(cls_to_idx[pred_cls])

    unmatched_gt = len(gt_items) - len(used_gt)
    return y_true, y_pred, unmatched_gt


def _predict_via_gateway(gateway_url: str, img_path: Path) -> list[dict[str, Any]]:
    url = f"{gateway_url.rstrip('/')}/api/analyze"
    ctype = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(url, files={"file": (img_path.name, img_path.read_bytes(), ctype)})
    resp.raise_for_status()
    body = resp.json()
    if body.get("mock_mode"):
        raise RuntimeError("Gateway /api/analyze returned mock_mode=true; refusing fake evaluation.")
    return list((body.get("damage") or {}).get("buildings") or [])


def _load_local_real_models(models_dir: Path) -> tuple[YOLO, nn.Module, transforms.Compose, torch.device]:
    det_path = models_dir / "building_detector" / "best.pt"
    cls_path = models_dir / "damage_classifier" / "best.pt"
    cls_names_path = models_dir / "damage_classifier" / "class_names.json"

    missing = [str(p) for p in (det_path, cls_path, cls_names_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing real checkpoints/config: {missing}")

    names = json.loads(cls_names_path.read_text(encoding="utf-8"))
    if tuple(names) != DAMAGE_CLASSES:
        raise RuntimeError(f"class_names.json {names} != {list(DAMAGE_CLASSES)}")

    ckpt = torch.load(cls_path, map_location="cpu", weights_only=True)
    if ckpt.get("smoke_test", False):
        raise RuntimeError("damage_classifier/best.pt is tagged smoke_test=true; refusing smoke evaluation.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = YOLO(str(det_path))
    resnet = models.resnet50(weights=None)
    resnet.fc = nn.Linear(resnet.fc.in_features, len(DAMAGE_CLASSES))
    resnet.load_state_dict(ckpt["model_state_dict"], strict=True)
    resnet.eval().to(device)

    eval_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return detector, resnet, eval_tf, device


def _predict_local(
    detector: YOLO,
    resnet: nn.Module,
    eval_tf: transforms.Compose,
    device: torch.device,
    img_path: Path,
    conf_thres: float = 0.25,
    pad_ratio: float = 0.15,
) -> list[dict[str, Any]]:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
    w, h = rgb.size
    img_bgr = np.asarray(rgb)[:, :, ::-1].copy()
    res = detector.predict(source=img_bgr, conf=conf_thres, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return []

    boxes = res.boxes.xyxy.cpu().numpy().tolist()
    crops = []
    for x1, y1, x2, y2 in boxes:
        px = max(1.0, x2 - x1) * pad_ratio
        py = max(1.0, y2 - y1) * pad_ratio
        crop = rgb.crop(
            (
                max(0, int(round(x1 - px))),
                max(0, int(round(y1 - py))),
                min(w, int(round(x2 + px))),
                min(h, int(round(y2 + py))),
            )
        )
        crops.append(eval_tf(crop))

    batch = torch.stack(crops, dim=0).to(device)
    with torch.no_grad():
        probs = torch.softmax(resnet(batch), dim=1).cpu().numpy()

    out = []
    for box, p_vec in zip(boxes, probs, strict=True):
        out.append({"bbox": box, "damage_class": DAMAGE_CLASSES[int(np.argmax(p_vec))]})
    return out


def _write_report(report_dir: Path, payload: dict[str, Any]) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "xbd_acceptance_report.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    lines = [
        "# Real-Mode xBD Acceptance Test Report",
        "",
        f"- **Generated at:** `{payload['generated_at']}`",
        f"- **Status:** `{payload['status']}`",
        f"- **Mode:** `{payload['mode']}`",
        f"- **Test images evaluated:** `{payload.get('images_evaluated', 0)}`",
    ]
    if payload["status"] != "PASSED":
        lines.append(f"- **Reason:** {payload.get('reason', 'N/A')}")
    else:
        m = payload["metrics"]
        lines.extend(
            [
                f"- **Matched buildings:** `{m['matched_buildings']}` / `{m['total_gt_buildings']}` ground-truth buildings (`detection_recall={m['building_detection_recall']}`)",
                f"- **Macro-F1 (matched buildings):** `{m['macro_f1']}`",
                f"- **Tile worst-class exact match:** `{m['tile_worst_class_accuracy']}`",
                "",
                "## Per-Class Recall & Precision",
                "| Class | Precision | Recall | F1 | Support |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for cname, stats in m["per_class"].items():
            lines.append(
                f"| `{cname}` | {stats['precision']} | {stats['recall']} | {stats['f1']} | {stats['support']} |"
            )
        lines.extend(
            [
                "",
                "## Confusion Matrix (rows = ground truth, cols = predicted)",
                f"Class order: `{list(DAMAGE_CLASSES)}`",
                "```json",
                json.dumps(m["confusion_matrix"]),
                "```",
            ]
        )
    (report_dir / "xbd_acceptance_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_acceptance_test(
    *,
    num_images: int = 24,
    gateway_url: str | None = None,
    models_dir: Path = REPO_ROOT / "models",
    metadata_csv: Path = REPO_ROOT / "data" / "processed" / "xbd_crops" / "metadata.csv",
    test_images_dir: Path = REPO_ROOT / "data" / "processed" / "xbd_buildings" / "images" / "test",
    report_dir: Path = REPO_ROOT / "reports" / "real_mode_check",
) -> tuple[int, dict[str, Any]]:
    """Run acceptance check on >= 20 labelled xBD test tiles and persist reports."""
    if num_images < 20:
        raise ValueError(f"Acceptance test requires >= 20 images (got {num_images})")

    now_iso = datetime.now(UTC).isoformat()
    mode = f"gateway:{gateway_url}" if gateway_url else "in_process_models"

    if gateway_url:
        try:
            with httpx.Client(timeout=5.0) as client:
                h = client.get(f"{gateway_url.rstrip('/')}/api/health").json()
            dmg_h = (h.get("services") or {}).get("damage_service") or {}
            if h.get("mock_mode") or dmg_h.get("mock_mode") or not dmg_h.get("model_loaded"):
                payload = {
                    "generated_at": now_iso,
                    "status": "NOT TESTED",
                    "mode": mode,
                    "images_evaluated": 0,
                    "reason": (
                        "Gateway or damage-service reports mock_mode=true or model_loaded=false; "
                        "install Colab checkpoints and restart with MOCK_MODE=false."
                    ),
                }
                _write_report(report_dir, payload)
                return 2, payload
        except Exception as exc:  # noqa: BLE001
            payload = {
                "generated_at": now_iso,
                "status": "FAILED",
                "mode": mode,
                "images_evaluated": 0,
                "reason": f"Could not reach gateway /api/health at {gateway_url}: {exc}",
            }
            _write_report(report_dir, payload)
            return 1, payload
        detector = resnet = eval_tf = device = None
    else:
        try:
            detector, resnet, eval_tf, device = _load_local_real_models(models_dir)
        except (FileNotFoundError, RuntimeError) as exc:
            payload = {
                "generated_at": now_iso,
                "status": "NOT TESTED",
                "mode": mode,
                "images_evaluated": 0,
                "reason": str(exc),
            }
            _write_report(report_dir, payload)
            return 2, payload

    tiles = select_labelled_test_tiles(metadata_csv, test_images_dir, min_images=num_images)
    all_true: list[int] = []
    all_pred: list[int] = []
    total_gt_buildings = 0
    total_unmatched = 0
    tile_worst_hits = 0

    for img_path, gt_items in tiles:
        if gateway_url:
            preds = _predict_via_gateway(gateway_url, img_path)
        else:
            assert detector is not None and resnet is not None and eval_tf is not None and device is not None
            preds = _predict_local(detector, resnet, eval_tf, device, img_path)

        yt, yp, missed = _match_predictions_to_gt(gt_items, preds)
        all_true.extend(yt)
        all_pred.extend(yp)
        total_gt_buildings += len(gt_items)
        total_unmatched += missed

        gt_worst = max((it["label"] for it in gt_items), key=lambda c: SEVERITY_POINTS[c])
        pred_worst = (
            max((p["damage_class"] for p in preds if p.get("damage_class") in SEVERITY_POINTS), key=lambda c: SEVERITY_POINTS[c])
            if preds
            else None
        )
        if pred_worst == gt_worst:
            tile_worst_hits += 1

    labels_idx = list(range(len(DAMAGE_CLASSES)))
    cls_names = list(DAMAGE_CLASSES)
    cm = confusion_matrix(all_true, all_pred, labels=labels_idx)
    rep = classification_report(
        all_true, all_pred, labels=labels_idx, target_names=cls_names, output_dict=True, zero_division=0
    )
    macro_f1 = float(f1_score(all_true, all_pred, labels=labels_idx, average="macro", zero_division=0))
    per_class = {
        c: {
            "precision": round(float(rep[c]["precision"]), 4),
            "recall": round(float(rep[c]["recall"]), 4),
            "f1": round(float(rep[c]["f1-score"]), 4),
            "support": int(rep[c]["support"]),
        }
        for c in cls_names
    }

    matched_cnt = len(all_true)
    payload = {
        "generated_at": now_iso,
        "status": "PASSED",
        "mode": mode,
        "images_evaluated": len(tiles),
        "metrics": {
            "total_gt_buildings": total_gt_buildings,
            "matched_buildings": matched_cnt,
            "unmatched_gt_buildings": total_unmatched,
            "building_detection_recall": round(matched_cnt / max(1, total_gt_buildings), 4),
            "macro_f1": round(macro_f1, 4),
            "tile_worst_class_accuracy": round(tile_worst_hits / max(1, len(tiles)), 4),
            "per_class": per_class,
            "confusion_matrix": cm.tolist(),
            "class_order": cls_names,
        },
    }
    _write_report(report_dir, payload)
    return 0, payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-mode xBD acceptance test (>= 20 labelled test tiles).")
    parser.add_argument("--num-images", type=int, default=24)
    parser.add_argument("--gateway-url", type=str, default=None, help="Optional live gateway URL (e.g. http://127.0.0.1:8000)")
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "models")
    parser.add_argument("--report-dir", type=Path, default=REPO_ROOT / "reports" / "real_mode_check")
    args = parser.parse_args()

    code, payload = run_acceptance_test(
        num_images=args.num_images,
        gateway_url=args.gateway_url,
        models_dir=args.models_dir,
        report_dir=args.report_dir,
    )
    print(json.dumps(payload, indent=2), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
