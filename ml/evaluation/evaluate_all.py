"""Phase 12: Generate reports/FINAL_EVALUATION.md purely from saved script outputs."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from ml.data.common import REPO_ROOT


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def generate_final_evaluation() -> Path:
    bld = _read_json(REPO_ROOT / "reports" / "building_detector" / "metrics.json")
    cls_ = _read_json(REPO_ROOT / "reports" / "damage_classifier" / "metrics.json")
    surv = _read_json(REPO_ROOT / "reports" / "survivor_detector" / "metrics.json")
    e2e = _read_json(REPO_ROOT / "reports" / "e2e_latency.json")

    bld_m = bld.get("metrics", {})
    cls_m = cls_.get("metrics", {})
    cls_test = cls_m.get("test", {})
    surv_m = surv.get("metrics", {})

    lines = [
        "# Final Evaluation Report",
        "",
        f"Generated programmatically by `ml/evaluation/evaluate_all.py` at `{datetime.now(UTC).isoformat()}`.",
        "",
    ]

    is_smoke = bool(bld.get("smoke_test") or cls_.get("smoke_test") or surv.get("smoke_test"))
    if is_smoke:
        lines.extend(
            [
                "> **IMPORTANT (No-GPU Rule):** This host has no CUDA GPU (`torch.cuda.is_available() == False`). "
                "The checkpoints evaluated below are **SMOKE-TEST WEIGHTS, NOT ACCURATE** (trained for 1 epoch on <= 50 CPU samples to validate the end-to-end pipeline). "
                "Full GPU training is marked `NOT TESTED` locally and provided via `notebooks/colab_train_*.ipynb`.",
                "",
            ]
        )

    lines.extend(
        [
            "## 1. Building Detector (YOLOv8s — xBD)",
            f"- **Smoke test:** `{bld.get('smoke_test')}` (`epochs={bld_m.get('epochs_run')}`, `imgsz={bld_m.get('imgsz')}`)",
            f"- **mAP50:** `{bld_m.get('mAP50')}`",
            f"- **mAP50-95:** `{bld_m.get('mAP50_95')}`",
            f"- **Precision:** `{bld_m.get('precision')}`",
            f"- **Recall:** `{bld_m.get('recall')}` (Target: >= 0.80)",
            "",
            "## 2. Damage Severity Classifier (ResNet50 — xBD Crops)",
            f"- **Smoke test:** `{cls_.get('smoke_test')}` (`train={cls_m.get('train_samples_used')}`, `val={cls_m.get('val_samples_used')}`, `test={cls_m.get('test_samples_used')}`)",
            f"- **Best Validation Macro-F1:** `{cls_m.get('best_val_macro_f1')}`",
            f"- **Test Accuracy:** `{cls_test.get('accuracy')}`",
            f"- **Test Macro-F1:** `{cls_test.get('macro_f1')}` (Target: >= 0.60)",
            f"- **Recall (`major_damage`):** `{cls_test.get('major_damage_recall')}` (Target: >= 0.60)",
            f"- **Recall (`destroyed`):** `{cls_test.get('destroyed_recall')}` (Target: >= 0.80)",
            "",
            "### Per-Class Test Metrics",
            "| Class | Precision | Recall | F1 | Support |",
            "| --- | --- | --- | --- | --- |",
        ]
    )

    for cname, stats in cls_test.get("per_class", {}).items():
        lines.append(
            f"| `{cname}` | {stats['precision']} | {stats['recall']} | {stats['f1']} | {stats['support']} |"
        )

    lines.extend(
        [
            "",
            "- Confusion matrix saved at `reports/damage_classifier/confusion_matrix.png` and `reports/damage_classifier/confusion_matrix.json`.",
            "",
            "## 3. Survivor Detector (Two-Stage YOLOv8s — VisDrone -> SARD)",
            f"- **Smoke test:** `{surv.get('smoke_test')}`",
            f"- **VisDrone val:** `{json.dumps(surv_m.get('visdrone_val', {}))}`",
            f"- **SARD val:** `{json.dumps(surv_m.get('sard_val', {}))}`",
            f"- **Chosen threshold:** `{json.dumps(surv_m.get('threshold_selection', {}))}`",
            f"- **Tiled vs Standard validation comparison:** `{json.dumps(surv_m.get('tiled_vs_standard_val', {}))}`",
            "",
            "## 4. End-to-End Pipeline Latency & Samples (`scripts/e2e_demo.py`)",
            f"- **Images evaluated:** `{e2e.get('total_images', 0)}`",
            f"- **Median end-to-end latency:** `{e2e.get('median_latency_ms')} ms`",
            f"- **p95 end-to-end latency:** `{e2e.get('p95_latency_ms')} ms`",
            "",
            "| # | Domain | Filename | GPS Source | Buildings | Worst Class | Survivors | Priority | Latency (ms) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    drone_samples = []
    for idx, s in enumerate(e2e.get("samples", []), start=1):
        lines.append(
            f"| {idx} | `{s['domain']}` | `{s['filename']}` | `{s['gps_source']}` | "
            f"{s['building_count']} | `{s['worst_class']}` | {s['survivor_count']} | "
            f"{s['priority_score']} ({s['priority_level']}) | {s['e2e_latency_ms']} |"
        )
        if s["domain"] in {"visdrone_val", "sard_val"}:
            drone_samples.append(s)

    lines.extend(
        [
            "",
            "## 5. Domain-Gap Qualitative Check (Satellite xBD vs Real Drone Imagery)",
            "**Status: Qualitative only** (VisDrone2019-DET and SARD contain oblique/low-altitude drone scenes without ground-truth building damage labels).",
            "",
        ]
    )
    for ds in drone_samples:
        lines.append(
            f"- `{ds['domain']}` / `{ds['filename']}` -> predicted `buildings={ds['building_count']}` (`worst={ds['worst_class']}`), "
            f"`survivors={ds['survivor_count']}`, saved to `{ds['annotated_path']}`."
        )
    weight_note = (
        "additionally, current local weights are CPU smoke-test weights."
        if is_smoke
        else "current weights are Colab T4 GPU-trained weights (see LIMITATIONS_AND_REQUIREMENTS.md for domain-gap, threshold, and class-separation caveats)."
    )
    lines.extend(
        [
            "",
            "**Observation:** Because xBD uses nadir 1024x1024 satellite tiles while VisDrone/SARD use oblique/low-altitude UAV viewpoints, "
            f"building roof scale and perspective shift significantly; {weight_note} "
            "Annotated outputs should be inspected visually in `reports/samples/`.",
            "",
        ]
    )

    out_path = REPO_ROOT / "reports" / "FINAL_EVALUATION.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[evaluate_all] Wrote {out_path.relative_to(REPO_ROOT).as_posix()}", flush=True)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate reports/FINAL_EVALUATION.md from saved metrics.")
    parser.parse_args()
    generate_final_evaluation()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
