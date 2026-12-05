# Final Evaluation Report

Generated programmatically by `ml/evaluation/evaluate_all.py` at `2026-12-05T05:24:50.254487+00:00`.

## 1. Building Detector (YOLOv8s — xBD)
- **Smoke test:** `False` (`epochs=25`, `imgsz=640`)
- **mAP50:** `0.6097`
- **mAP50-95:** `0.3175`
- **Precision:** `0.777`
- **Recall:** `0.5449` (Target: >= 0.80)

## 2. Damage Severity Classifier (ResNet50 — xBD Crops)
- **Smoke test:** `False` (`train=106189`, `val=17387`, `test=18388`)
- **Best Validation Macro-F1:** `0.4342`
- **Test Accuracy:** `0.4213`
- **Test Macro-F1:** `0.2963` (Target: >= 0.60)
- **Recall (`major_damage`):** `0.0462` (Target: >= 0.60)
- **Recall (`destroyed`):** `0.8493` (Target: >= 0.80)

### Per-Class Test Metrics
| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| `no_damage` | 0.6052 | 0.6445 | 0.6242 | 9187 |
| `minor_damage` | 0.3665 | 0.0599 | 0.1029 | 5779 |
| `major_damage` | 0.0308 | 0.0462 | 0.0369 | 1776 |
| `destroyed` | 0.2799 | 0.8493 | 0.421 | 1646 |

- Confusion matrix saved at `reports/damage_classifier/confusion_matrix.png` and `reports/damage_classifier/confusion_matrix.json`.

## 3. Survivor Detector (Two-Stage YOLOv8s — VisDrone -> SARD)
- **Smoke test:** `False`
- **VisDrone val:** `{"mAP50": 0.032, "mAP50_95": 0.0142, "precision": 0.1475, "recall": 0.0551}`
- **SARD val:** `{"mAP50": 0.9076, "mAP50_95": 0.5687, "precision": 0.9416, "recall": 0.8319}`
- **Chosen threshold:** `{"confidence_threshold": 0.02, "val_precision_at_threshold": 0.5021, "val_recall_at_threshold": 0.9275, "rule": "maximize recall subject to precision >= 0.5", "used_fallback": false}`
- **Tiled vs Standard validation comparison:** `{"images_evaluated": 8, "confidence_threshold": 0.02, "standard_total_detections": 186, "tiled_total_detections": 636, "standard_avg_ms": 30.33, "tiled_avg_ms": 111.31}`

## 4. End-to-End Pipeline Latency & Samples (`scripts/e2e_demo.py`)
- **Images evaluated:** `12`
- **Median end-to-end latency:** `1220.86 ms`
- **p95 end-to-end latency:** `2651.31 ms`

| # | Domain | Filename | GPS Source | Buildings | Worst Class | Survivors | Priority | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `xbd_test` | `hurricane-matthew_00000000_post_disaster.png` | `manual` | 9 | `destroyed` | 3 | 10 (CRITICAL) | 2651.31 |
| 2 | `xbd_test` | `hurricane-matthew_00000001_post_disaster.png` | `manual` | 0 | `None` | 1 | 1 (LOW) | 973.74 |
| 3 | `xbd_test` | `hurricane-matthew_00000002_post_disaster.png` | `manual` | 1 | `no_damage` | 1 | 1 (LOW) | 1118.19 |
| 4 | `xbd_test` | `hurricane-matthew_00000003_post_disaster.png` | `manual` | 25 | `destroyed` | 1 | 8 (HIGH) | 5106.48 |
| 5 | `visdrone_val` | `0000001_02999_d_0000005.jpg` | `manual` | 8 | `no_damage` | 5 | 3 (MEDIUM) | 1948.81 |
| 6 | `visdrone_val` | `0000001_03499_d_0000006.jpg` | `manual` | 10 | `major_damage` | 9 | 8 (HIGH) | 2294.41 |
| 7 | `visdrone_val` | `0000001_03999_d_0000007.jpg` | `manual` | 3 | `major_damage` | 13 | 8 (HIGH) | 1277.5 |
| 8 | `visdrone_val` | `0000001_04527_d_0000008.jpg` | `manual` | 7 | `major_damage` | 49 | 8 (HIGH) | 1730.1 |
| 9 | `sard_val` | `gss1007_jpg.rf.efc15b26b138ce05cd67dacceade4d3a.jpg` | `none` | 0 | `None` | 1 | 1 (LOW) | 801.53 |
| 10 | `sard_val` | `gss1009_jpg.rf.0f51d42e5c53bd18c4b08bf7fbc7846f.jpg` | `none` | 0 | `None` | 0 | 0 (LOW) | 812.56 |
| 11 | `sard_val` | `gss1009_jpg.rf.1354971ff455973bfb7975ec14493ee6.jpg` | `none` | 0 | `None` | 0 | 0 (LOW) | 999.03 |
| 12 | `sard_val` | `gss1009_jpg.rf.219801e0bc681b08c69b4e6e6f86195b.jpg` | `none` | 2 | `no_damage` | 2 | 2 (LOW) | 1164.21 |

## 5. Domain-Gap Qualitative Check (Satellite xBD vs Real Drone Imagery)
**Status: Qualitative only** (VisDrone2019-DET and SARD contain oblique/low-altitude drone scenes without ground-truth building damage labels).

- `visdrone_val` / `0000001_02999_d_0000005.jpg` -> predicted `buildings=8` (`worst=no_damage`), `survivors=5`, saved to `reports/samples/05_visdrone_val_0000001_02999_d_0000005_annotated.jpg`.
- `visdrone_val` / `0000001_03499_d_0000006.jpg` -> predicted `buildings=10` (`worst=major_damage`), `survivors=9`, saved to `reports/samples/06_visdrone_val_0000001_03499_d_0000006_annotated.jpg`.
- `visdrone_val` / `0000001_03999_d_0000007.jpg` -> predicted `buildings=3` (`worst=major_damage`), `survivors=13`, saved to `reports/samples/07_visdrone_val_0000001_03999_d_0000007_annotated.jpg`.
- `visdrone_val` / `0000001_04527_d_0000008.jpg` -> predicted `buildings=7` (`worst=major_damage`), `survivors=49`, saved to `reports/samples/08_visdrone_val_0000001_04527_d_0000008_annotated.jpg`.
- `sard_val` / `gss1007_jpg.rf.efc15b26b138ce05cd67dacceade4d3a.jpg` -> predicted `buildings=0` (`worst=None`), `survivors=1`, saved to `reports/samples/09_sard_val_gss1007_jpg.rf.efc15b26b138ce05cd67dacceade4d3a_annotated.jpg`.
- `sard_val` / `gss1009_jpg.rf.0f51d42e5c53bd18c4b08bf7fbc7846f.jpg` -> predicted `buildings=0` (`worst=None`), `survivors=0`, saved to `reports/samples/10_sard_val_gss1009_jpg.rf.0f51d42e5c53bd18c4b08bf7fbc7846f_annotated.jpg`.
- `sard_val` / `gss1009_jpg.rf.1354971ff455973bfb7975ec14493ee6.jpg` -> predicted `buildings=0` (`worst=None`), `survivors=0`, saved to `reports/samples/11_sard_val_gss1009_jpg.rf.1354971ff455973bfb7975ec14493ee6_annotated.jpg`.
- `sard_val` / `gss1009_jpg.rf.219801e0bc681b08c69b4e6e6f86195b.jpg` -> predicted `buildings=2` (`worst=no_damage`), `survivors=2`, saved to `reports/samples/12_sard_val_gss1009_jpg.rf.219801e0bc681b08c69b4e6e6f86195b_annotated.jpg`.

**Observation:** Because xBD uses nadir 1024x1024 satellite tiles while VisDrone/SARD use oblique/low-altitude UAV viewpoints, building roof scale and perspective shift significantly; current weights are Colab T4 GPU-trained weights (see LIMITATIONS_AND_REQUIREMENTS.md for domain-gap, threshold, and class-separation caveats). Annotated outputs should be inspected visually in `reports/samples/`.
