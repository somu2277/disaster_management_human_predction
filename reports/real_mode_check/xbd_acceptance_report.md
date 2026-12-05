# Real-Mode xBD Acceptance Test Report

- **Generated at:** `2026-12-05T05:19:25.153599+00:00`
- **Status:** `PASSED`
- **Mode:** `gateway:http://127.0.0.1:19100`
- **Test images evaluated:** `24`
- **Matched buildings:** `1642` / `5903` ground-truth buildings (`detection_recall=0.2782`)
- **Macro-F1 (matched buildings):** `0.333`
- **Tile worst-class exact match:** `0.4167`

## Per-Class Recall & Precision
| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| `no_damage` | 0.7312 | 0.722 | 0.7266 | 957 |
| `minor_damage` | 0.5736 | 0.3292 | 0.4183 | 568 |
| `major_damage` | 0.1205 | 0.2411 | 0.1607 | 112 |
| `destroyed` | 0.0136 | 0.4 | 0.0263 | 5 |

## Confusion Matrix (rows = ground truth, cols = predicted)
Class order: `['no_damage', 'minor_damage', 'major_damage', 'destroyed']`
```json
[[691, 115, 146, 5], [219, 187, 50, 112], [33, 24, 27, 28], [2, 0, 1, 2]]
```
