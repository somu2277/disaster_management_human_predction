"""Validate downloaded raw datasets and generate reports/data_checks/download_summary.md."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from ml.data.common import (
    MANIFEST_PATH,
    RAW_DATA_DIR,
    REPO_ROOT,
    inspect_images,
)

VISDRONE_CLASSES = {
    0: "ignored",
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
    11: "others",
}


def check_visdrone(verify_corruption: bool = True) -> dict:
    root = RAW_DATA_DIR / "visdrone"
    if not root.exists():
        return {"present": False}
    img_stats = inspect_images(root, verify_corruption=verify_corruption)
    ann_files = list(root.rglob("annotations/*.txt"))
    class_hist: Counter[str] = Counter()
    for ann in ann_files:
        for line in ann.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split(",")
            if len(parts) >= 6 and parts[5].isdigit():
                cls_id = int(parts[5])
                class_hist[VISDRONE_CLASSES.get(cls_id, f"unknown_{cls_id}")] += 1
    return {
        "present": True,
        **img_stats,
        "annotation_files": len(ann_files),
        "class_histogram": dict(class_hist.most_common()),
    }


def check_xbd(verify_corruption: bool = True) -> dict:
    root = RAW_DATA_DIR / "xbd"
    if not root.exists():
        return {"present": False}
    img_stats = inspect_images(root, verify_corruption=verify_corruption)
    json_files = list(root.rglob("*.json"))
    subtype_hist: Counter[str] = Counter()
    for jf in json_files:
        try:
            payload = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        for feat in payload.get("features", {}).get("xy", []):
            props = feat.get("properties", {})
            subtype = props.get("subtype")
            if subtype:
                subtype_hist[str(subtype)] += 1
    return {
        "present": True,
        **img_stats,
        "json_label_files": len(json_files),
        "damage_subtype_histogram": dict(subtype_hist.most_common()),
    }


def check_sard(verify_corruption: bool = True) -> dict:
    root = RAW_DATA_DIR / "sard"
    if not root.exists():
        return {"present": False}
    img_stats = inspect_images(root, verify_corruption=verify_corruption)
    txt_files = [p for p in root.rglob("*.txt") if p.name.lower() != "classes.txt"]
    class_hist: Counter[str] = Counter()
    for tf in txt_files:
        for line in tf.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if parts and parts[0].isdigit():
                class_hist[parts[0]] += 1
    return {
        "present": True,
        **img_stats,
        "label_txt_files": len(txt_files),
        "raw_class_id_histogram": dict(class_hist.most_common()),
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Validate raw datasets and write data check report.")
    parser.add_argument("--skip-corrupt-check", action="store_true")
    args = parser.parse_args()
    verify = not args.skip_corrupt_check

    report = {
        "visdrone": check_visdrone(verify_corruption=verify),
        "xbd": check_xbd(verify_corruption=verify),
        "sard": check_sard(verify_corruption=verify),
        "manifest_exists": MANIFEST_PATH.exists(),
    }

    out_dir = REPO_ROOT / "reports" / "data_checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "download_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = ["# Raw Dataset Validation Report", ""]
    for name in ("xbd", "visdrone", "sard"):
        info = report[name]
        lines.append(f"## {name.upper()}")
        if not info.get("present"):
            lines.append("- Status: **NOT PRESENT**")
            lines.append("")
            continue
        lines.append(f"- Images: `{info['image_count']}` (`{info['total_size_mb']} MB`)")
        lines.append(f"- Corrupt images: `{info['corrupt_count']}`")
        for key in ("json_label_files", "annotation_files", "label_txt_files"):
            if key in info:
                lines.append(f"- {key}: `{info[key]}`")
        for hist_key in ("damage_subtype_histogram", "class_histogram", "raw_class_id_histogram"):
            if hist_key in info:
                lines.append(f"- {hist_key}: `{json.dumps(info[hist_key])}`")
        lines.append("")

    (out_dir / "download_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
