"""Phase 3d: Remap raw SARD human labels into a clean YOLO person-only dataset."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml

from ml.data.common import IMAGE_EXTENSIONS, PROCESSED_DATA_DIR, RAW_DATA_DIR, REPO_ROOT


def _find_sard_root(raw_sard_dir: Path) -> Path:
    candidates = [raw_sard_dir / "search-and-rescue", raw_sard_dir]
    for cand in candidates:
        if (cand / "data.yaml").is_file() or (cand / "train" / "images").is_dir():
            return cand
    raise FileNotFoundError(f"Could not locate SARD train/valid directories under {raw_sard_dir}")


def convert_sard_split(
    raw_split_dir: Path,
    out_images_dir: Path,
    out_labels_dir: Path,
    human_class_ids: set[int],
) -> dict[str, int]:
    """Copy images and remap human label class IDs to 0 (person)."""
    in_images = raw_split_dir / "images"
    in_labels = raw_split_dir / "labels"
    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_labels_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "images": 0,
        "images_with_person": 0,
        "person_boxes": 0,
        "dropped_non_human_boxes": 0,
    }

    for img_path in sorted(in_images.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        lbl_path = in_labels / f"{img_path.stem}.txt"
        yolo_lines: list[str] = []
        if lbl_path.is_file():
            for raw_line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = raw_line.strip().split()
                if len(parts) < 5:
                    continue
                try:
                    cls_id = int(float(parts[0]))
                    xc, yc, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
                except ValueError:
                    continue
                if cls_id not in human_class_ids:
                    stats["dropped_non_human_boxes"] += 1
                    continue
                if w <= 0.0 or h <= 0.0:
                    continue
                xc = max(0.0, min(1.0, xc))
                yc = max(0.0, min(1.0, yc))
                w = max(0.0, min(1.0, w))
                h = max(0.0, min(1.0, h))
                yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

        dest_img = out_images_dir / img_path.name
        if not dest_img.exists():
            shutil.copy2(img_path, dest_img)

        dest_lbl = out_labels_dir / f"{img_path.stem}.txt"
        dest_lbl.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

        stats["images"] += 1
        if yolo_lines:
            stats["images_with_person"] += 1
            stats["person_boxes"] += len(yolo_lines)

    return stats


def prepare_sard() -> dict[str, object]:
    """Build data/processed/sard_person with train/val/test YOLO splits and data.yaml."""
    sard_root = _find_sard_root(RAW_DATA_DIR / "sard")
    raw_yaml = sard_root / "data.yaml"
    human_ids = {0}
    raw_names: list[str] = []
    if raw_yaml.is_file():
        meta = yaml.safe_load(raw_yaml.read_text(encoding="utf-8")) or {}
        names = meta.get("names", [])
        if isinstance(names, dict):
            raw_names = [str(names[k]) for k in sorted(names)]
            human_ids = {
                int(k)
                for k, v in names.items()
                if any(tok in str(v).lower() for tok in ("human", "person", "pedestrian", "people"))
            } or {0}
        elif isinstance(names, list):
            raw_names = [str(n) for n in names]
            human_ids = {
                idx
                for idx, n in enumerate(raw_names)
                if any(tok in n.lower() for tok in ("human", "person", "pedestrian", "people"))
            } or {0}

    out_root = PROCESSED_DATA_DIR / "sard_person"
    out_root.mkdir(parents=True, exist_ok=True)

    split_map = {
        "train": sard_root / "train",
        "val": sard_root / "valid" if (sard_root / "valid").is_dir() else sard_root / "val",
        "test": sard_root / "test",
    }

    summary: dict[str, object] = {
        "dataset": "sard_person",
        "raw_names": raw_names,
        "remapped_human_ids": sorted(human_ids),
        "splits": {},
    }

    for split_name, raw_split_dir in split_map.items():
        if not raw_split_dir.exists():
            raise FileNotFoundError(f"Missing SARD split directory: {raw_split_dir}")
        split_stats = convert_sard_split(
            raw_split_dir=raw_split_dir,
            out_images_dir=out_root / "images" / split_name,
            out_labels_dir=out_root / "labels" / split_name,
            human_class_ids=human_ids,
        )
        summary["splits"][split_name] = split_stats  # type: ignore[index]
        print(f"[prepare_sard] {split_name}: {split_stats}", flush=True)

    data_yaml = (
        f"path: {out_root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 1\n"
        "names:\n"
        "  0: person\n"
    )
    (out_root / "data.yaml").write_text(data_yaml, encoding="utf-8")

    checks_dir = REPO_ROOT / "reports" / "data_checks"
    checks_dir.mkdir(parents=True, exist_ok=True)
    (checks_dir / "sard_person_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare SARD person-only YOLO dataset.")
    parser.parse_args()
    prepare_sard()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
