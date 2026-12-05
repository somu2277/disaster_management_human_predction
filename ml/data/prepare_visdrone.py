"""Phase 3c: Convert raw VisDrone2019-DET annotations into a YOLO person-only dataset."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image

from ml.data.common import PROCESSED_DATA_DIR, RAW_DATA_DIR, REPO_ROOT

PERSON_CATEGORY_IDS = {1, 2}  # 1=pedestrian, 2=people -> 0=person


def convert_visdrone_split(
    raw_split_dir: Path,
    out_images_dir: Path,
    out_labels_dir: Path,
) -> dict[str, int]:
    """Convert one VisDrone2019-DET split to YOLO single-class person labels."""
    in_images = raw_split_dir / "images"
    in_anns = raw_split_dir / "annotations"
    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_labels_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "images": 0,
        "images_with_person": 0,
        "person_boxes": 0,
        "dropped_other_boxes": 0,
        "dropped_invalid_boxes": 0,
    }

    for img_path in sorted(in_images.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        ann_path = in_anns / f"{img_path.stem}.txt"
        with Image.open(img_path) as im:
            img_w, img_h = im.size

        yolo_lines: list[str] = []
        if ann_path.is_file():
            for raw_line in ann_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = [p.strip() for p in raw_line.strip().split(",") if p.strip() != ""]
                if len(parts) < 6:
                    continue
                try:
                    x, y, w, h = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
                    cat = int(parts[5])
                except ValueError:
                    continue

                if cat not in PERSON_CATEGORY_IDS:
                    stats["dropped_other_boxes"] += 1
                    continue

                x1 = max(0.0, min(float(img_w), x))
                y1 = max(0.0, min(float(img_h), y))
                x2 = max(0.0, min(float(img_w), x + w))
                y2 = max(0.0, min(float(img_h), y + h))
                bw = x2 - x1
                bh = y2 - y1
                if bw <= 1.0 or bh <= 1.0:
                    stats["dropped_invalid_boxes"] += 1
                    continue

                xc = ((x1 + x2) / 2.0) / img_w
                yc = ((y1 + y2) / 2.0) / img_h
                wn = bw / img_w
                hn = bh / img_h
                yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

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


def prepare_visdrone() -> dict[str, object]:
    """Build data/processed/visdrone_person with train/val/test YOLO splits and data.yaml."""
    raw_root = RAW_DATA_DIR / "visdrone"
    out_root = PROCESSED_DATA_DIR / "visdrone_person"
    out_root.mkdir(parents=True, exist_ok=True)

    split_map = {
        "train": raw_root / "VisDrone2019-DET-train",
        "val": raw_root / "VisDrone2019-DET-val",
        "test": raw_root / "VisDrone2019-DET-test-dev",
    }

    summary: dict[str, object] = {"dataset": "visdrone_person", "splits": {}}
    for split_name, raw_split_dir in split_map.items():
        if not raw_split_dir.exists():
            raise FileNotFoundError(f"Missing VisDrone split directory: {raw_split_dir}")
        split_stats = convert_visdrone_split(
            raw_split_dir=raw_split_dir,
            out_images_dir=out_root / "images" / split_name,
            out_labels_dir=out_root / "labels" / split_name,
        )
        summary["splits"][split_name] = split_stats  # type: ignore[index]
        print(f"[prepare_visdrone] {split_name}: {split_stats}", flush=True)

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
    (checks_dir / "visdrone_person_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare VisDrone person-only YOLO dataset.")
    parser.parse_args()
    prepare_visdrone()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
