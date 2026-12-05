"""Phase 3a & 3b: Prepare xBD damage classification crops and YOLO building-detection dataset."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from shapely import wkt

from disaster_shared import DAMAGE_CLASSES
from ml.data.common import PROCESSED_DATA_DIR, RAW_DATA_DIR, REPO_ROOT

SUBTYPE_MAP = {
    "no-damage": "no_damage",
    "minor-damage": "minor_damage",
    "major-damage": "major_damage",
    "destroyed": "destroyed",
}

# Balanced event-grouped splits (zero event leakage & zero image leakage across splits,
# with all 4 damage classes represented in train, val, and test).
EVENT_SPLIT_OVERRIDES = {
    "hurricane-florence": "val",
    "santa-rosa-wildfire": "val",
    "hurricane-matthew": "test",
    "midwest-flooding": "test",
}


def _find_labeled_post_pairs(raw_xbd_dir: Path) -> list[tuple[Path, Path]]:
    """Discover labeled post-disaster (image_path, label_json_path) pairs."""
    pairs: list[tuple[Path, Path]] = []
    for json_path in sorted(raw_xbd_dir.rglob("*_post_disaster.json")):
        stem = json_path.stem
        candidates = [
            json_path.parent.parent / "images" / f"{stem}.png",
            json_path.parent.parent / "images" / f"{stem}.jpg",
            json_path.with_suffix(".png"),
            json_path.with_suffix(".jpg"),
        ]
        img_path = next((c for c in candidates if c.is_file()), None)
        if img_path is not None:
            pairs.append((img_path, json_path))
    return pairs


def _assign_event_grouped_split(
    img_path: Path,
    json_path: Path,
    payload: dict,
) -> tuple[str, str]:
    """Return (split_name, disaster_name) using event-level grouping with zero leakage."""
    meta = payload.get("metadata", {})
    disaster = str(meta.get("disaster") or img_path.stem.split("_")[0] or "unknown")
    split = EVENT_SPLIT_OVERRIDES.get(disaster, "train")
    return split, disaster


def _crop_with_padding(
    img: Image.Image,
    minx: float,
    miny: float,
    maxx: float,
    maxy: float,
    pad_ratio: float = 0.15,
) -> tuple[Image.Image, tuple[int, int, int, int]] | None:
    """Crop polygon bounding box with pad_ratio context padding; return None if short side < 16 px."""
    img_w, img_h = img.size
    bw = maxx - minx
    bh = maxy - miny
    if bw <= 0 or bh <= 0:
        return None

    pad_x = bw * pad_ratio
    pad_y = bh * pad_ratio

    x1 = max(0, int(round(minx - pad_x)))
    y1 = max(0, int(round(miny - pad_y)))
    x2 = min(img_w, int(round(maxx + pad_x)))
    y2 = min(img_h, int(round(maxy + pad_y)))

    cw = x2 - x1
    ch = y2 - y1
    if min(cw, ch) < 16:
        return None

    return img.crop((x1, y1, x2, y2)), (x1, y1, x2, y2)


def _copy_competition_test_images(raw_xbd_dir: Path, yolo_root: Path) -> int:
    """Copy unlabeled Kaggle test/test/images/*_post_*.png tiles for qualitative/E2E inference."""
    comp_dir = yolo_root / "images" / "competition_test"
    comp_dir.mkdir(parents=True, exist_ok=True)
    test_images_dir = raw_xbd_dir / "test" / "test" / "images"
    if not test_images_dir.is_dir():
        return 0
    copied = 0
    for img_p in sorted(test_images_dir.glob("*_post_*.png")):
        dest = comp_dir / img_p.name
        if not dest.exists():
            shutil.copy2(img_p, dest)
        copied += 1
    return copied


def prepare_xbd(
    pad_ratio: float = 0.15,
    max_images: int | None = None,
) -> dict[str, object]:
    """Build data/processed/xbd_crops and data/processed/xbd_buildings from raw xBD."""
    raw_root = RAW_DATA_DIR / "xbd"
    pairs = _find_labeled_post_pairs(raw_root)
    if not pairs:
        raise FileNotFoundError(f"No labeled *_post_disaster.json pairs found under {raw_root}")

    if max_images is not None:
        pairs = pairs[:max_images]

    crops_root = PROCESSED_DATA_DIR / "xbd_crops"
    yolo_root = PROCESSED_DATA_DIR / "xbd_buildings"
    crops_root.mkdir(parents=True, exist_ok=True)
    yolo_root.mkdir(parents=True, exist_ok=True)

    # Save fixed class order to models/damage_classifier/class_names.json
    cls_json_path = REPO_ROOT / "models" / "damage_classifier" / "class_names.json"
    cls_json_path.parent.mkdir(parents=True, exist_ok=True)
    cls_json_path.write_text(json.dumps(list(DAMAGE_CLASSES), indent=2), encoding="utf-8")

    csv_path = crops_root / "metadata.csv"
    crop_counts: dict[str, Counter[str]] = defaultdict(Counter)
    image_counts: Counter[str] = Counter()
    yolo_box_counts: Counter[str] = Counter()
    events_per_split: dict[str, set[str]] = defaultdict(set)
    dropped_unclassified = 0
    dropped_too_small = 0

    for split_name in ("train", "val", "test"):
        (crops_root / split_name).mkdir(parents=True, exist_ok=True)
        (yolo_root / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (yolo_root / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["crop_path", "label", "source_image_id", "disaster_name", "bbox", "split"])

        for img_idx, (img_path, json_path) in enumerate(pairs, start=1):
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            split_name, disaster_name = _assign_event_grouped_split(img_path, json_path, payload)
            events_per_split[split_name].add(disaster_name)
            source_image_id = img_path.stem

            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                img_w, img_h = rgb.size

                yolo_lines: list[str] = []
                features = payload.get("features", {}).get("xy", [])

                for feat_idx, feat in enumerate(features):
                    wkt_str = feat.get("wkt")
                    if not wkt_str:
                        continue
                    try:
                        geom = wkt.loads(wkt_str)
                    except Exception:  # noqa: BLE001
                        continue
                    minx, miny, maxx, maxy = geom.bounds

                    # 3b: YOLO building detection includes all valid building polygons
                    bx1 = max(0.0, min(float(img_w), minx))
                    by1 = max(0.0, min(float(img_h), miny))
                    bx2 = max(0.0, min(float(img_w), maxx))
                    by2 = max(0.0, min(float(img_h), maxy))
                    bw = bx2 - bx1
                    bh = by2 - by1
                    if bw > 1.0 and bh > 1.0:
                        xc = ((bx1 + bx2) / 2.0) / img_w
                        yc = ((by1 + by2) / 2.0) / img_h
                        wn = bw / img_w
                        hn = bh / img_h
                        yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

                    # 3a: Damage classifier crop requires known subtype
                    props = feat.get("properties", {})
                    raw_subtype = str(props.get("subtype", "")).strip().lower()
                    mapped_label = SUBTYPE_MAP.get(raw_subtype)
                    if mapped_label is None:
                        dropped_unclassified += 1
                        continue

                    cropped = _crop_with_padding(rgb, minx, miny, maxx, maxy, pad_ratio=pad_ratio)
                    if cropped is None:
                        dropped_too_small += 1
                        continue

                    crop_img, bbox = cropped
                    crop_dir = crops_root / split_name / mapped_label
                    crop_dir.mkdir(parents=True, exist_ok=True)
                    uid = str(props.get("uid") or f"b{feat_idx:04d}")
                    crop_filename = f"{source_image_id}__{uid}.jpg"
                    crop_file = crop_dir / crop_filename
                    if not crop_file.exists():
                        crop_img.save(crop_file, format="JPEG", quality=95)

                    rel_crop_path = crop_file.relative_to(REPO_ROOT).as_posix()
                    writer.writerow(
                        [
                            rel_crop_path,
                            mapped_label,
                            source_image_id,
                            disaster_name,
                            json.dumps(list(bbox)),
                            split_name,
                        ]
                    )
                    crop_counts[split_name][mapped_label] += 1

            # Copy derived image and write YOLO label
            dest_img = yolo_root / "images" / split_name / img_path.name
            if not dest_img.exists():
                shutil.copy2(img_path, dest_img)
            dest_lbl = yolo_root / "labels" / split_name / f"{source_image_id}.txt"
            dest_lbl.write_text(
                "\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
                encoding="utf-8",
            )
            image_counts[split_name] += 1
            yolo_box_counts[split_name] += len(yolo_lines)

            if img_idx % 400 == 0 or img_idx == len(pairs):
                print(f"[prepare_xbd] Processed {img_idx}/{len(pairs)} tiles...", flush=True)

    comp_test_count = _copy_competition_test_images(raw_root, yolo_root)

    data_yaml = (
        f"path: {yolo_root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 1\n"
        "names:\n"
        "  0: building\n"
    )
    (yolo_root / "data.yaml").write_text(data_yaml, encoding="utf-8")

    # Verify zero image leakage and zero event leakage across splits
    split_images: dict[str, set[str]] = defaultdict(set)
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            split_images[row["split"]].add(row["source_image_id"])

    leakage = {
        "image_train_val_overlap": len(split_images["train"] & split_images["val"]),
        "image_train_test_overlap": len(split_images["train"] & split_images["test"]),
        "image_val_test_overlap": len(split_images["val"] & split_images["test"]),
        "event_train_val_overlap": sorted(events_per_split["train"] & events_per_split["val"]),
        "event_train_test_overlap": sorted(events_per_split["train"] & events_per_split["test"]),
        "event_val_test_overlap": sorted(events_per_split["val"] & events_per_split["test"]),
    }

    summary = {
        "dataset": "xbd",
        "total_labeled_post_tiles": len(pairs),
        "competition_unlabeled_post_tiles_copied": comp_test_count,
        "events_per_split": {k: sorted(v) for k, v in events_per_split.items()},
        "images_per_split": dict(image_counts),
        "yolo_building_boxes_per_split": dict(yolo_box_counts),
        "crop_counts_per_split": {k: dict(v) for k, v in crop_counts.items()},
        "dropped_unclassified": dropped_unclassified,
        "dropped_too_small_lt_16px": dropped_too_small,
        "leakage_check": leakage,
    }

    checks_dir = REPO_ROOT / "reports" / "data_checks"
    checks_dir.mkdir(parents=True, exist_ok=True)
    (checks_dir / "xbd_prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare xBD damage crops and YOLO building dataset.")
    parser.add_argument("--pad-ratio", type=float, default=0.15)
    parser.add_argument("--max-images", type=int, default=None)
    args = parser.parse_args()
    prepare_xbd(pad_ratio=args.pad_ratio, max_images=args.max_images)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
