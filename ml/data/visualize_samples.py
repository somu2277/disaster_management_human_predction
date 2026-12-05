"""Phase 3e: Render 20 random labeled sample overlays per prepared dataset for visual inspection."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import cv2

from ml.data.common import IMAGE_EXTENSIONS, PROCESSED_DATA_DIR, REPO_ROOT


def render_yolo_overlays(
    dataset_name: str,
    images_dir: Path,
    labels_dir: Path,
    out_dir: Path,
    class_label: str,
    color_bgr: tuple[int, int, int],
    n_samples: int = 20,
    seed: int = 42,
) -> list[Path]:
    """Draw YOLO bounding boxes on up to n_samples random images and save overlays."""
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    # Prefer images with at least one box so overlays demonstrate actual labels
    non_empty = [
        p
        for p in imgs
        if (labels_dir / f"{p.stem}.txt").is_file()
        and (labels_dir / f"{p.stem}.txt").read_text(encoding="utf-8").strip() != ""
    ]
    pool = non_empty if len(non_empty) >= n_samples else imgs
    rng = random.Random(seed)
    chosen = rng.sample(pool, min(n_samples, len(pool)))

    saved: list[Path] = []
    for idx, img_path in enumerate(chosen, start=1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        box_count = 0
        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                xc, yc, bw, bh = map(float, parts[1:5])
                x1 = int(round((xc - bw / 2.0) * w))
                y1 = int(round((yc - bh / 2.0) * h))
                x2 = int(round((xc + bw / 2.0) * w))
                y2 = int(round((yc + bh / 2.0) * h))
                cv2.rectangle(img, (x1, y1), (x2, y2), color_bgr, 2)
                box_count += 1
        cv2.putText(
            img,
            f"{dataset_name} | {class_label}: {box_count} boxes",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color_bgr,
            2,
            cv2.LINE_AA,
        )
        out_path = out_dir / f"{idx:02d}_{img_path.stem}.jpg"
        cv2.imwrite(str(out_path), img)
        saved.append(out_path)
    return saved


def render_xbd_crop_overlays(
    metadata_csv: Path,
    out_dir: Path,
    n_samples: int = 20,
    seed: int = 42,
) -> list[Path]:
    """Save 20 random labeled xBD damage crop samples annotated with class and disaster."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with metadata_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    rng = random.Random(seed)
    chosen = rng.sample(rows, min(n_samples, len(rows)))
    saved: list[Path] = []

    color_map = {
        "no_damage": (0, 200, 0),
        "minor_damage": (0, 220, 255),
        "major_damage": (0, 140, 255),
        "destroyed": (0, 0, 255),
    }

    for idx, row in enumerate(chosen, start=1):
        crop_path = REPO_ROOT / row["crop_path"]
        img = cv2.imread(str(crop_path))
        if img is None:
            continue
        # Resize tiny crops up for readable visual inspection
        h, w = img.shape[:2]
        scale = max(1.0, 256.0 / max(h, w))
        if scale > 1.0:
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
        label = row["label"]
        color = color_map.get(label, (255, 255, 255))
        cv2.rectangle(img, (2, 2), (img.shape[1] - 3, img.shape[0] - 3), color, 3)
        cv2.putText(
            img,
            f"{label} ({row['split']})",
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )
        out_path = out_dir / f"{idx:02d}_{label}_{Path(row['crop_path']).stem}.jpg"
        cv2.imwrite(str(out_path), img)
        saved.append(out_path)
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Render 20 visual verification overlays per prepared dataset.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["visdrone_person", "sard_person", "xbd_buildings", "xbd_crops"],
    )
    parser.add_argument("--samples", type=int, default=20)
    args = parser.parse_args()

    checks_root = REPO_ROOT / "reports" / "data_checks" / "overlays"
    for name in args.datasets:
        if name == "visdrone_person":
            ds = PROCESSED_DATA_DIR / "visdrone_person"
            if (ds / "images" / "train").is_dir():
                saved = render_yolo_overlays(
                    "visdrone_person",
                    ds / "images" / "train",
                    ds / "labels" / "train",
                    checks_root / "visdrone_person",
                    "person",
                    (255, 0, 200),
                    n_samples=args.samples,
                )
                print(f"[overlays] visdrone_person: {len(saved)} samples saved", flush=True)
        elif name == "sard_person":
            ds = PROCESSED_DATA_DIR / "sard_person"
            if (ds / "images" / "train").is_dir():
                saved = render_yolo_overlays(
                    "sard_person",
                    ds / "images" / "train",
                    ds / "labels" / "train",
                    checks_root / "sard_person",
                    "person",
                    (255, 0, 200),
                    n_samples=args.samples,
                )
                print(f"[overlays] sard_person: {len(saved)} samples saved", flush=True)
        elif name == "xbd_buildings":
            ds = PROCESSED_DATA_DIR / "xbd_buildings"
            if (ds / "images" / "train").is_dir():
                saved = render_yolo_overlays(
                    "xbd_buildings",
                    ds / "images" / "train",
                    ds / "labels" / "train",
                    checks_root / "xbd_buildings",
                    "building",
                    (0, 200, 255),
                    n_samples=args.samples,
                )
                print(f"[overlays] xbd_buildings: {len(saved)} samples saved", flush=True)
        elif name == "xbd_crops":
            csv_path = PROCESSED_DATA_DIR / "xbd_crops" / "metadata.csv"
            if csv_path.is_file():
                saved = render_xbd_crop_overlays(
                    csv_path,
                    checks_root / "xbd_crops",
                    n_samples=args.samples,
                )
                print(f"[overlays] xbd_crops: {len(saved)} samples saved", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
