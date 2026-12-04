"""Resumable downloader for VisDrone2019-DET into data/raw/visdrone."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ml.data.common import (
    MANIFEST_PATH,
    RAW_DATA_DIR,
    check_disk_space,
    download_file_resumable,
    inspect_images,
    safe_extract_archive,
    sha256_file,
    update_manifest,
)

# Standard Ultralytics-hosted VisDrone2019-DET splits (~2.3 GB total compressed)
VISDRONE_SPLITS: dict[str, dict[str, object]] = {
    "VisDrone2019-DET-train": {
        "url": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip",
        "approx_bytes": 1_550_000_000,
        "min_files": 6000,
    },
    "VisDrone2019-DET-val": {
        "url": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip",
        "approx_bytes": 80_000_000,
        "min_files": 500,
    },
    "VisDrone2019-DET-test-dev": {
        "url": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-test-dev.zip",
        "approx_bytes": 320_000_000,
        "min_files": 1500,
    },
}


def download_visdrone(verify_corruption: bool = True, keep_archives: bool = False) -> dict[str, object]:
    """Download, verify, extract, and manifest VisDrone2019-DET."""
    target_dir = RAW_DATA_DIR / "visdrone"
    archives_dir = target_dir / "_archives"
    total_approx = sum(int(meta["approx_bytes"]) for meta in VISDRONE_SPLITS.values())

    disk_info = check_disk_space(target_dir, total_approx, multiplier=2.5)
    print(f"[visdrone] Disk check passed: {disk_info}", flush=True)

    import json

    archive_hashes: dict[str, str] = {}
    if MANIFEST_PATH.exists():
        existing_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        archive_hashes.update(
            existing_manifest.get("datasets", {}).get("visdrone2019_det", {}).get("archive_sha256", {})
        )
    extracted_counts: dict[str, int] = {}

    for split_name, meta in VISDRONE_SPLITS.items():
        split_dir = target_dir / split_name
        existing_imgs = list((split_dir / "images").glob("*")) if (split_dir / "images").exists() else []
        if len(existing_imgs) >= int(meta["min_files"]) // 2:
            print(f"[visdrone] {split_name} already extracted ({len(existing_imgs)} images), skipping.", flush=True)
            extracted_counts[split_name] = len(existing_imgs)
            continue

        url = str(meta["url"])
        archive_path = archives_dir / f"{split_name}.zip"
        print(f"[visdrone] Downloading {split_name} from {url}...", flush=True)
        download_file_resumable(url, archive_path)

        digest = sha256_file(archive_path)
        archive_hashes[archive_path.name] = digest
        print(f"[visdrone] {archive_path.name} SHA-256: {digest}", flush=True)

        count = safe_extract_archive(archive_path, target_dir)
        if count < int(meta["min_files"]):
            raise RuntimeError(
                f"Extraction verification failed for {split_name}: got {count} files, expected >= {meta['min_files']}"
            )
        extracted_counts[split_name] = count
        print(f"[visdrone] Extracted {count} files for {split_name}", flush=True)

        if not keep_archives:
            archive_path.unlink()
            print(f"[visdrone] Verified and removed archive {archive_path.name}", flush=True)

    if archives_dir.exists() and not any(archives_dir.iterdir()):
        archives_dir.rmdir()

    stats = inspect_images(target_dir, verify_corruption=verify_corruption)
    if stats["corrupt_count"] > 0:
        raise RuntimeError(f"Corrupt images detected in VisDrone: {stats['corrupt_samples']}")

    ann_count = len(list(target_dir.rglob("annotations/*.txt")))
    entry = {
        "source": "https://github.com/ultralytics/assets/releases/tag/v0.0.0 (mirror of VisDrone/VisDrone-Dataset)",
        "license": "VisDrone Academic / Research Dataset Terms",
        "path": str(target_dir),
        "archive_sha256": archive_hashes,
        "extracted_counts": extracted_counts,
        "annotation_txt_count": ann_count,
        **stats,
    }
    update_manifest("visdrone2019_det", entry)
    print(f"[visdrone] Complete: {stats['image_count']} images, {ann_count} annotation files", flush=True)
    return entry


def main() -> int:
    parser = argparse.ArgumentParser(description="Download VisDrone2019-DET dataset.")
    parser.add_argument("--skip-corrupt-check", action="store_true")
    parser.add_argument("--keep-archives", action="store_true")
    args = parser.parse_args()
    try:
        download_visdrone(
            verify_corruption=not args.skip_corrupt_check,
            keep_archives=args.keep_archives,
        )
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"[visdrone] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
