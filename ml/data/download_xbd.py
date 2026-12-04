"""Resumable Kaggle downloader for xBD (xView2 Challenge train + test) into data/raw/xbd."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ml.data.common import (
    RAW_DATA_DIR,
    KaggleCredentialsMissingError,
    check_disk_space,
    configure_kaggle_env,
    inspect_images,
    kaggle_download_dataset_with_retry,
    safe_extract_archive,
    sha256_file,
    update_manifest,
)

PRIMARY_SLUG = "tunguz/xview2-challenge-dataset-train-and-test"
FALLBACK_SLUG = "qianlanzz/xbd-dataset"
PRIMARY_APPROX_BYTES = 11_500_000_000  # ~11 GB
FALLBACK_APPROX_BYTES = 31_000_000_000  # ~31 GB


def download_xbd(
    use_fallback: bool = False,
    verify_corruption: bool = True,
    keep_archives: bool = False,
) -> dict[str, object]:
    """Download, verify, extract, and manifest the xBD dataset."""
    try:
        cred_source = configure_kaggle_env()
        print(f"[xbd] Kaggle credentials: found ({cred_source})", flush=True)
    except KaggleCredentialsMissingError as exc:
        print("[xbd] Kaggle credentials: not found", file=sys.stderr, flush=True)
        raise exc

    slug = FALLBACK_SLUG if use_fallback else PRIMARY_SLUG
    approx_bytes = FALLBACK_APPROX_BYTES if use_fallback else PRIMARY_APPROX_BYTES

    target_dir = RAW_DATA_DIR / "xbd"
    archives_dir = target_dir / "_archives"

    existing_jsons = list(target_dir.rglob("*.json"))
    existing_imgs = list(target_dir.rglob("*.png")) + list(target_dir.rglob("*.jpg"))
    if len(existing_jsons) >= 1000 and len(existing_imgs) >= 1000:
        print(
            f"[xbd] Already extracted ({len(existing_imgs)} images, {len(existing_jsons)} JSONs), verifying...",
            flush=True,
        )
        stats = inspect_images(target_dir, verify_corruption=verify_corruption)
        entry = {
            "source": f"kaggle:{slug}",
            "license": "CC BY-NC-SA 4.0 (xBD non-commercial academic use)",
            "path": str(target_dir),
            "json_label_count": len(existing_jsons),
            **stats,
        }
        update_manifest("xbd", entry)
        return entry

    disk_info = check_disk_space(target_dir, approx_bytes, multiplier=2.5)
    print(f"[xbd] Disk check passed for {slug}: {disk_info}", flush=True)

    has_partial = archives_dir.exists() and any(archives_dir.glob("*.kaggle-partial"))
    archives = (
        sorted(p for p in archives_dir.glob("*.zip") if p.stat().st_size > 0)
        if archives_dir.exists()
        else []
    )
    if not archives or has_partial:
        print(f"[xbd] Downloading Kaggle dataset {slug} (resuming if partial exists)...", flush=True)
        archives = kaggle_download_dataset_with_retry(slug, archives_dir)

    archive_hashes: dict[str, str] = {}
    total_extracted = 0
    for arch in archives:
        digest = sha256_file(arch)
        archive_hashes[arch.name] = digest
        print(f"[xbd] {arch.name} SHA-256: {digest}", flush=True)
        count = safe_extract_archive(arch, target_dir)
        if count < 100:
            raise RuntimeError(f"Extraction yielded unexpectedly few files ({count}) from {arch.name}")
        total_extracted += count
        if not keep_archives:
            arch.unlink()
            print(f"[xbd] Verified and removed archive {arch.name}", flush=True)

    if archives_dir.exists() and not any(archives_dir.iterdir()):
        archives_dir.rmdir()

    stats = inspect_images(target_dir, verify_corruption=verify_corruption)
    if stats["corrupt_count"] > 0:
        raise RuntimeError(f"Corrupt images detected in xBD: {stats['corrupt_samples']}")

    json_count = len(list(target_dir.rglob("*.json")))
    entry = {
        "source": f"kaggle:{slug}",
        "license": "CC BY-NC-SA 4.0 (xBD non-commercial academic use)",
        "path": str(target_dir),
        "archive_sha256": archive_hashes,
        "extracted_file_count": total_extracted,
        "json_label_count": json_count,
        **stats,
    }
    update_manifest("xbd", entry)
    print(f"[xbd] Complete: {stats['image_count']} images, {json_count} JSON labels", flush=True)
    return entry


def main() -> int:
    parser = argparse.ArgumentParser(description="Download xBD dataset from Kaggle.")
    parser.add_argument("--fallback", action="store_true", help="Use fallback Kaggle slug qianlanzz/xbd-dataset")
    parser.add_argument("--skip-corrupt-check", action="store_true")
    parser.add_argument("--keep-archives", action="store_true")
    args = parser.parse_args()
    try:
        download_xbd(
            use_fallback=args.fallback,
            verify_corruption=not args.skip_corrupt_check,
            keep_archives=args.keep_archives,
        )
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"[xbd] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
