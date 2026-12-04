"""Resumable Kaggle downloader for SARD (Search And Rescue Dataset) into data/raw/sard."""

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

SARD_SLUG = "nikolasgegenava/sard-search-and-rescue"
SARD_APPROX_BYTES = 1_500_000_000  # ~1.5 GB conservative estimate


def download_sard(verify_corruption: bool = True, keep_archives: bool = False) -> dict[str, object]:
    """Download, verify, extract, and manifest SARD dataset."""
    try:
        cred_source = configure_kaggle_env()
        print(f"[sard] Kaggle credentials: found ({cred_source})", flush=True)
    except KaggleCredentialsMissingError as exc:
        print("[sard] Kaggle credentials: not found", file=sys.stderr, flush=True)
        raise exc

    target_dir = RAW_DATA_DIR / "sard"
    archives_dir = target_dir / "_archives"

    existing_txts = list(target_dir.rglob("*.txt"))
    existing_imgs = list(target_dir.rglob("*.jpg")) + list(target_dir.rglob("*.png"))
    if len(existing_imgs) >= 100 and len(existing_txts) >= 100:
        print(
            f"[sard] Already extracted ({len(existing_imgs)} images, {len(existing_txts)} label txts), verifying...",
            flush=True,
        )
        stats = inspect_images(target_dir, verify_corruption=verify_corruption)
        entry = {
            "source": f"kaggle:{SARD_SLUG}",
            "license": "See Kaggle dataset license (academic research)",
            "path": str(target_dir),
            "label_txt_count": len(existing_txts),
            **stats,
        }
        update_manifest("sard", entry)
        return entry

    disk_info = check_disk_space(target_dir, SARD_APPROX_BYTES, multiplier=2.5)
    print(f"[sard] Disk check passed: {disk_info}", flush=True)

    has_partial = archives_dir.exists() and any(archives_dir.glob("*.kaggle-partial"))
    archives = (
        sorted(p for p in archives_dir.glob("*.zip") if p.stat().st_size > 0)
        if archives_dir.exists()
        else []
    )
    if not archives or has_partial:
        print(f"[sard] Downloading Kaggle dataset {SARD_SLUG} (resuming if partial exists)...", flush=True)
        archives = kaggle_download_dataset_with_retry(SARD_SLUG, archives_dir)

    archive_hashes: dict[str, str] = {}
    total_extracted = 0
    for arch in archives:
        digest = sha256_file(arch)
        archive_hashes[arch.name] = digest
        print(f"[sard] {arch.name} SHA-256: {digest}", flush=True)
        count = safe_extract_archive(arch, target_dir)
        if count < 50:
            raise RuntimeError(f"Extraction yielded unexpectedly few files ({count}) from {arch.name}")
        total_extracted += count
        if not keep_archives:
            arch.unlink()
            print(f"[sard] Verified and removed archive {arch.name}", flush=True)

    if archives_dir.exists() and not any(archives_dir.iterdir()):
        archives_dir.rmdir()

    stats = inspect_images(target_dir, verify_corruption=verify_corruption)
    if stats["corrupt_count"] > 0:
        raise RuntimeError(f"Corrupt images detected in SARD: {stats['corrupt_samples']}")

    txt_count = len(list(target_dir.rglob("*.txt")))
    entry = {
        "source": f"kaggle:{SARD_SLUG}",
        "license": "See Kaggle dataset license (academic research)",
        "path": str(target_dir),
        "archive_sha256": archive_hashes,
        "extracted_file_count": total_extracted,
        "label_txt_count": txt_count,
        **stats,
    }
    update_manifest("sard", entry)
    print(f"[sard] Complete: {stats['image_count']} images, {txt_count} label txt files", flush=True)
    return entry


def main() -> int:
    parser = argparse.ArgumentParser(description="Download SARD dataset from Kaggle.")
    parser.add_argument("--skip-corrupt-check", action="store_true")
    parser.add_argument("--keep-archives", action="store_true")
    args = parser.parse_args()
    try:
        download_sard(
            verify_corruption=not args.skip_corrupt_check,
            keep_archives=args.keep_archives,
        )
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"[sard] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
