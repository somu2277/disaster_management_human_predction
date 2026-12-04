"""Shared dataset download, disk-check, hashing, manifest, and validation utilities."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MANIFEST_PATH = DATA_DIR / "MANIFEST.json"


class InsufficientDiskSpaceError(RuntimeError):
    """Raised when free disk space is below the required 2.5x archive threshold."""


class KaggleCredentialsMissingError(RuntimeError):
    """Raised when no Kaggle credentials are found in env or ~/.kaggle."""


def check_disk_space(target_dir: Path, archive_size_bytes: int, multiplier: float = 2.5) -> dict[str, float]:
    """Ensure free space on target_dir's volume is >= multiplier * archive_size_bytes."""
    target_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(target_dir)
    required_bytes = int(archive_size_bytes * multiplier)
    free_gb = usage.free / (1024**3)
    required_gb = required_bytes / (1024**3)
    if usage.free < required_bytes:
        raise InsufficientDiskSpaceError(
            f"Insufficient free disk space at {target_dir}: "
            f"free={free_gb:.2f} GB, required={required_gb:.2f} GB "
            f"({multiplier}x of {archive_size_bytes / (1024**3):.2f} GB archive)."
        )
    return {"free_gb": round(free_gb, 2), "required_gb": round(required_gb, 2)}


def detect_kaggle_credentials() -> tuple[str, Path | None]:
    """Check Kaggle credentials in priority order without exposing secret values.

    Order:
    1. KAGGLE_USERNAME + KAGGLE_KEY environment variables
    2. ~/.kaggle/kaggle.json
    3. ~/.kaggle/access_token
    """
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return ("env_vars", None)

    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"
    if kaggle_json.is_file() and kaggle_json.stat().st_size > 0:
        return ("kaggle.json", kaggle_json)

    access_token = kaggle_dir / "access_token"
    if access_token.is_file() and access_token.stat().st_size > 0:
        return ("access_token", access_token)

    return ("not_found", None)


def configure_kaggle_env() -> str:
    """Validate Kaggle credentials exist and wire access_token into env if needed."""
    source, path = detect_kaggle_credentials()
    if source == "not_found":
        raise KaggleCredentialsMissingError(
            "Kaggle credentials not found. Checked: "
            "(1) KAGGLE_USERNAME + KAGGLE_KEY env vars, "
            "(2) ~/.kaggle/kaggle.json, "
            "(3) ~/.kaggle/access_token."
        )
    if source == "access_token" and path is not None:
        token_text = path.read_text(encoding="utf-8").strip()
        if not token_text:
            raise KaggleCredentialsMissingError("~/.kaggle/access_token is empty.")
        # Newer Kaggle CLI/SDK reads KAGGLE_API_TOKEN or ~/.kaggle/access_token
        os.environ.setdefault("KAGGLE_API_TOKEN", token_text)
    return source


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download_file_resumable(
    url: str,
    dest: Path,
    chunk_size: int = 1024 * 1024,
    timeout: int = 60,
    max_retries: int = 5,
) -> Path:
    """Download a file with HTTP Range resume support and transient-error retries."""
    import time

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    part_path = dest.with_suffix(dest.suffix + ".part")
    last_exc: Exception | None = None

    for attempt in range(1, max_retries + 1):
        existing_bytes = part_path.stat().st_size if part_path.exists() else 0
        headers = {}
        if existing_bytes > 0:
            headers["Range"] = f"bytes={existing_bytes}-"

        try:
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
                if resp.status_code == 416:
                    part_path.replace(dest)
                    return dest
                resp.raise_for_status()

                if existing_bytes > 0 and resp.status_code == 200:
                    existing_bytes = 0
                    mode = "wb"
                elif existing_bytes > 0 and resp.status_code == 206:
                    mode = "ab"
                else:
                    mode = "wb"

                total_size = int(resp.headers.get("Content-Length", "0")) + existing_bytes
                downloaded = existing_bytes
                last_pct = -1

                with part_path.open(mode) as f:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size > 0:
                            pct = int((downloaded * 100) / total_size)
                            if pct >= last_pct + 10:
                                last_pct = pct
                                print(
                                    f"[download] {dest.name}: {pct}% "
                                    f"({downloaded / (1024**2):.1f}/{total_size / (1024**2):.1f} MB)",
                                    flush=True,
                                )

            part_path.replace(dest)
            return dest
        except requests.RequestException as exc:
            last_exc = exc
            wait_s = min(30, 3 * attempt)
            print(
                f"[download] Attempt {attempt}/{max_retries} failed for {dest.name}: {exc}. "
                f"Retrying in {wait_s}s...",
                flush=True,
            )
            time.sleep(wait_s)

    assert last_exc is not None
    raise last_exc


def kaggle_download_dataset_with_retry(
    slug: str,
    dest_dir: Path,
    max_retries: int = 12,
) -> list[Path]:
    """Download Kaggle dataset archive(s) into dest_dir with transient-error retries."""
    import time

    configure_kaggle_env()
    from kaggle.api.kaggle_api_extended import KaggleApi

    dest_dir.mkdir(parents=True, exist_ok=True)
    last_exc: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            api = KaggleApi()
            api.authenticate()
            api.dataset_download_files(slug, path=str(dest_dir), unzip=False, quiet=True)
            zips = sorted(p for p in dest_dir.glob("*.zip") if p.stat().st_size > 0)
            if zips:
                return zips
            raise RuntimeError(f"Kaggle download produced no non-empty zip files for {slug}")
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            wait_s = min(30, 5 * attempt)
            print(
                f"[kaggle] Attempt {attempt}/{max_retries} failed for {slug}: {exc}. "
                f"Retrying in {wait_s}s...",
                flush=True,
            )
            time.sleep(wait_s)

    assert last_exc is not None
    raise last_exc


def safe_extract_archive(archive_path: Path, extract_dir: Path) -> int:
    """Safely extract zip or tar archive and return extracted file count."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    extract_root = extract_dir.resolve()
    extracted_files = 0

    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path, "r") as zf:
            members = zf.infolist()
            for member in members:
                target = (extract_root / member.filename).resolve()
                if not str(target).startswith(str(extract_root)):
                    raise ValueError(f"Unsafe zip member path: {member.filename}")
                zf.extract(member, extract_root)
                if not member.is_dir():
                    extracted_files += 1
    elif tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path, "r:*") as tf:
            members = tf.getmembers()
            for member in members:
                target = (extract_root / member.name).resolve()
                if not str(target).startswith(str(extract_root)):
                    raise ValueError(f"Unsafe tar member path: {member.name}")
                tf.extract(member, extract_root)
                if member.isfile():
                    extracted_files += 1
    else:
        raise ValueError(f"Unsupported archive format: {archive_path}")

    return extracted_files


def update_manifest(
    dataset_key: str,
    entry: dict[str, Any],
    manifest_path: Path = MANIFEST_PATH,
) -> None:
    """Update data/MANIFEST.json idempotently for a dataset key."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        data = {"updated_at": None, "datasets": {}}

    data["updated_at"] = datetime.now(UTC).isoformat()
    data.setdefault("datasets", {})[dataset_key] = entry
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def inspect_images(root_dir: Path, verify_corruption: bool = True) -> dict[str, Any]:
    """Count images under root_dir and optionally verify image headers with Pillow."""
    image_paths = [
        p
        for p in root_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    total_bytes = sum(p.stat().st_size for p in image_paths)
    corrupt: list[str] = []

    if verify_corruption:
        for path in image_paths:
            try:
                with Image.open(path) as img:
                    img.verify()
            except Exception as exc:  # noqa: BLE001
                corrupt.append(f"{path}: {exc}")

    return {
        "image_count": len(image_paths),
        "total_size_mb": round(total_bytes / (1024**2), 2),
        "corrupt_count": len(corrupt),
        "corrupt_samples": corrupt[:20],
    }
