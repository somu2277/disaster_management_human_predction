"""Shared image validation and hashing utilities across microservices."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

from PIL import Image, ImageOps

ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG"}


class ImageValidationError(Exception):
    """Raised when uploaded image bytes fail size, format, or dimension checks."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def sha256_short(path: Path, length: int = 12) -> str:
    """Return short SHA-256 hex digest for a checkpoint/artifact file."""
    if not path.is_file():
        return "missing"
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()[:length]


def validate_and_open_image(
    raw_bytes: bytes,
    max_bytes: int = 25 * 1024 * 1024,
    max_side: int = 8000,
) -> tuple[Image.Image, str]:
    """Validate size, JPEG/PNG format, and max side; return (RGB PIL image, original format)."""
    if not raw_bytes:
        raise ImageValidationError(400, "Empty file upload.")
    if len(raw_bytes) > max_bytes:
        raise ImageValidationError(
            413,
            f"File too large ({len(raw_bytes)} bytes). Max allowed is {max_bytes} bytes (25 MB).",
        )
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            fmt = (probe.format or "").upper()
            if fmt not in ALLOWED_IMAGE_FORMATS:
                raise ImageValidationError(
                    415,
                    f"Unsupported image format '{fmt}'. Only JPEG and PNG are accepted.",
                )
            width, height = probe.size
            if max(width, height) > max_side:
                raise ImageValidationError(
                    422,
                    f"Image dimensions {width}x{height} exceed max side {max_side}px.",
                )
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fixed = ImageOps.exif_transpose(img)
            return fixed.convert("RGB"), fmt
    except ImageValidationError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ImageValidationError(400, f"Invalid or corrupt image file: {exc}") from exc
