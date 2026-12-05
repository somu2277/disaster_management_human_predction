"""EXIF GPS extraction (DMS -> decimal degrees) and coordinate source selection."""

from __future__ import annotations

import io
from typing import Any

from PIL import ExifTags, Image

from disaster_shared import GpsInfo

GPS_TAG_ID = next((k for k, v in ExifTags.TAGS.items() if v == "GPSInfo"), 34853)


def _ratio_to_float(val: Any) -> float:
    if isinstance(val, tuple) and len(val) == 2:
        num, den = val
        return float(num) / float(den) if den else 0.0
    return float(val)


def _dms_to_decimal(dms: Any, ref: str) -> float | None:
    if not dms or len(dms) != 3:
        return None
    deg = _ratio_to_float(dms[0])
    minutes = _ratio_to_float(dms[1])
    seconds = _ratio_to_float(dms[2])
    decimal = deg + (minutes / 60.0) + (seconds / 3600.0)
    if str(ref).upper() in {"S", "W"}:
        decimal = -abs(decimal)
    return round(decimal, 6)


def extract_exif_gps(raw_bytes: bytes) -> tuple[float, float] | None:
    """Extract (lat, lon) decimal degrees from image EXIF GPSInfo IFD if present."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            exif = img.getexif()
            if not exif:
                return None
            gps_ifd = exif.get_ifd(GPS_TAG_ID) if hasattr(exif, "get_ifd") else exif.get(GPS_TAG_ID)
            if not gps_ifd:
                return None

            decoded = {ExifTags.GPSTAGS.get(k, k): v for k, v in dict(gps_ifd).items()}
            lat_dms = decoded.get("GPSLatitude")
            lat_ref = decoded.get("GPSLatitudeRef", "N")
            lon_dms = decoded.get("GPSLongitude")
            lon_ref = decoded.get("GPSLongitudeRef", "E")
            if isinstance(lat_ref, bytes):
                lat_ref = lat_ref.decode(errors="ignore")
            if isinstance(lon_ref, bytes):
                lon_ref = lon_ref.decode(errors="ignore")

            lat = _dms_to_decimal(lat_dms, str(lat_ref))
            lon = _dms_to_decimal(lon_dms, str(lon_ref))
            if lat is None or lon is None:
                return None
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                return None
            return (lat, lon)
    except Exception:  # noqa: BLE001
        return None


def resolve_gps(
    raw_bytes: bytes,
    manual_lat: float | None = None,
    manual_lon: float | None = None,
) -> GpsInfo:
    """Determine GPS coordinates strictly from EXIF or manual input; never invent."""
    exif_coords = extract_exif_gps(raw_bytes)
    if exif_coords is not None:
        return GpsInfo(lat=exif_coords[0], lon=exif_coords[1], source="exif")

    if manual_lat is not None and manual_lon is not None:
        if not (-90.0 <= manual_lat <= 90.0 and -180.0 <= manual_lon <= 180.0):
            raise ValueError(f"Manual coordinates out of range: lat={manual_lat}, lon={manual_lon}")
        return GpsInfo(lat=round(float(manual_lat), 6), lon=round(float(manual_lon), 6), source="manual")

    return GpsInfo(lat=None, lon=None, source="none")
