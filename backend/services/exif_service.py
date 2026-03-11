"""
EXIF metadata extraction using Pillow.
Handles GPS, timestamps, camera info, and orientation.
"""
import struct
from datetime import datetime
from pathlib import Path
from typing import Optional

from PIL import Image, ExifTags, TiffImagePlugin

# Map tag name → numeric tag id
_TAG_IDS = {v: k for k, v in ExifTags.TAGS.items()}
_GPSTAG_IDS = {v: k for k, v in ExifTags.GPSTAGS.items()}


def _rational_to_float(value) -> Optional[float]:
    """Convert IFDRational or (num, denom) tuple to float."""
    try:
        if isinstance(value, tuple) and len(value) == 2:
            return value[0] / value[1] if value[1] != 0 else None
        return float(value)
    except Exception:
        return None


def _parse_gps_coord(coord_data, ref: str) -> Optional[float]:
    """Convert GPS degrees/minutes/seconds to decimal degrees."""
    try:
        deg = _rational_to_float(coord_data[0])
        mn  = _rational_to_float(coord_data[1])
        sec = _rational_to_float(coord_data[2])
        if deg is None or mn is None or sec is None:
            return None
        decimal = deg + mn / 60 + sec / 3600
        if ref in ("S", "W"):
            decimal = -decimal
        return decimal
    except Exception:
        return None


def extract_exif(image_path: Path) -> dict:
    """
    Extract EXIF metadata from an image file.

    Returns a dict with keys:
        taken_at, lat, lon, camera, orientation, width, height, format, file_size
    """
    result: dict = {
        "taken_at": None,
        "lat": None,
        "lon": None,
        "camera": None,
        "orientation": 1,
        "width": None,
        "height": None,
        "format": None,
        "file_size": None,
    }

    try:
        result["file_size"] = image_path.stat().st_size
    except OSError:
        pass

    try:
        with Image.open(image_path) as img:
            result["width"]  = img.width
            result["height"] = img.height
            result["format"] = img.format

            # ── Basic EXIF ────────────────────────────────────────────────
            raw_exif = img._getexif()  # type: ignore[attr-defined]
            if raw_exif is None:
                return result

            exif: dict = {}
            for tag_id, val in raw_exif.items():
                tag = ExifTags.TAGS.get(tag_id, tag_id)
                exif[tag] = val

            # Orientation
            result["orientation"] = exif.get("Orientation", 1)

            # Camera model
            make  = exif.get("Make", "")
            model = exif.get("Model", "")
            if make or model:
                result["camera"] = f"{make} {model}".strip()

            # Timestamp — prefer DateTimeOriginal, fallback to DateTime
            for ts_key in ("DateTimeOriginal", "DateTimeDigitized", "DateTime"):
                ts_str = exif.get(ts_key)
                if ts_str:
                    try:
                        result["taken_at"] = datetime.strptime(
                            str(ts_str), "%Y:%m:%d %H:%M:%S"
                        )
                        break
                    except ValueError:
                        continue

            # ── GPS ───────────────────────────────────────────────────────
            gps_info_raw = exif.get("GPSInfo")
            if isinstance(gps_info_raw, dict):
                gps: dict = {}
                for gps_tag_id, val in gps_info_raw.items():
                    tag = ExifTags.GPSTAGS.get(gps_tag_id, gps_tag_id)
                    gps[tag] = val

                lat_data = gps.get("GPSLatitude")
                lat_ref  = gps.get("GPSLatitudeRef", "N")
                lon_data = gps.get("GPSLongitude")
                lon_ref  = gps.get("GPSLongitudeRef", "E")

                if lat_data and lon_data:
                    result["lat"] = _parse_gps_coord(lat_data, lat_ref)
                    result["lon"] = _parse_gps_coord(lon_data, lon_ref)

    except Exception:
        # Non-fatal: return what we have
        pass

    return result


def get_file_hash(image_path: Path, chunk_size: int = 8192) -> str:
    """Fast partial hash (first 8KB) for duplicate detection."""
    import hashlib
    h = hashlib.sha256()
    try:
        with open(image_path, "rb") as f:
            h.update(f.read(chunk_size))
    except OSError:
        pass
    return h.hexdigest()


def apply_orientation(img: Image.Image, orientation: int) -> Image.Image:
    """Rotate/flip image based on EXIF orientation tag."""
    ops = {
        2: (Image.FLIP_LEFT_RIGHT, None),
        3: (None, 180),
        4: (Image.FLIP_TOP_BOTTOM, None),
        5: (Image.FLIP_LEFT_RIGHT, 270),
        6: (None, 270),
        7: (Image.FLIP_LEFT_RIGHT, 90),
        8: (None, 90),
    }
    if orientation in ops:
        flip, angle = ops[orientation]
        if flip is not None:
            img = img.transpose(flip)
        if angle is not None:
            img = img.rotate(angle, expand=True)
    return img
