"""Shared dependencies used across routers."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from backend.models import PhotoDetail, PhotoSummary

_executor = ThreadPoolExecutor(max_workers=2)


def _photo_urls(photo_id: int) -> dict:
    return {"thumbnail_url": f"/api/thumbnail/{photo_id}", "full_url": f"/api/full/{photo_id}"}


def photo_to_summary(row: dict) -> PhotoSummary:
    return PhotoSummary.model_validate({**row, **_photo_urls(row["id"])})


def photo_to_detail(row: dict, faces: list) -> PhotoDetail:
    return PhotoDetail.model_validate({
        **row,
        **_photo_urls(row["id"]),
        "orientation": row.get("orientation") or 1,
        "faces": faces,
    })
