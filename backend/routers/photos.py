from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from backend.database import get_db, row_to_dict
from backend.deps import photo_to_summary, photo_to_detail
from backend.models import FaceSummary, PaginatedPhotos, PhotoDetail, SimilarResult
from backend.config import SIMILAR_TOP_K
from backend.services import search_service

router = APIRouter()

MEDIA_TYPES = {
    "JPEG": "image/jpeg", "JPG": "image/jpeg",
    "PNG":  "image/png",  "GIF": "image/gif",
    "WEBP": "image/webp", "BMP": "image/bmp",
}


@router.get("/api/photos", response_model=PaginatedPhotos)
async def list_photos(
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    order: str = Query("taken_at", pattern="^(taken_at|indexed_at|filename)$"),
    show_duplicates: bool = Query(False),
    captioned_only: bool = Query(False),
    cluster_id: Optional[int] = Query(None),
):
    db = await get_db()
    filters = ["1=1"]
    params: list = []

    if not show_duplicates:
        filters.append("is_duplicate = 0")
    if captioned_only:
        filters.append("caption IS NOT NULL AND caption != ''")
    if cluster_id is not None:
        filters.append("cluster_id = ?")
        params.append(cluster_id)

    where = " AND ".join(filters)
    order_sql = f"{order} DESC NULLS LAST"

    total_row = await (await db.execute(f"SELECT COUNT(*) FROM photos WHERE {where}", params)).fetchone()
    rows = await (
        await db.execute(
            f"SELECT * FROM photos WHERE {where} ORDER BY {order_sql} LIMIT ? OFFSET ?",
            params + [limit, offset],
        )
    ).fetchall()

    return PaginatedPhotos(
        photos=[photo_to_summary(row_to_dict(r)) for r in rows],
        total=total_row[0],
        offset=offset,
        limit=limit,
    )


@router.get("/api/photos/{photo_id}", response_model=PhotoDetail)
async def get_photo(photo_id: int):
    db = await get_db()
    row = await (await db.execute("SELECT * FROM photos WHERE id = ?", (photo_id,))).fetchone()
    if not row:
        raise HTTPException(404, "Photo not found")

    face_rows = await (
        await db.execute(
            "SELECT id, cluster_id, bbox_x, bbox_y, bbox_w, bbox_h, confidence, face_path FROM faces WHERE photo_id = ?",
            (photo_id,),
        )
    ).fetchall()

    faces = [
        FaceSummary(
            id=f["id"], cluster_id=f["cluster_id"],
            bbox_x=f["bbox_x"], bbox_y=f["bbox_y"],
            bbox_w=f["bbox_w"], bbox_h=f["bbox_h"],
            confidence=f["confidence"], face_path=f["face_path"],
        )
        for f in [row_to_dict(fr) for fr in face_rows]
    ]
    return photo_to_detail(row_to_dict(row), faces)


@router.get("/api/photos/{photo_id}/similar", response_model=SimilarResult)
async def get_similar(photo_id: int):
    db = await get_db()
    row = await (
        await db.execute("SELECT embedding_index FROM photos WHERE id = ?", (photo_id,))
    ).fetchone()

    if not row or row["embedding_index"] is None:
        return SimilarResult(photos=[], photo_id=photo_id)

    pairs = search_service.search_by_embedding_index(row["embedding_index"], top_k=SIMILAR_TOP_K + 1)
    if not pairs:
        return SimilarResult(photos=[], photo_id=photo_id)

    similar_ids = [pid for pid, _ in pairs]
    placeholders = ",".join("?" * len(similar_ids))
    rows = await (
        await db.execute(f"SELECT * FROM photos WHERE id IN ({placeholders})", similar_ids)
    ).fetchall()

    id_to_row = {row_to_dict(r)["id"]: row_to_dict(r) for r in rows}
    photos = [photo_to_summary(id_to_row[pid]) for pid in similar_ids if pid in id_to_row]
    return SimilarResult(photos=photos, photo_id=photo_id)


@router.get("/api/thumbnail/{photo_id}")
async def serve_thumbnail(photo_id: int):
    db = await get_db()
    row = await (
        await db.execute("SELECT thumbnail_path FROM photos WHERE id = ?", (photo_id,))
    ).fetchone()
    if not row or not row["thumbnail_path"]:
        raise HTTPException(404, "Thumbnail not found")
    p = Path(row["thumbnail_path"])
    if not p.exists():
        raise HTTPException(404, "Thumbnail file missing")
    return FileResponse(str(p), media_type="image/jpeg")


@router.get("/api/full/{photo_id}")
async def serve_full(photo_id: int):
    db = await get_db()
    row = await (
        await db.execute("SELECT path, format FROM photos WHERE id = ?", (photo_id,))
    ).fetchone()
    if not row:
        raise HTTPException(404, "Photo not found")
    p = Path(row["path"])
    if not p.exists():
        raise HTTPException(404, "Photo file missing")
    mime = MEDIA_TYPES.get((row["format"] or "").upper(), "image/jpeg")
    return FileResponse(str(p), media_type=mime)
