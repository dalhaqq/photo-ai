from __future__ import annotations

from typing import List

from fastapi import APIRouter, Query

from backend.database import get_db, row_to_dict
from backend.deps import photo_to_summary
from backend.models import ClusterSummary, PaginatedPhotos

router = APIRouter()


@router.get("/api/clusters", response_model=List[ClusterSummary])
async def list_clusters():
    db = await get_db()
    rows = await (
        await db.execute(
            "SELECT id, name, count, representative_photo_id FROM photo_clusters ORDER BY count DESC"
        )
    ).fetchall()

    result = []
    for r in rows:
        d = row_to_dict(r)
        cover = f"/api/thumbnail/{d['representative_photo_id']}" if d["representative_photo_id"] else None
        result.append(ClusterSummary(id=d["id"], name=d["name"], count=d["count"], cover_url=cover))
    return result


@router.get("/api/clusters/{cluster_id}/photos", response_model=PaginatedPhotos)
async def get_cluster_photos(
    cluster_id: int,
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
):
    db = await get_db()
    total_row = await (
        await db.execute(
            "SELECT COUNT(*) FROM photos WHERE cluster_id = ? AND is_duplicate = 0", (cluster_id,)
        )
    ).fetchone()

    rows = await (
        await db.execute(
            "SELECT * FROM photos WHERE cluster_id = ? AND is_duplicate = 0 ORDER BY taken_at DESC NULLS LAST LIMIT ? OFFSET ?",
            (cluster_id, limit, offset),
        )
    ).fetchall()

    return PaginatedPhotos(
        photos=[photo_to_summary(row_to_dict(r)) for r in rows],
        total=total_row[0],
        offset=offset,
        limit=limit,
    )
