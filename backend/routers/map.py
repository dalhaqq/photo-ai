from __future__ import annotations

from typing import List

from fastapi import APIRouter

from backend.database import get_db
from backend.models import MapPhoto

router = APIRouter()


@router.get("/api/map", response_model=List[MapPhoto])
async def get_map_photos():
    db = await get_db()
    rows = await (
        await db.execute(
            """
            SELECT id, lat, lon, taken_at FROM photos
            WHERE lat IS NOT NULL AND lon IS NOT NULL AND is_duplicate = 0
            ORDER BY taken_at DESC
            """
        )
    ).fetchall()

    return [
        MapPhoto(
            id=r["id"], lat=r["lat"], lon=r["lon"],
            thumbnail_url=f"/api/thumbnail/{r['id']}",
            taken_at=r["taken_at"],
        )
        for r in rows
    ]
