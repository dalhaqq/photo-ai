from __future__ import annotations

from fastapi import APIRouter

from backend.config import DB_PATH, FAISS_INDEX_PATH
from backend.database import get_db
from backend.models import SystemStats

router = APIRouter()


@router.get("/api/stats", response_model=SystemStats)
async def get_stats():
    db = await get_db()

    async def scalar(sql: str) -> int:
        return (await (await db.execute(sql)).fetchone())[0]

    total_photos   = await scalar("SELECT COUNT(*) FROM photos")
    indexed_photos = await scalar("SELECT COUNT(*) FROM photos WHERE embedding_index IS NOT NULL")
    total_faces    = await scalar("SELECT COUNT(*) FROM faces")
    total_people   = await scalar("SELECT COUNT(*) FROM face_clusters")
    total_albums   = await scalar("SELECT COUNT(*) FROM albums")
    total_clusters = await scalar("SELECT COUNT(*) FROM photo_clusters")
    duplicates     = await scalar("SELECT COUNT(*) FROM photos WHERE is_duplicate=1")
    with_gps       = await scalar("SELECT COUNT(*) FROM photos WHERE lat IS NOT NULL")
    with_captions  = await scalar("SELECT COUNT(*) FROM photos WHERE caption IS NOT NULL")

    db_size  = DB_PATH.stat().st_size / 1e6 if DB_PATH.exists() else 0
    idx_size = FAISS_INDEX_PATH.stat().st_size / 1e6 if FAISS_INDEX_PATH.exists() else 0

    return SystemStats(
        total_photos=total_photos,
        indexed_photos=indexed_photos,
        total_faces=total_faces,
        total_people=total_people,
        total_albums=total_albums,
        total_clusters=total_clusters,
        duplicates_found=duplicates,
        photos_with_gps=with_gps,
        photos_with_captions=with_captions,
        db_size_mb=round(db_size, 2),
        index_size_mb=round(idx_size, 2),
    )
