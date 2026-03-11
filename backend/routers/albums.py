from __future__ import annotations

import asyncio
from typing import List

import numpy as np
from fastapi import APIRouter, HTTPException, Query

from backend.config import EMBEDDINGS_NPY_PATH, PHOTO_IDS_NPY_PATH
from backend.database import get_db, row_to_dict
from backend.deps import _executor, photo_to_summary
from backend.models import AlbumDetail, AlbumSummary, CreateAlbumRequest

router = APIRouter()


@router.get("/api/albums", response_model=List[AlbumSummary])
async def list_albums():
    db = await get_db()
    rows = await (
        await db.execute(
            """
            SELECT a.id, a.name, a.album_type, a.created_at,
                   COUNT(ap.photo_id) as count, a.cover_photo_id
            FROM albums a
            LEFT JOIN album_photos ap ON ap.album_id = a.id
            GROUP BY a.id
            ORDER BY a.created_at DESC
            """
        )
    ).fetchall()

    result = []
    for r in rows:
        d = row_to_dict(r)
        cover_url = f"/api/thumbnail/{d['cover_photo_id']}" if d["cover_photo_id"] else None
        result.append(AlbumSummary(
            id=d["id"], name=d["name"], album_type=d["album_type"],
            count=d["count"], cover_url=cover_url, created_at=d["created_at"],
        ))
    return result


@router.get("/api/albums/{album_id}", response_model=AlbumDetail)
async def get_album(
    album_id: int,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    db = await get_db()
    album_row = await (
        await db.execute(
            "SELECT id, name, album_type, created_at FROM albums WHERE id = ?", (album_id,)
        )
    ).fetchone()
    if not album_row:
        raise HTTPException(404, "Album not found")

    total_count = (await (await db.execute(
        "SELECT COUNT(*) FROM album_photos WHERE album_id = ?", (album_id,)
    )).fetchone())[0]

    photo_rows = await (
        await db.execute(
            """
            SELECT p.* FROM photos p
            JOIN album_photos ap ON ap.photo_id = p.id
            WHERE ap.album_id = ?
            ORDER BY p.taken_at DESC NULLS LAST
            LIMIT ? OFFSET ?
            """,
            (album_id, limit, offset),
        )
    ).fetchall()

    d = row_to_dict(album_row)
    return AlbumDetail(
        id=d["id"], name=d["name"], album_type=d["album_type"],
        count=total_count, created_at=d["created_at"],
        photos=[photo_to_summary(row_to_dict(r)) for r in photo_rows],
    )


@router.post("/api/albums", response_model=AlbumSummary)
async def create_album(req: CreateAlbumRequest):
    db = await get_db()
    cur = await db.execute(
        "INSERT INTO albums (name, album_type) VALUES (?, 'manual')", (req.name,)
    )
    album_id = cur.lastrowid
    for pid in req.photo_ids:
        await db.execute(
            "INSERT OR IGNORE INTO album_photos (album_id, photo_id) VALUES (?,?)",
            (album_id, pid),
        )
    await db.commit()

    cover_url = f"/api/thumbnail/{req.photo_ids[0]}" if req.photo_ids else None
    return AlbumSummary(
        id=album_id, name=req.name, album_type="manual",
        count=len(req.photo_ids), cover_url=cover_url,
    )


@router.post("/api/albums/smart/rebuild")
async def rebuild_smart_albums():
    from backend.services.clustering_service import assign_smart_albums

    if not EMBEDDINGS_NPY_PATH.exists():
        raise HTTPException(400, "No embeddings found. Run indexing first.")

    embs = np.load(str(EMBEDDINGS_NPY_PATH))
    ids = np.load(str(PHOTO_IDS_NPY_PATH))

    loop = asyncio.get_event_loop()
    album_map = await loop.run_in_executor(_executor, assign_smart_albums, embs, ids)

    db = await get_db()
    await db.execute("DELETE FROM album_photos WHERE album_id IN (SELECT id FROM albums WHERE album_type='smart')")
    await db.execute("DELETE FROM albums WHERE album_type='smart'")

    created = []
    for album_name, photo_ids in album_map.items():
        if not photo_ids:
            continue
        cur = await db.execute(
            "INSERT INTO albums (name, album_type, cover_photo_id) VALUES (?, 'smart', ?)",
            (album_name, photo_ids[0]),
        )
        album_id = cur.lastrowid
        for pid in photo_ids:
            await db.execute(
                "INSERT OR IGNORE INTO album_photos (album_id, photo_id) VALUES (?,?)",
                (album_id, pid),
            )
        created.append({"name": album_name, "count": len(photo_ids)})

    await db.commit()
    return {"created": created}
