from __future__ import annotations

from pathlib import Path
from typing import List

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from backend.database import get_db, row_to_dict
from backend.deps import photo_to_summary
from backend.models import PersonDetail, PersonSummary, RenamePersonRequest

router = APIRouter()


@router.get("/api/people", response_model=List[PersonSummary])
async def list_people():
    db = await get_db()
    rows = await (
        await db.execute(
            """
            SELECT fc.id, fc.name, COUNT(DISTINCT fa.photo_id) AS count,
                   fc.representative_face_id, f.face_path
            FROM face_clusters fc
            LEFT JOIN faces fa ON fa.cluster_id = fc.id
            LEFT JOIN faces f ON f.id = fc.representative_face_id
            WHERE fc.id >= 0
            GROUP BY fc.id
            ORDER BY count DESC
            """
        )
    ).fetchall()

    result = []
    for r in rows:
        d = row_to_dict(r)
        cover_url = None
        if d.get("face_path") and Path(d["face_path"]).exists():
            cover_url = f"/api/face/{d['representative_face_id']}"
        result.append(PersonSummary(
            id=d["id"], name=d["name"], count=d["count"], cover_face_url=cover_url,
        ))
    return result


@router.get("/api/people/{person_id}", response_model=PersonDetail)
async def get_person(
    person_id: int,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    db = await get_db()
    cluster_row = await (
        await db.execute("SELECT id, name FROM face_clusters WHERE id = ?", (person_id,))
    ).fetchone()
    if not cluster_row:
        raise HTTPException(404, "Person not found")

    photo_count_row = await (
        await db.execute(
            "SELECT COUNT(DISTINCT photo_id) FROM faces WHERE cluster_id = ?", (person_id,)
        )
    ).fetchone()

    photo_rows = await (
        await db.execute(
            """
            SELECT DISTINCT p.* FROM photos p
            JOIN faces f ON f.photo_id = p.id
            WHERE f.cluster_id = ?
            ORDER BY p.taken_at DESC
            LIMIT ? OFFSET ?
            """,
            (person_id, limit, offset),
        )
    ).fetchall()

    return PersonDetail(
        id=cluster_row["id"],
        name=cluster_row["name"],
        count=photo_count_row[0],
        photos=[photo_to_summary(row_to_dict(r)) for r in photo_rows],
    )


@router.put("/api/people/{person_id}")
async def rename_person(person_id: int, req: RenamePersonRequest):
    db = await get_db()
    await db.execute("UPDATE face_clusters SET name = ? WHERE id = ?", (req.name, person_id))
    await db.commit()
    return {"ok": True, "id": person_id, "name": req.name}


@router.get("/api/face/{face_id}")
async def serve_face(face_id: int):
    db = await get_db()
    row = await (
        await db.execute("SELECT face_path FROM faces WHERE id = ?", (face_id,))
    ).fetchone()
    if not row or not row["face_path"]:
        raise HTTPException(404, "Face not found")
    p = Path(row["face_path"])
    if not p.exists():
        raise HTTPException(404, "Face image missing")
    return FileResponse(str(p), media_type="image/jpeg")
