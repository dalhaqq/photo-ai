from __future__ import annotations

from collections import defaultdict
from typing import List

from fastapi import APIRouter

from backend.database import get_db, row_to_dict
from backend.deps import photo_to_summary
from backend.models import DuplicateGroup

router = APIRouter()


@router.get("/api/duplicates", response_model=List[DuplicateGroup])
async def list_duplicates():
    db = await get_db()
    original_rows = await (
        await db.execute(
            """
            SELECT * FROM photos
            WHERE id IN (SELECT DISTINCT duplicate_of FROM photos WHERE is_duplicate=1)
            ORDER BY taken_at DESC NULLS LAST
            """
        )
    ).fetchall()

    if not original_rows:
        return []

    orig_ids = [row_to_dict(r)["id"] for r in original_rows]
    placeholders = ",".join("?" * len(orig_ids))
    dup_rows = await (
        await db.execute(
            f"SELECT * FROM photos WHERE duplicate_of IN ({placeholders}) AND is_duplicate=1",
            orig_ids,
        )
    ).fetchall()

    dups_by_orig: dict[int, list] = defaultdict(list)
    for dr in dup_rows:
        d = row_to_dict(dr)
        dups_by_orig[d["duplicate_of"]].append(photo_to_summary(d))

    return [
        DuplicateGroup(
            original_id=(oid := row_to_dict(orig)["id"]),
            original_url=f"/api/thumbnail/{oid}",
            duplicates=dups_by_orig[oid],
        )
        for orig in original_rows
    ]


@router.delete("/api/duplicates/{photo_id}")
async def delete_duplicate(photo_id: int):
    db = await get_db()
    await db.execute(
        "UPDATE photos SET is_duplicate=0, duplicate_of=NULL WHERE id=?", (photo_id,)
    )
    await db.commit()
    return {"ok": True}
