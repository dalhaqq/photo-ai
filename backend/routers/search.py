from __future__ import annotations

import asyncio
import time

from fastapi import APIRouter, HTTPException

from backend.database import get_db, row_to_dict
from backend.deps import _executor, photo_to_summary
from backend.models import SearchRequest, SearchResult
from backend.services import search_service

router = APIRouter()


@router.post("/api/search", response_model=SearchResult)
async def search_photos(req: SearchRequest):
    if not req.query.strip():
        raise HTTPException(400, "Query cannot be empty")

    t0 = time.perf_counter()
    from backend.services.embedding_service import encode_text
    loop = asyncio.get_event_loop()
    text_emb = await loop.run_in_executor(_executor, encode_text, req.query)

    pairs = search_service.search_by_text(text_emb, top_k=req.limit + req.offset)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    if not pairs:
        return SearchResult(photos=[], total=0, query=req.query, search_ms=elapsed_ms)

    page_pairs = pairs[req.offset: req.offset + req.limit]
    photo_ids = [pid for pid, _ in page_pairs]

    db = await get_db()
    placeholders = ",".join("?" * len(photo_ids))
    rows = await (
        await db.execute(f"SELECT * FROM photos WHERE id IN ({placeholders})", photo_ids)
    ).fetchall()

    id_to_row = {row_to_dict(r)["id"]: row_to_dict(r) for r in rows}
    photos = [photo_to_summary(id_to_row[pid]) for pid in photo_ids if pid in id_to_row]

    return SearchResult(
        photos=photos,
        total=len(pairs),
        query=req.query,
        search_ms=round(elapsed_ms, 1),
    )
