from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException

from backend.config import settings
from backend.deps import _executor
from backend.models import IndexRequest, IndexStatus

router = APIRouter()


@router.post("/api/index", response_model=IndexStatus)
async def trigger_index(req: IndexRequest, background_tasks: BackgroundTasks):
    from backend.services.indexing_service import run_indexing, get_job_status

    if get_job_status().get("status") == "running":
        raise HTTPException(409, "Indexing already in progress")

    photos_dir = Path(req.photos_dir) if req.photos_dir else settings.photos_dir

    def _run():
        run_indexing(photos_dir=photos_dir, force_reindex=req.force_reindex)

    background_tasks.add_task(
        asyncio.get_event_loop().run_in_executor, _executor, _run
    )
    return IndexStatus(job_id=0, status="started", total=0, processed=0, progress_pct=0.0)


@router.get("/api/index/status", response_model=IndexStatus)
async def index_status():
    from backend.services.indexing_service import get_job_status

    s = get_job_status()
    total = s.get("total", 0)
    processed = s.get("processed", 0)
    pct = (processed / total * 100) if total > 0 else 0.0

    return IndexStatus(
        job_id=s.get("job_id") or 0,
        status=s.get("status", "idle"),
        total=total,
        processed=processed,
        progress_pct=round(pct, 1),
        started_at=s.get("started_at"),
        finished_at=s.get("finished_at"),
        error_msg=s.get("error_msg"),
    )
