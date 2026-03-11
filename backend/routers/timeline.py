from __future__ import annotations

import calendar
from collections import defaultdict
from datetime import datetime

from fastapi import APIRouter, Query

from backend.database import get_db, row_to_dict
from backend.deps import photo_to_summary
from backend.models import TimelineDay, TimelineMonth, TimelineResponse

router = APIRouter()


@router.get("/api/timeline", response_model=TimelineResponse)
async def get_timeline(limit_per_day: int = Query(10, ge=1, le=50)):
    db = await get_db()
    rows = await (
        await db.execute(
            """
            SELECT id, filename, width, height, format, file_size, caption,
                   taken_at, lat, lon, camera, cluster_id, is_duplicate,
                   thumbnail_path, path
            FROM photos
            WHERE taken_at IS NOT NULL AND is_duplicate = 0
            ORDER BY taken_at DESC
            """
        )
    ).fetchall()

    months: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        d = row_to_dict(r)
        try:
            dt = datetime.fromisoformat(str(d["taken_at"]))
        except Exception:
            continue
        months[(dt.year, dt.month)][dt.date().isoformat()].append(photo_to_summary(d))

    result = []
    for (year, month), days in sorted(months.items(), reverse=True):
        month_days = [
            TimelineDay(date=day_str, count=len(photos), photos=photos[:limit_per_day])
            for day_str, photos in sorted(days.items(), reverse=True)
        ]
        result.append(TimelineMonth(
            year=year, month=month,
            label=f"{calendar.month_name[month]} {year}",
            count=sum(d.count for d in month_days),
            days=month_days,
        ))

    return TimelineResponse(months=result)
