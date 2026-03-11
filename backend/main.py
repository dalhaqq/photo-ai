"""FastAPI application — serves the SPA frontend and all API routes."""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import BASE_DIR, settings
from backend.database import close_db
from backend.deps import _executor
from backend.services import search_service
from backend.routers import albums, clusters, duplicates, index, map, people, photos, search, stats, timeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

FRONTEND_DIR = BASE_DIR / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(_executor, search_service.load_index)
    logger.info("App ready.")
    yield
    await close_db()
    logger.info("App shutdown.")


app = FastAPI(
    title="Photo AI",
    description="Local AI photo management system",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
for router_module in (albums, clusters, duplicates, index, map, people, photos, search, stats, timeline):
    app.include_router(router_module.router)

# Frontend
@app.get("/", include_in_schema=False)
async def serve_spa():
    index_html = FRONTEND_DIR / "index.html"
    if not index_html.exists():
        return JSONResponse({"error": "Frontend not found"}, status_code=404)
    return FileResponse(str(index_html))

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def main():
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level="info",
    )


if __name__ == "__main__":
    main()
