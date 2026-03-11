"""
SQLite database setup and helper functions.
Uses aiosqlite for async access from FastAPI.
"""
import asyncio
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator, Optional

import aiosqlite

from backend.config import DB_PATH

# ─── Schema ──────────────────────────────────────────────────────────────────

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS photos (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    path             TEXT    UNIQUE NOT NULL,
    filename         TEXT    NOT NULL,
    file_hash        TEXT,
    width            INTEGER,
    height           INTEGER,
    format           TEXT,
    file_size        INTEGER,
    thumbnail_path   TEXT,
    caption          TEXT,
    taken_at         DATETIME,
    created_at       DATETIME DEFAULT CURRENT_TIMESTAMP,
    lat              REAL,
    lon              REAL,
    camera           TEXT,
    orientation      INTEGER DEFAULT 1,
    embedding_index  INTEGER,        -- row in numpy / FAISS
    cluster_id       INTEGER,
    is_duplicate     INTEGER DEFAULT 0,
    duplicate_of     INTEGER,
    indexed_at       DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (duplicate_of) REFERENCES photos(id)
);

CREATE INDEX IF NOT EXISTS idx_photos_taken_at     ON photos(taken_at);
CREATE INDEX IF NOT EXISTS idx_photos_cluster_id   ON photos(cluster_id);
CREATE INDEX IF NOT EXISTS idx_photos_is_duplicate ON photos(is_duplicate);
CREATE INDEX IF NOT EXISTS idx_photos_lat_lon      ON photos(lat, lon);

CREATE TABLE IF NOT EXISTS faces (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_id     INTEGER NOT NULL,
    cluster_id   INTEGER,
    bbox_x       REAL,
    bbox_y       REAL,
    bbox_w       REAL,
    bbox_h       REAL,
    confidence   REAL,
    embedding    BLOB,     -- raw float32 bytes
    face_path    TEXT,     -- cropped face thumbnail
    FOREIGN KEY (photo_id) REFERENCES photos(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_faces_photo_id   ON faces(photo_id);
CREATE INDEX IF NOT EXISTS idx_faces_cluster_id ON faces(cluster_id);

CREATE TABLE IF NOT EXISTS face_clusters (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    name                 TEXT,
    representative_face_id INTEGER,
    count                INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS photo_clusters (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    name                  TEXT,
    representative_photo_id INTEGER,
    count                 INTEGER DEFAULT 0,
    cluster_type          TEXT DEFAULT 'auto'
);

CREATE TABLE IF NOT EXISTS albums (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT    NOT NULL,
    album_type TEXT    DEFAULT 'manual',
    query      TEXT,
    cover_photo_id INTEGER,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS album_photos (
    album_id  INTEGER NOT NULL,
    photo_id  INTEGER NOT NULL,
    added_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (album_id, photo_id),
    FOREIGN KEY (album_id)  REFERENCES albums(id) ON DELETE CASCADE,
    FOREIGN KEY (photo_id)  REFERENCES photos(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS index_jobs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    status      TEXT DEFAULT 'pending',   -- pending | running | done | error
    total       INTEGER DEFAULT 0,
    processed   INTEGER DEFAULT 0,
    started_at  DATETIME,
    finished_at DATETIME,
    error_msg   TEXT
);
"""

# ─── Connection Pool (simple singleton for FastAPI lifespan) ─────────────────

_db: Optional[aiosqlite.Connection] = None


async def get_db() -> aiosqlite.Connection:
    """Return the shared DB connection (opened during lifespan)."""
    global _db
    if _db is None:
        _db = await aiosqlite.connect(str(DB_PATH))
        _db.row_factory = aiosqlite.Row
        await _db.executescript(SCHEMA_SQL)
        await _db.commit()
    return _db


async def close_db() -> None:
    global _db
    if _db is not None:
        await _db.close()
        _db = None


@asynccontextmanager
async def db_context() -> AsyncGenerator[aiosqlite.Connection, None]:
    """Async context manager for a fresh connection (useful in scripts)."""
    conn = await aiosqlite.connect(str(DB_PATH))
    conn.row_factory = aiosqlite.Row
    try:
        await conn.executescript(SCHEMA_SQL)
        await conn.commit()
        yield conn
    finally:
        await conn.close()


# ─── Sync helpers (for CLI scripts / background threads) ─────────────────────

def get_sync_db() -> sqlite3.Connection:
    """Return a synchronous SQLite connection (for CLI scripts)."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


# ─── Row helpers ─────────────────────────────────────────────────────────────

def row_to_dict(row) -> dict:
    return dict(row) if row else {}
