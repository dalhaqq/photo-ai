"""
Photo indexing service.
Orchestrates: scan → thumbnail → CLIP → BLIP → faces → FAISS → clustering.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

from backend.config import (
    CLIP_BATCH_SIZE,
    BLIP_BATCH_SIZE,
    SUPPORTED_EXTENSIONS,
    THUMBNAIL_SIZE,
    THUMBNAIL_WORKERS,
    THUMBNAILS_DIR,
    settings,
)
from backend.database import get_sync_db
from backend.services.exif_service import apply_orientation, extract_exif, get_file_hash
from backend.services.embedding_service import encode_images_batch, load_model as load_clip
from backend.services.search_service import save_index

logger = logging.getLogger(__name__)


# ─── Progress tracking (in-process, shared via module-level dict) ─────────────

_current_job: dict = {
    "job_id": None,
    "status": "idle",
    "total": 0,
    "processed": 0,
    "started_at": None,
    "finished_at": None,
    "error_msg": None,
}
_job_lock = threading.Lock()


def get_job_status() -> dict:
    with _job_lock:
        return dict(_current_job)


def _update_job(**kw) -> None:
    with _job_lock:
        _current_job.update(kw)


# ─── Thumbnail generation ─────────────────────────────────────────────────────

def generate_thumbnail(
    image_path: Path,
    photo_id: int,
    size: tuple = THUMBNAIL_SIZE,
) -> Optional[str]:
    """
    Generate a 256x256 JPEG thumbnail.
    Applies EXIF orientation correction.
    Returns the thumbnail path string, or None on failure.
    """
    try:
        thumb_path = THUMBNAILS_DIR / f"{photo_id}.jpg"
        if thumb_path.exists():
            return str(thumb_path)

        with Image.open(image_path) as img:
            img = img.convert("RGB")

            # Apply EXIF orientation
            try:
                exif_data = img._getexif()  # type: ignore
                if exif_data:
                    orientation = exif_data.get(274, 1)  # 274 = Orientation tag
                    img = apply_orientation(img, orientation)
            except Exception:
                pass

            img.thumbnail(size, Image.LANCZOS)

            # Center-crop to exact size
            thumb = Image.new("RGB", size, (0, 0, 0))
            offset = (
                (size[0] - img.width) // 2,
                (size[1] - img.height) // 2,
            )
            thumb.paste(img, offset)
            thumb.save(thumb_path, "JPEG", quality=85, optimize=True)

        return str(thumb_path)
    except Exception as e:
        logger.warning(f"Thumbnail failed for {image_path}: {e}")
        return None


# ─── Directory scanning ───────────────────────────────────────────────────────

def scan_directory(photos_dir: Path) -> List[Path]:
    """Return all image files in directory (recursive)."""
    paths = []
    for root, _dirs, files in os.walk(photos_dir):
        for fname in files:
            if Path(fname).suffix.lower() in SUPPORTED_EXTENSIONS:
                paths.append(Path(root) / fname)
    logger.info(f"Found {len(paths)} images in {photos_dir}")
    return paths


def get_unindexed_paths(
    conn: sqlite3.Connection,
    all_paths: List[Path],
    force: bool = False,
) -> List[Path]:
    """Filter out already-indexed paths (unless force=True)."""
    if force:
        return all_paths

    cur = conn.execute("SELECT path FROM photos")
    existing = {row["path"] for row in cur.fetchall()}
    new_paths = [p for p in all_paths if str(p) not in existing]
    logger.info(f"{len(new_paths)} new images to index ({len(existing)} already indexed)")
    return new_paths


# ─── Single photo processing ──────────────────────────────────────────────────

def process_photo_metadata(image_path: Path, conn: sqlite3.Connection) -> Optional[int]:
    """
    Insert a photo record and extract metadata (EXIF + thumbnail).
    Returns the photo_id.
    """
    try:
        path_str = str(image_path)
        file_hash = get_file_hash(image_path)

        exif = extract_exif(image_path)

        conn.execute(
            """
            INSERT OR IGNORE INTO photos
                (path, filename, file_hash, width, height, format, file_size,
                 orientation, taken_at, lat, lon, camera)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                path_str,
                image_path.name,
                file_hash,
                exif.get("width"),
                exif.get("height"),
                exif.get("format"),
                exif.get("file_size"),
                exif.get("orientation", 1),
                exif.get("taken_at"),
                exif.get("lat"),
                exif.get("lon"),
                exif.get("camera"),
            ),
        )
        conn.commit()

        row = conn.execute(
            "SELECT id FROM photos WHERE path = ?", (path_str,)
        ).fetchone()
        return row["id"] if row else None

    except Exception as e:
        logger.warning(f"Metadata failed for {image_path}: {e}")
        return None


# ─── Main indexing pipeline ───────────────────────────────────────────────────

def run_indexing(
    photos_dir: Optional[Path] = None,
    force_reindex: bool = False,
    caption: bool = True,
    faces: bool = True,
) -> dict:
    """
    Full indexing pipeline. Designed to be run in a background thread.
    Updates _current_job for progress tracking.
    """
    global _current_job

    photos_dir = photos_dir or settings.photos_dir
    _update_job(
        status="running",
        total=0,
        processed=0,
        started_at=datetime.utcnow().isoformat(),
        finished_at=None,
        error_msg=None,
    )

    conn = get_sync_db()

    # Create job record
    cur = conn.execute(
        "INSERT INTO index_jobs (status, started_at) VALUES ('running', ?)",
        (datetime.utcnow(),),
    )
    conn.commit()
    job_id = cur.lastrowid
    _update_job(job_id=job_id)

    try:
        # ── 1. Scan ────────────────────────────────────────────────────────
        all_paths = scan_directory(photos_dir)
        paths_to_index = get_unindexed_paths(conn, all_paths, force=force_reindex)

        if force_reindex:
            logger.info("Force reindex: clearing old records")
            conn.execute("DELETE FROM photos")
            conn.commit()
            paths_to_index = all_paths

        _update_job(total=len(paths_to_index))

        if not paths_to_index:
            logger.info("Nothing new to index.")
            _finish_job(conn, job_id, "done")
            return {"status": "done", "indexed": 0}

        # ── 2. Metadata + thumbnails (parallel) ────────────────────────────
        logger.info("Step 1/4: Extracting metadata and generating thumbnails...")
        photo_id_map: dict[str, int] = {}   # path → photo_id

        def _process_one(p: Path):
            thread_conn = get_sync_db()
            try:
                pid = process_photo_metadata(p, thread_conn)
            finally:
                thread_conn.close()
            return str(p), pid

        with ThreadPoolExecutor(max_workers=THUMBNAIL_WORKERS) as exe:
            futures = {exe.submit(_process_one, p): p for p in paths_to_index}
            for fut in tqdm(as_completed(futures), total=len(futures),
                            desc="Metadata", unit="photo", leave=False):
                path_str, pid = fut.result()
                if pid is not None:
                    photo_id_map[path_str] = pid

        # Generate thumbnails in parallel
        logger.info("Step 2/4: Generating thumbnails...")

        def _thumb(item):
            path_str, pid = item
            return pid, generate_thumbnail(Path(path_str), pid)

        with ThreadPoolExecutor(max_workers=THUMBNAIL_WORKERS) as exe:
            futures2 = {exe.submit(_thumb, item): item for item in photo_id_map.items()}
            for fut in tqdm(as_completed(futures2), total=len(futures2),
                            desc="Thumbnails", unit="photo", leave=False):
                pid, thumb_path = fut.result()
                if thumb_path:
                    conn.execute(
                        "UPDATE photos SET thumbnail_path=? WHERE id=?",
                        (thumb_path, pid),
                    )
        conn.commit()

        # ── 3. CLIP Embeddings ─────────────────────────────────────────────
        logger.info("Step 3/4: Generating CLIP embeddings (GPU)...")
        load_clip()

        ordered_paths = list(photo_id_map.keys())
        ordered_ids   = [photo_id_map[p] for p in ordered_paths]

        embeddings_list = encode_images_batch(
            [Path(p) for p in ordered_paths],
            batch_size=CLIP_BATCH_SIZE,
        )

        valid_embeddings = []
        valid_ids = []
        for pid, emb in zip(ordered_ids, embeddings_list):
            if emb is not None:
                valid_embeddings.append(emb)
                valid_ids.append(pid)

        _update_job(processed=len(valid_ids))

        if valid_embeddings:
            # ── 4a. Update all photo embedding_index values in DB ──────────
            # We need to load existing embeddings + merge
            _merge_and_save_embeddings(conn, valid_ids, valid_embeddings)

        # ── 4. Captions (BLIP) ─────────────────────────────────────────────
        if caption and settings.caption_on_index:
            _run_captioning(conn, ordered_paths, photo_id_map)

        # ── 5. Face detection ─────────────────────────────────────────────
        if faces and settings.face_on_index:
            _run_face_detection(conn, ordered_paths, photo_id_map)

        # ── 6. Clustering ──────────────────────────────────────────────────
        logger.info("Running photo clustering...")
        _run_clustering(conn)

        # ── 7. Duplicate detection ─────────────────────────────────────────
        logger.info("Running duplicate detection...")
        _run_duplicate_detection(conn)

        conn.commit()
        _finish_job(conn, job_id, "done")
        logger.info("Indexing complete!")
        return {"status": "done", "indexed": len(valid_ids)}

    except Exception as e:
        logger.exception(f"Indexing error: {e}")
        _finish_job(conn, job_id, "error", error_msg=str(e))
        return {"status": "error", "error": str(e)}

    finally:
        conn.close()


def _merge_and_save_embeddings(
    conn: sqlite3.Connection,
    new_photo_ids: List[int],
    new_embeddings: List[np.ndarray],
):
    """
    Merge new embeddings with existing ones and rebuild FAISS index.
    Assigns embedding_index (row in numpy array) to each photo.
    """
    # Load existing
    existing_rows = conn.execute(
        "SELECT id, embedding_index FROM photos WHERE embedding_index IS NOT NULL"
    ).fetchall()

    from backend.config import EMBEDDINGS_NPY_PATH, PHOTO_IDS_NPY_PATH

    if EMBEDDINGS_NPY_PATH.exists() and existing_rows:
        old_embs = np.load(str(EMBEDDINGS_NPY_PATH))
        old_ids  = np.load(str(PHOTO_IDS_NPY_PATH))
        # Keep only existing (may have been deleted)
        valid_mask = np.isin(old_ids, [r["id"] for r in existing_rows])
        old_embs = old_embs[valid_mask]
        old_ids  = old_ids[valid_mask]
    else:
        old_embs = np.empty((0, 512), dtype=np.float32)
        old_ids  = np.array([], dtype=np.int64)

    # Append new
    new_emb_arr = np.stack(new_embeddings).astype(np.float32)
    new_id_arr  = np.array(new_photo_ids, dtype=np.int64)

    all_embs = np.vstack([old_embs, new_emb_arr]) if len(old_embs) else new_emb_arr
    all_ids  = np.concatenate([old_ids, new_id_arr])

    # Save FAISS index
    save_index(all_embs, all_ids)

    # Update embedding_index in DB (new photos get indices at end)
    offset = len(old_ids)
    for i, pid in enumerate(new_photo_ids):
        conn.execute(
            "UPDATE photos SET embedding_index=? WHERE id=?",
            (offset + i, pid),
        )
    conn.commit()


def _run_captioning(conn, ordered_paths, photo_id_map):
    """Generate BLIP captions for newly indexed photos."""
    from backend.services.caption_service import generate_captions_batch, unload_model

    logger.info("Step 4a: Generating captions (BLIP)...")
    try:
        captions = generate_captions_batch(
            [Path(p) for p in ordered_paths],
            batch_size=BLIP_BATCH_SIZE,
        )
        for path_str, caption in zip(ordered_paths, captions):
            pid = photo_id_map.get(path_str)
            if pid and caption:
                conn.execute(
                    "UPDATE photos SET caption=? WHERE id=?", (caption, pid)
                )
        conn.commit()
        unload_model()  # free GPU memory
    except Exception as e:
        logger.warning(f"Captioning failed: {e}")


def _run_face_detection(conn, ordered_paths, photo_id_map):
    """Detect and store faces for newly indexed photos."""
    from backend.services.face_service import (
        detect_faces,
        save_face_crop,
        embedding_to_bytes,
        is_face_detection_available,
        cluster_faces,
        bytes_to_embedding,
    )

    if not is_face_detection_available():
        return

    logger.info("Step 4b: Detecting faces...")
    face_count = 0

    for path_str in ordered_paths:
        pid = photo_id_map.get(path_str)
        if not pid:
            continue

        faces = detect_faces(Path(path_str))
        for face in faces:
            embedding = face.pop("embedding", None)
            emb_bytes = embedding_to_bytes(embedding) if embedding is not None else None

            cur = conn.execute(
                """
                INSERT INTO faces (photo_id, bbox_x, bbox_y, bbox_w, bbox_h,
                                   confidence, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    face["bbox_x"],
                    face["bbox_y"],
                    face["bbox_w"],
                    face["bbox_h"],
                    face.get("confidence"),
                    emb_bytes,
                ),
            )
            face_id = cur.lastrowid
            face_count += 1

            # Save face crop
            face["embedding"] = embedding  # restore for crop function
            face_path = save_face_crop(Path(path_str), face, face_id)
            if face_path:
                conn.execute(
                    "UPDATE faces SET face_path=? WHERE id=?", (face_path, face_id)
                )

    conn.commit()
    logger.info(f"Detected {face_count} faces total")

    # Re-cluster all faces
    rows = conn.execute(
        "SELECT id, embedding FROM faces WHERE embedding IS NOT NULL"
    ).fetchall()
    if rows:
        face_ids = [r["id"] for r in rows]
        embeddings = [bytes_to_embedding(r["embedding"]) for r in rows]
        assignments = cluster_faces(face_ids, embeddings)

        # Update DB + face_clusters table
        conn.execute("DELETE FROM face_clusters")
        cluster_counts: dict[int, int] = {}
        cluster_reps: dict[int, int] = {}

        cluster_photo_ids: dict[int, set] = {}
        for fid, cid in assignments.items():
            conn.execute(
                "UPDATE faces SET cluster_id=? WHERE id=?", (cid, fid)
            )
            if cid >= 0:
                cluster_reps.setdefault(cid, fid)

        # Count distinct photos per cluster using the DB (after updating cluster_id)
        conn.commit()
        for cid in cluster_reps:
            row = conn.execute(
                "SELECT COUNT(DISTINCT photo_id) FROM faces WHERE cluster_id=?", (cid,)
            ).fetchone()
            cluster_counts[cid] = row[0] if row else 0

        for cid, count in cluster_counts.items():
            conn.execute(
                """
                INSERT INTO face_clusters (id, count, representative_face_id)
                VALUES (?, ?, ?)
                """,
                (cid, count, cluster_reps[cid]),
            )
        conn.commit()


def _run_clustering(conn):
    """Cluster all photos and update DB."""
    from backend.services.clustering_service import cluster_photos, get_cluster_representatives
    from backend.config import EMBEDDINGS_NPY_PATH, PHOTO_IDS_NPY_PATH

    if not EMBEDDINGS_NPY_PATH.exists():
        return

    embs = np.load(str(EMBEDDINGS_NPY_PATH))
    ids  = np.load(str(PHOTO_IDS_NPY_PATH))

    assignments = cluster_photos(embs, ids)

    conn.execute("DELETE FROM photo_clusters")
    cluster_counts: dict[int, int] = {}
    cluster_reps: dict[int, int] = {}

    for pid, cid in assignments.items():
        conn.execute("UPDATE photos SET cluster_id=? WHERE id=?", (cid, pid))
        if cid >= 0:
            cluster_counts[cid] = cluster_counts.get(cid, 0) + 1
            cluster_reps.setdefault(cid, pid)

    for cid, count in cluster_counts.items():
        conn.execute(
            "INSERT INTO photo_clusters (id, count, representative_photo_id) VALUES (?,?,?)",
            (cid, count, cluster_reps[cid]),
        )
    conn.commit()


def _run_duplicate_detection(conn):
    """Find and mark duplicate photos."""
    from backend.services.duplicate_service import find_duplicates, resolve_duplicate_groups
    from backend.config import EMBEDDINGS_NPY_PATH, PHOTO_IDS_NPY_PATH

    if not EMBEDDINGS_NPY_PATH.exists():
        return

    embs = np.load(str(EMBEDDINGS_NPY_PATH))
    ids  = np.load(str(PHOTO_IDS_NPY_PATH))

    pairs = find_duplicates(embs, ids)
    dup_map = resolve_duplicate_groups(pairs)

    # Reset
    conn.execute("UPDATE photos SET is_duplicate=0, duplicate_of=NULL")
    for dup_id, orig_id in dup_map.items():
        conn.execute(
            "UPDATE photos SET is_duplicate=1, duplicate_of=? WHERE id=?",
            (orig_id, dup_id),
        )
    conn.commit()


def _finish_job(conn, job_id, status, error_msg=None):
    finished = datetime.utcnow().isoformat()
    snap = get_job_status()
    conn.execute(
        "UPDATE index_jobs SET status=?, finished_at=?, error_msg=?, processed=?, total=? WHERE id=?",
        (status, finished, error_msg, snap.get("processed", 0), snap.get("total", 0), job_id),
    )
    conn.commit()
    _update_job(status=status, error_msg=error_msg, finished_at=finished)
