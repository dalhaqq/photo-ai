#!/usr/bin/env python
"""
Rebuild the FAISS index from existing embeddings in the database.
Useful after manually editing the database or after a partial failure.
Does NOT re-run CLIP inference — only rebuilds the vector index.

Usage:
    uv run python scripts/rebuild_index.py
    uv run python scripts/rebuild_index.py --recluster
    uv run python scripts/rebuild_index.py --rebuild-smart-albums
"""
import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("rebuild_index")


def parse_args():
    p = argparse.ArgumentParser(description="Rebuild FAISS index from existing embeddings")
    p.add_argument("--recluster", action="store_true", help="Re-run photo clustering")
    p.add_argument("--rebuild-smart-albums", action="store_true",
                   help="Rebuild smart album assignments")
    p.add_argument("--dedup", action="store_true", help="Re-run duplicate detection")
    return p.parse_args()


def main():
    args = parse_args()

    from backend.config import EMBEDDINGS_NPY_PATH, PHOTO_IDS_NPY_PATH

    if not EMBEDDINGS_NPY_PATH.exists():
        logger.error("No embeddings found. Run full indexing first.")
        sys.exit(1)

    import numpy as np
    embs = np.load(str(EMBEDDINGS_NPY_PATH))
    ids  = np.load(str(PHOTO_IDS_NPY_PATH))
    logger.info(f"Loaded {len(embs)} embeddings")

    # Rebuild FAISS
    logger.info("Rebuilding FAISS index...")
    from backend.services.search_service import save_index
    save_index(embs, ids)
    logger.info("FAISS index rebuilt.")

    # Re-cluster
    if args.recluster:
        logger.info("Re-clustering photos...")
        from backend.services.clustering_service import cluster_photos, get_cluster_representatives
        from backend.database import get_sync_db

        assignments = cluster_photos(embs, ids)
        conn = get_sync_db()

        conn.execute("DELETE FROM photo_clusters")
        cluster_counts = {}
        cluster_reps = {}

        for pid, cid in assignments.items():
            conn.execute("UPDATE photos SET cluster_id=? WHERE id=?", (cid, pid))
            if cid >= 0:
                cluster_counts[cid] = cluster_counts.get(cid, 0) + 1
                cluster_reps.setdefault(cid, pid)

        for cid, count in cluster_counts.items():
            conn.execute(
                "INSERT INTO photo_clusters (id, count, representative_photo_id) VALUES (?,?,?)",
                (cid, count, cluster_reps[cid])
            )
        conn.commit()
        conn.close()
        logger.info(f"Clustering done: {len(cluster_counts)} clusters")

    # Smart albums
    if args.rebuild_smart_albums:
        logger.info("Rebuilding smart albums...")
        from backend.services.clustering_service import assign_smart_albums
        from backend.database import get_sync_db

        album_map = assign_smart_albums(embs, ids)
        conn = get_sync_db()

        conn.execute("DELETE FROM album_photos WHERE album_id IN (SELECT id FROM albums WHERE album_type='smart')")
        conn.execute("DELETE FROM albums WHERE album_type='smart'")

        for name, photo_ids in album_map.items():
            if not photo_ids:
                continue
            cur = conn.execute(
                "INSERT INTO albums (name, album_type, cover_photo_id) VALUES (?, 'smart', ?)",
                (name, photo_ids[0])
            )
            album_id = cur.lastrowid
            conn.executemany(
                "INSERT OR IGNORE INTO album_photos (album_id, photo_id) VALUES (?,?)",
                [(album_id, pid) for pid in photo_ids]
            )

        conn.commit()
        conn.close()
        logger.info("Smart albums rebuilt.")

    # Dedup
    if args.dedup:
        logger.info("Re-running duplicate detection...")
        from backend.services.duplicate_service import find_duplicates, resolve_duplicate_groups
        from backend.database import get_sync_db

        pairs = find_duplicates(embs, ids)
        dup_map = resolve_duplicate_groups(pairs)

        conn = get_sync_db()
        conn.execute("UPDATE photos SET is_duplicate=0, duplicate_of=NULL")
        for dup_id, orig_id in dup_map.items():
            conn.execute(
                "UPDATE photos SET is_duplicate=1, duplicate_of=? WHERE id=?",
                (orig_id, dup_id)
            )
        conn.commit()
        conn.close()
        logger.info(f"Deduplication done: {len(dup_map)} duplicates found")

    logger.info("All done.")


if __name__ == "__main__":
    main()
