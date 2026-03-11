#!/usr/bin/env python
"""
Re-run face detection on all (or unprocessed) photos and rebuild face clusters.

Usage:
    uv run python scripts/detect_faces.py
    uv run python scripts/detect_faces.py --all   # re-detect all photos
    uv run python scripts/detect_faces.py --recluster-only  # skip detection, just recluster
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
logger = logging.getLogger("detect_faces")


def parse_args():
    p = argparse.ArgumentParser(description="Face detection and clustering")
    p.add_argument("--all", action="store_true",
                   help="Re-detect faces in all photos (default: only new)")
    p.add_argument("--recluster-only", action="store_true",
                   help="Skip detection, only re-run face clustering")
    return p.parse_args()


def main():
    args = parse_args()

    from backend.services.face_service import (
        is_face_detection_available,
        detect_faces,
        save_face_crop,
        embedding_to_bytes,
        bytes_to_embedding,
        cluster_faces,
    )

    if not is_face_detection_available() and not args.recluster_only:
        logger.error(
            "Face detection not available.\n"
            "Install: uv add insightface onnxruntime\n"
            "  (or onnxruntime-gpu for GPU acceleration)"
        )
        sys.exit(1)

    from backend.database import get_sync_db
    conn = get_sync_db()

    if not args.recluster_only:
        # ── Detect faces ──────────────────────────────────────────────────
        if args.all:
            # Clear and redo all
            conn.execute("DELETE FROM faces")
            conn.commit()
            photo_rows = conn.execute("SELECT id, path FROM photos ORDER BY id").fetchall()
        else:
            # Only photos without face records
            photo_rows = conn.execute(
                """
                SELECT id, path FROM photos
                WHERE id NOT IN (SELECT DISTINCT photo_id FROM faces)
                ORDER BY id
                """
            ).fetchall()

        logger.info(f"Processing {len(photo_rows)} photos for face detection...")

        from tqdm import tqdm
        for row in tqdm(photo_rows, unit="photo"):
            pid = row["id"]
            path = Path(row["path"])

            if not path.exists():
                continue

            faces = detect_faces(path)
            for face in faces:
                embedding = face.pop("embedding", None)
                emb_bytes = embedding_to_bytes(embedding) if embedding is not None else None

                cur = conn.execute(
                    """
                    INSERT INTO faces (photo_id, bbox_x, bbox_y, bbox_w, bbox_h,
                                       confidence, embedding)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (pid, face["bbox_x"], face["bbox_y"], face["bbox_w"], face["bbox_h"],
                     face.get("confidence"), emb_bytes),
                )
                face_id = cur.lastrowid
                face["embedding"] = embedding
                face_path = save_face_crop(path, face, face_id)
                if face_path:
                    conn.execute(
                        "UPDATE faces SET face_path=? WHERE id=?", (face_path, face_id)
                    )

        conn.commit()
        logger.info("Face detection complete.")

    # ── Cluster faces ──────────────────────────────────────────────────────
    logger.info("Clustering faces...")
    rows = conn.execute(
        "SELECT id, embedding FROM faces WHERE embedding IS NOT NULL"
    ).fetchall()

    if not rows:
        logger.info("No face embeddings to cluster.")
        conn.close()
        return

    face_ids = [r["id"] for r in rows]
    embeddings = [bytes_to_embedding(r["embedding"]) for r in rows]

    assignments = cluster_faces(face_ids, embeddings)

    # Rebuild face_clusters table
    conn.execute("DELETE FROM face_clusters")
    cluster_counts = {}
    cluster_reps = {}

    for fid, cid in assignments.items():
        conn.execute("UPDATE faces SET cluster_id=? WHERE id=?", (cid, fid))
        if cid >= 0:
            cluster_counts[cid] = cluster_counts.get(cid, 0) + 1
            cluster_reps.setdefault(cid, fid)

    for cid, count in cluster_counts.items():
        conn.execute(
            "INSERT INTO face_clusters (id, count, representative_face_id) VALUES (?,?,?)",
            (cid, count, cluster_reps[cid]),
        )

    conn.commit()
    conn.close()

    n_clusters = len([c for c in cluster_counts if c >= 0])
    logger.info(f"Face clustering done: {n_clusters} people, {len(assignments)} faces")
    logger.info("Open the app and go to People tab to see results.")


if __name__ == "__main__":
    main()
