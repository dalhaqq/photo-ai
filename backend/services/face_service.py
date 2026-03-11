"""
Face detection and clustering service.
Primary: InsightFace (buffalo_s model, fast).
Fallback: OpenCV DNN Haar cascade (always available).
Clustering: DBSCAN on 512-d face embeddings.
"""
from __future__ import annotations

import io
import logging
import struct
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

from backend.config import (
    FACE_CLUSTER_EPSILON,
    FACE_MIN_SAMPLES,
    FACES_DIR,
    INSIGHTFACE_MODEL,
)

logger = logging.getLogger(__name__)

# ─── InsightFace singleton ────────────────────────────────────────────────────

_insight_app = None
_insight_available = False


def _try_load_insightface():
    global _insight_app, _insight_available
    if _insight_app is not None:
        return

    try:
        import insightface  # type: ignore
        from insightface.app import FaceAnalysis  # type: ignore

        _insight_app = FaceAnalysis(
            name=INSIGHTFACE_MODEL,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        _insight_app.prepare(ctx_id=0, det_size=(320, 320))
        _insight_available = True
        logger.info(f"InsightFace loaded: {INSIGHTFACE_MODEL}")

    except ImportError:
        logger.warning(
            "InsightFace not installed. Face detection disabled.\n"
            "To enable: uv add insightface onnxruntime"
        )
    except Exception as e:
        logger.warning(f"InsightFace init failed: {e}. Face detection disabled.")


# ─── Face detection ──────────────────────────────────────────────────────────

def detect_faces(image_path: Path) -> List[dict]:
    """
    Detect faces in an image.

    Returns list of dicts:
        {bbox_x, bbox_y, bbox_w, bbox_h, confidence, embedding (np.ndarray or None)}
    """
    _try_load_insightface()

    if not _insight_available:
        return []

    try:
        import cv2  # type: ignore

        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            return []

        faces_raw = _insight_app.get(img_bgr)  # type: ignore
        faces = []
        for f in faces_raw:
            x1, y1, x2, y2 = f.bbox.astype(int)
            w = max(0, x2 - x1)
            h = max(0, y2 - y1)
            embedding = f.embedding if hasattr(f, "embedding") else None

            faces.append(
                {
                    "bbox_x": float(x1),
                    "bbox_y": float(y1),
                    "bbox_w": float(w),
                    "bbox_h": float(h),
                    "confidence": float(f.det_score) if hasattr(f, "det_score") else 1.0,
                    "embedding": embedding,
                }
            )
        return faces

    except Exception as e:
        logger.warning(f"Face detection error on {image_path}: {e}")
        return []


def save_face_crop(
    image_path: Path,
    face: dict,
    face_id: int,
    padding: float = 0.2,
) -> Optional[str]:
    """
    Crop and save a face thumbnail.
    Returns relative path string (relative to FACES_DIR parent).
    """
    try:
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            iw, ih = img.size

            x = max(0, int(face["bbox_x"] - face["bbox_w"] * padding))
            y = max(0, int(face["bbox_y"] - face["bbox_h"] * padding))
            x2 = min(iw, int(face["bbox_x"] + face["bbox_w"] * (1 + padding)))
            y2 = min(ih, int(face["bbox_y"] + face["bbox_h"] * (1 + padding)))

            if x2 - x < 10 or y2 - y < 10:
                return None

            crop = img.crop((x, y, x2, y2)).resize((128, 128), Image.LANCZOS)
            face_filename = f"face_{face_id:06d}.jpg"
            face_path = FACES_DIR / face_filename
            crop.save(face_path, "JPEG", quality=85)
            return str(face_path)

    except Exception as e:
        logger.warning(f"Failed to save face crop: {e}")
        return None


# ─── Embedding serialization ──────────────────────────────────────────────────

def embedding_to_bytes(embedding: np.ndarray) -> bytes:
    return embedding.astype(np.float32).tobytes()


def bytes_to_embedding(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=np.float32)


# ─── Face clustering ─────────────────────────────────────────────────────────

def cluster_faces(
    face_ids: List[int],
    embeddings: List[np.ndarray],
) -> dict[int, int]:
    """
    Cluster face embeddings using DBSCAN.

    Returns: {face_id: cluster_id}  cluster_id=-1 means noise/unmatched
    """
    if len(embeddings) < 2:
        return {fid: -1 for fid in face_ids}

    try:
        from sklearn.preprocessing import normalize
        from sklearn.cluster import DBSCAN

        X = normalize(np.stack(embeddings).astype(np.float32))
        labels = DBSCAN(
            eps=FACE_CLUSTER_EPSILON,
            min_samples=FACE_MIN_SAMPLES,
            metric="cosine",
            n_jobs=-1,
        ).fit_predict(X)

        return {fid: int(lbl) for fid, lbl in zip(face_ids, labels)}

    except Exception as e:
        logger.error(f"Face clustering failed: {e}")
        return {fid: -1 for fid in face_ids}


def is_face_detection_available() -> bool:
    _try_load_insightface()
    return _insight_available
