"""
FAISS-based vector search service.
Loads index into memory at startup for sub-100ms search.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from backend.config import (
    CLIP_EMBEDDING_DIM,
    EMBEDDINGS_NPY_PATH,
    FAISS_INDEX_PATH,
    PHOTO_IDS_NPY_PATH,
    SEARCH_TOP_K,
    SIMILAR_TOP_K,
)

logger = logging.getLogger(__name__)

# ─── In-memory index state ────────────────────────────────────────────────────

_faiss_index = None          # faiss.IndexFlatIP
_photo_ids: Optional[np.ndarray] = None    # mapping: row_index → photo.id
_embeddings: Optional[np.ndarray] = None   # (N, 512) float32


def load_index() -> bool:
    """
    Load FAISS index and photo ID mapping into memory.
    Returns True if successful, False if index doesn't exist yet.
    """
    global _faiss_index, _photo_ids, _embeddings

    if not FAISS_INDEX_PATH.exists():
        logger.info("No FAISS index found. Run indexing first.")
        return False

    try:
        import faiss  # type: ignore

        logger.info("Loading FAISS index...")
        _faiss_index = faiss.read_index(str(FAISS_INDEX_PATH))
        _photo_ids = np.load(str(PHOTO_IDS_NPY_PATH))
        _embeddings = np.load(str(EMBEDDINGS_NPY_PATH))
        logger.info(f"FAISS index loaded: {_faiss_index.ntotal} vectors")
        return True

    except Exception as e:
        logger.error(f"Failed to load FAISS index: {e}")
        return False


def reload_index():
    """Force reload index (after new photos are indexed)."""
    global _faiss_index, _photo_ids, _embeddings
    _faiss_index = None
    _photo_ids = None
    _embeddings = None
    load_index()


def save_index(
    embeddings: np.ndarray,
    photo_ids: np.ndarray,
) -> None:
    """
    Build and persist a FAISS IndexFlatIP from the given embeddings.

    embeddings: (N, 512) float32 normalized
    photo_ids:  (N,)  int  — maps row → photos.id
    """
    import faiss  # type: ignore

    assert embeddings.dtype == np.float32
    assert embeddings.shape[1] == CLIP_EMBEDDING_DIM

    index = faiss.IndexFlatIP(CLIP_EMBEDDING_DIM)
    index.add(embeddings)

    FAISS_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(FAISS_INDEX_PATH))
    np.save(str(EMBEDDINGS_NPY_PATH), embeddings)
    np.save(str(PHOTO_IDS_NPY_PATH), photo_ids)

    logger.info(f"FAISS index saved: {index.ntotal} vectors")

    # Update in-memory state
    global _faiss_index, _photo_ids, _embeddings
    _faiss_index = index
    _photo_ids = photo_ids
    _embeddings = embeddings


def is_index_loaded() -> bool:
    return _faiss_index is not None and _photo_ids is not None


def search_by_text(
    query_embedding: np.ndarray,
    top_k: int = SEARCH_TOP_K,
) -> List[Tuple[int, float]]:
    """
    Search by a pre-computed text embedding.

    Returns: list of (photo_id, score) sorted by score desc.
    """
    if not is_index_loaded():
        load_index()
    if not is_index_loaded():
        return []

    q = query_embedding.reshape(1, -1).astype(np.float32)
    scores, indices = _faiss_index.search(q, top_k)  # type: ignore

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        photo_id = int(_photo_ids[idx])  # type: ignore
        results.append((photo_id, float(score)))

    return results


def search_by_embedding_index(
    embedding_index: int,
    top_k: int = SIMILAR_TOP_K + 1,
) -> List[Tuple[int, float]]:
    """
    Find similar photos by their embedding row index.
    Excludes the query photo itself.

    Returns: list of (photo_id, score) sorted by score desc.
    """
    if not is_index_loaded():
        load_index()
    if not is_index_loaded() or _embeddings is None:
        return []

    if embedding_index >= len(_embeddings):
        return []

    q = _embeddings[embedding_index].reshape(1, -1)
    scores, indices = _faiss_index.search(q, top_k)  # type: ignore

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx == embedding_index:
            continue
        photo_id = int(_photo_ids[idx])  # type: ignore
        results.append((photo_id, float(score)))

    return results[: SIMILAR_TOP_K]


def get_embedding_by_index(embedding_index: int) -> Optional[np.ndarray]:
    """Return the stored embedding vector for a given row index."""
    if _embeddings is not None and embedding_index < len(_embeddings):
        return _embeddings[embedding_index]
    return None


def get_all_embeddings() -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Return (embeddings, photo_ids) arrays if loaded."""
    if _embeddings is not None and _photo_ids is not None:
        return _embeddings, _photo_ids
    return None
