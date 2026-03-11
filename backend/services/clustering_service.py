"""
Photo clustering using HDBSCAN on CLIP embeddings.
Also generates smart album assignments based on cluster content.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

from backend.config import PHOTO_HDBSCAN_MIN

logger = logging.getLogger(__name__)

# Smart album keywords mapped to CLIP text queries
SMART_ALBUM_QUERIES = {
    "Food & Dining":   "food meal restaurant eating dinner lunch breakfast",
    "Travel":          "travel landmark city architecture monument sightseeing",
    "Nature":          "nature landscape mountains forest trees outdoor wilderness",
    "Beach & Ocean":   "beach ocean sea waves sand sunset seaside",
    "People":          "people portrait face person group friends family",
    "Selfies":         "selfie close-up face portrait looking at camera",
    "Screenshots":     "screenshot phone screen app interface text document",
    "Documents":       "document paper text receipt letter handwriting",
    "Pets & Animals":  "dog cat pet animal wildlife bird",
    "Sports":          "sports exercise gym workout running hiking",
    "Night & Lights":  "night city lights dark evening fireworks",
    "Celebrations":    "birthday party celebration cake wedding event",
    "Art & Design":    "art painting drawing design graphic creative",
    "Cars & Vehicles": "car vehicle transport road street parking",
    "Home & Interior": "home interior room furniture bedroom kitchen",
}


def cluster_photos(
    embeddings: np.ndarray,
    photo_ids: np.ndarray,
    min_cluster_size: int = PHOTO_HDBSCAN_MIN,
) -> Dict[int, int]:
    """
    Cluster photos using HDBSCAN.

    Returns: {photo_id: cluster_id}  (-1 = noise/unclustered)
    """
    if len(embeddings) < min_cluster_size:
        return {int(pid): -1 for pid in photo_ids}

    try:
        import hdbscan  # type: ignore

        logger.info(f"Running HDBSCAN on {len(embeddings)} photos...")
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=3,
            metric="euclidean",
            cluster_selection_method="eom",
        )
        # Normalize for cosine-like clustering
        from sklearn.preprocessing import normalize
        X = normalize(embeddings.astype(np.float32))
        labels = clusterer.fit_predict(X)

        result = {}
        for pid, label in zip(photo_ids, labels):
            result[int(pid)] = int(label)

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        logger.info(f"HDBSCAN found {n_clusters} clusters")
        return result

    except ImportError:
        logger.warning("hdbscan not installed, falling back to KMeans")
        return _cluster_kmeans(embeddings, photo_ids)
    except Exception as e:
        logger.error(f"Clustering failed: {e}")
        return {int(pid): -1 for pid in photo_ids}


def _cluster_kmeans(
    embeddings: np.ndarray,
    photo_ids: np.ndarray,
    n_clusters: int = 20,
) -> Dict[int, int]:
    """Fallback clustering with KMeans."""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import normalize

    k = min(n_clusters, len(embeddings))
    X = normalize(embeddings.astype(np.float32))
    labels = KMeans(n_clusters=k, random_state=42, n_init=5).fit_predict(X)
    return {int(pid): int(lbl) for pid, lbl in zip(photo_ids, labels)}


def assign_smart_albums(
    embeddings: np.ndarray,
    photo_ids: np.ndarray,
    threshold: float = 0.22,
) -> Dict[str, List[int]]:
    """
    Assign photos to smart albums by comparing CLIP embeddings
    against album description text embeddings.

    Returns: {album_name: [photo_id, ...]}
    """
    from backend.services.embedding_service import encode_text

    albums: Dict[str, List[int]] = {name: [] for name in SMART_ALBUM_QUERIES}

    # Encode all album queries
    query_embeddings: Dict[str, np.ndarray] = {}
    for album_name, query_text in SMART_ALBUM_QUERIES.items():
        try:
            emb = encode_text(query_text)
            query_embeddings[album_name] = emb
        except Exception as e:
            logger.warning(f"Failed to encode album query '{album_name}': {e}")

    if not query_embeddings:
        return albums

    # Score each photo against each album
    # Batch matrix multiply: (N, 512) @ (512, M) → (N, M)
    album_names = list(query_embeddings.keys())
    Q = np.stack([query_embeddings[n] for n in album_names]).T  # (512, M)

    # embeddings are already normalized
    scores = embeddings.astype(np.float32) @ Q.astype(np.float32)  # (N, M)

    for i, pid in enumerate(photo_ids):
        for j, album_name in enumerate(album_names):
            if scores[i, j] >= threshold:
                albums[album_name].append(int(pid))

    # Log summary
    for name, ids in albums.items():
        if ids:
            logger.info(f"Smart album '{name}': {len(ids)} photos")

    return albums


def get_cluster_representatives(
    cluster_assignments: Dict[int, int],
    embeddings: np.ndarray,
    photo_ids: np.ndarray,
) -> Dict[int, int]:
    """
    For each cluster, find the photo closest to the centroid.
    Returns {cluster_id: photo_id}
    """
    from sklearn.preprocessing import normalize

    pid_to_idx = {int(pid): i for i, pid in enumerate(photo_ids)}
    cluster_to_pids: Dict[int, List[int]] = {}

    for pid, cid in cluster_assignments.items():
        if cid == -1:
            continue
        cluster_to_pids.setdefault(cid, []).append(pid)

    representatives: Dict[int, int] = {}
    X = normalize(embeddings.astype(np.float32))

    for cid, pids in cluster_to_pids.items():
        indices = [pid_to_idx[pid] for pid in pids if pid in pid_to_idx]
        if not indices:
            continue
        cluster_embs = X[indices]
        centroid = cluster_embs.mean(axis=0)
        centroid /= np.linalg.norm(centroid) + 1e-8
        dists = (cluster_embs @ centroid)
        best_local = int(np.argmax(dists))
        representatives[cid] = pids[best_local]

    return representatives
