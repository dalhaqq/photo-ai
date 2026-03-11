"""
Near-duplicate detection using cosine similarity on CLIP embeddings.
Photos with similarity >= DUPLICATE_THRESHOLD are considered duplicates.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Set, Tuple

import numpy as np

from backend.config import DUPLICATE_THRESHOLD

logger = logging.getLogger(__name__)


def find_duplicates(
    embeddings: np.ndarray,
    photo_ids: np.ndarray,
    threshold: float = DUPLICATE_THRESHOLD,
    batch_size: int = 512,
) -> List[Tuple[int, int, float]]:
    """
    Find near-duplicate photo pairs using batched cosine similarity.

    Returns: list of (photo_id_a, photo_id_b, similarity_score)
    Only the highest-scoring duplicate per photo is returned (keeps original).
    """
    n = len(embeddings)
    if n < 2:
        return []

    logger.info(f"Scanning {n} photos for duplicates (threshold={threshold})...")

    # Embeddings should already be normalized (unit norm) from CLIP
    from sklearn.preprocessing import normalize
    X = normalize(embeddings.astype(np.float32))

    duplicate_pairs: List[Tuple[int, int, float]] = []

    for i in range(0, n, batch_size):
        batch = X[i : i + batch_size]        # (B, D)
        # Compute similarity of this batch against all photos after it
        sims = batch @ X[i:].T               # (B, N-i)

        for bi, row in enumerate(sims):
            gi = i + bi                       # global index of query photo
            for gj in range(gi + 1, n):
                score = float(row[gj - i])
                if score >= threshold:
                    duplicate_pairs.append(
                        (int(photo_ids[gi]), int(photo_ids[gj]), score)
                    )

    logger.info(f"Found {len(duplicate_pairs)} duplicate pairs")
    return duplicate_pairs


def resolve_duplicate_groups(
    pairs: List[Tuple[int, int, float]],
) -> Dict[int, int]:
    """
    Given duplicate pairs, determine which photo is the "original"
    (lower photo_id = older = original) and which are duplicates.

    Returns: {duplicate_photo_id: original_photo_id}
    """
    # Union-Find to group duplicates
    parent: Dict[int, int] = {}

    def find(x: int) -> int:
        if x not in parent:
            parent[x] = x
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a: int, b: int):
        ra, rb = find(a), find(b)
        if ra != rb:
            # Lower id = original
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for a, b, _ in pairs:
        union(a, b)

    result: Dict[int, int] = {}
    all_ids: Set[int] = set()
    for a, b, _ in pairs:
        all_ids.add(a)
        all_ids.add(b)

    for pid in all_ids:
        root = find(pid)
        if pid != root:
            result[pid] = root   # pid is duplicate of root

    return result
