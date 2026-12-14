"""Exact cosine nearest neighbours with hnswlib's knn_query interface."""
from __future__ import annotations

import numpy as np


class ExactCosineIndex:
    """Rows must already be L2-normalised (state.py normalises them)."""

    def __init__(self, rows: np.ndarray):
        self._rows = np.ascontiguousarray(rows, dtype=np.float32)

    def knn_query(self, q: np.ndarray, k: int):
        """Return (labels, distances) shaped (1, k), distance = 1 - cosine, as hnswlib does."""
        vec = np.asarray(q, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        sims = self._rows @ vec
        k = min(int(k), sims.shape[0])
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top], kind="stable")]
        return top.reshape(1, -1).astype(np.int64), (1.0 - sims[top]).reshape(1, -1)
