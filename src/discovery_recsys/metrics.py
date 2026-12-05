"""Accuracy and beyond-accuracy metrics for top-k recommendation."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import scipy.sparse as sp


def recall_at_k(recs: Sequence[int], relevant: set[int], k: int = 10) -> float:
    if not relevant:
        return 0.0
    return len(set(recs[:k]) & relevant) / min(len(relevant), k)


def ndcg_at_k(recs: Sequence[int], relevant: set[int], k: int = 10) -> float:
    gains = np.array([1.0 if r in relevant else 0.0 for r in recs[:k]])
    if gains.sum() == 0:
        return 0.0
    disc = 1 / np.log2(np.arange(2, len(gains) + 2))
    ideal = disc[: min(len(relevant), k)].sum()
    return float((gains * disc).sum() / ideal)


def self_information(popularity: np.ndarray, n_users: int) -> np.ndarray:
    """Novelty of each item: -log2 of the share of users who interacted with it (smoothed)."""
    p = (popularity + 1) / (n_users + 1)
    return -np.log2(p)


def novelty_at_k(recs: Sequence[int], info: np.ndarray, k: int = 10) -> float:
    return float(np.mean(info[list(recs[:k])]))


def intra_list_diversity(recs: Sequence[int], tag_matrix: sp.csr_matrix, k: int = 10) -> float:
    """1 - mean pairwise cosine similarity of the recommended items' tag vectors."""
    r = list(recs[:k])
    if len(r) < 2:
        return 0.0
    m = tag_matrix[r]
    sim = (m @ m.T).toarray()
    iu = np.triu_indices(len(r), 1)
    return float(1 - sim[iu].mean())


def long_tail_share(recs: Sequence[int], is_head: np.ndarray, k: int = 10) -> float:
    return float(np.mean(~is_head[list(recs[:k])]))
