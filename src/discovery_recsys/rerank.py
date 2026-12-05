"""Discovery-aware re-ranking with a global or a personalised exploration weight.

Given a base model's top-N candidates, items are picked greedily by

    (1 - lam) * relevance + lam * (0.5 * novelty + 0.5 * dissimilarity to items already picked)

with every term scaled to [0, 1] within the candidate list. A global lam pushes the same amount of
discovery to everyone. The personalised variant sets lam_u from how exploratory a user already is in
their own history, so mainstream listeners get mostly familiar picks and explorers get more new music.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


def rerank(scores: np.ndarray, seen: np.ndarray, info: np.ndarray, tag_matrix: sp.csr_matrix,
           lam: float, k: int = 10, n_candidates: int = 100) -> list[int]:
    s = scores.astype(np.float64).copy()
    s[seen] = -np.inf
    cand = np.argpartition(-s, n_candidates)[:n_candidates]
    cand = cand[np.argsort(-s[cand])]
    if lam <= 0:
        return cand[:k].tolist()
    rel = _minmax(s[cand])
    nov = _minmax(info[cand])
    tags = tag_matrix[cand]
    sim = (tags @ tags.T).toarray()
    picked: list[int] = []
    max_sim = np.zeros(len(cand))
    avail = np.ones(len(cand), dtype=bool)
    for _ in range(k):
        obj = (1 - lam) * rel + lam * (0.5 * nov + 0.5 * (1 - max_sim))
        obj[~avail] = -np.inf
        j = int(np.argmax(obj))
        picked.append(j)
        avail[j] = False
        max_sim = np.maximum(max_sim, sim[j])
    return cand[picked].tolist()


def explorer_scores(train: sp.csr_matrix, info: np.ndarray) -> np.ndarray:
    """Play-weighted mean novelty of each user's own history, as a percentile rank in [0, 1]."""
    w = train.copy()
    num = np.asarray(w @ info).ravel()
    den = np.asarray(w.sum(axis=1)).ravel()
    raw = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    ranks = raw.argsort().argsort()
    return ranks / max(len(raw) - 1, 1)
