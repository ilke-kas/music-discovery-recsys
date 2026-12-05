"""Recommenders: popularity, item-kNN, implicit-feedback ALS, and a tag-based content model."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class Popularity:
    name = "Popularity"

    def fit(self, train: sp.csr_matrix, **_):
        self.pop = np.asarray((train > 0).sum(axis=0)).ravel().astype(np.float32)
        return self

    def score(self, u: int) -> np.ndarray:
        return self.pop.copy()


class ItemKNN:
    """Cosine item-item similarity, keeping the top-k neighbours of each item."""
    name = "ItemKNN"

    def __init__(self, k: int = 100):
        self.k = k

    def fit(self, train: sp.csr_matrix, **_):
        x = train.tocsc().astype(np.float32)
        norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=0)).ravel())
        norms[norms == 0] = 1.0
        xn = x @ sp.diags(1 / norms)
        sim = (xn.T @ xn).tocsr()
        sim.setdiag(0)
        sim.eliminate_zeros()
        rows, cols, vals = [], [], []
        for i in range(sim.shape[0]):
            s, e = sim.indptr[i], sim.indptr[i + 1]
            if e == s:
                continue
            v, c = sim.data[s:e], sim.indices[s:e]
            top = np.argsort(-v)[: self.k]
            rows.append(np.full(len(top), i)); cols.append(c[top]); vals.append(v[top])
        self.sim = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                 shape=sim.shape)
        self.train = train
        return self

    def score(self, u: int) -> np.ndarray:
        return np.asarray((self.train[u] @ self.sim).todense()).ravel()


class ImplicitALS:
    """Weighted matrix factorisation for implicit feedback (Hu, Koren & Volinsky, 2008).

    Confidence c_ui = 1 + alpha * r_ui, where r_ui = log1p(play count); preference p_ui = 1[r_ui > 0].
    """
    name = "ImplicitALS"

    def __init__(self, factors: int = 64, reg: float = 0.1, alpha: float = 10.0,
                 iterations: int = 12, seed: int = 0):
        self.f, self.reg, self.alpha, self.iters, self.seed = factors, reg, alpha, iterations, seed

    def _solve(self, conf: sp.csr_matrix, fixed: np.ndarray) -> np.ndarray:
        f = self.f
        yty = fixed.T @ fixed
        out = np.zeros((conf.shape[0], f), dtype=np.float64)
        eye = self.reg * np.eye(f)
        for r in range(conf.shape[0]):
            s, e = conf.indptr[r], conf.indptr[r + 1]
            if s == e:
                continue
            idx, c = conf.indices[s:e], conf.data[s:e]
            y = fixed[idx]
            a = yty + (y.T * (c - 1)) @ y + eye
            b = (y.T * c).sum(axis=1)
            out[r] = np.linalg.solve(a, b)
        return out

    def fit(self, train: sp.csr_matrix, **_):
        rng = np.random.default_rng(self.seed)
        conf = train.copy().astype(np.float64)
        conf.data = 1 + self.alpha * conf.data
        conf_t = conf.T.tocsr()
        self.items = rng.normal(0, 0.01, (train.shape[1], self.f))
        for _ in range(self.iters):
            self.users = self._solve(conf, self.items)
            self.items = self._solve(conf_t, self.users)
        return self

    def score(self, u: int) -> np.ndarray:
        return self.items @ self.users[u]


class TagContent:
    """Content-based model: a user's profile is the play-weighted mean of their artists' tag vectors."""
    name = "TagContent"

    def fit(self, train: sp.csr_matrix, tag_matrix: sp.csr_matrix = None, **_):
        self.train, self.tags = train, tag_matrix
        return self

    def score(self, u: int) -> np.ndarray:
        prof = self.train[u] @ self.tags
        return np.asarray((self.tags @ prof.T).todense()).ravel()
