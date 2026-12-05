"""Loading and splitting the HetRec 2011 Last.fm-2k dataset."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass
class Dataset:
    train: sp.csr_matrix          # users x items, log1p(play count), training interactions only
    test: dict[int, set[int]]     # user index -> held-out item indices
    item_names: np.ndarray        # artist name per item index
    tag_matrix: sp.csr_matrix     # items x tags, TF-IDF over tag assignments (train pairs only)
    n_users: int
    n_items: int


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", encoding="latin-1")


def load_raw(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    d = Path(data_dir)
    return {
        "plays": _read(d / "user_artists.dat"),
        "artists": _read(d / "artists.dat"),
        "tags": _read(d / "tags.dat"),
        "tag_assign": _read(d / "user_taggedartists-timestamps.dat"),
    }


def load_dataset(data_dir: str | Path, test_frac: float = 0.2, min_items: int = 10,
                 seed: int = 42) -> Dataset:
    """Per-user random holdout: for every user with >= min_items artists, hide test_frac of them."""
    raw = load_raw(data_dir)
    plays = raw["plays"]

    users = np.sort(plays.userID.unique())
    items = np.sort(plays.artistID.unique())
    u_idx = {u: i for i, u in enumerate(users)}
    i_idx = {a: j for j, a in enumerate(items)}
    plays = plays.assign(u=plays.userID.map(u_idx), i=plays.artistID.map(i_idx))

    rng = np.random.default_rng(seed)
    test: dict[int, set[int]] = {}
    is_test = np.zeros(len(plays), dtype=bool)
    for u, grp in plays.groupby("u"):
        if len(grp) < min_items:
            continue
        n_test = int(round(test_frac * len(grp)))
        chosen = rng.choice(grp.index.to_numpy(), size=n_test, replace=False)
        is_test[plays.index.get_indexer(chosen)] = True
        test[int(u)] = set(plays.loc[chosen, "i"].astype(int))

    tr = plays[~is_test]
    train = sp.csr_matrix((np.log1p(tr.weight.to_numpy()).astype(np.float32),
                           (tr.u.to_numpy(), tr.i.to_numpy())),
                          shape=(len(users), len(items)))

    # Tag profile of each artist, built only from tag assignments on training (user, artist) pairs,
    # so a held-out artist is never revealed through the tagging behaviour of the same user.
    ta = raw["tag_assign"]
    ta = ta[ta.artistID.isin(i_idx) & ta.userID.isin(u_idx)]
    ta = ta.assign(u=ta.userID.map(u_idx), i=ta.artistID.map(i_idx))
    test_pairs = {(u, i) for u, s in test.items() for i in s}
    keep = [(u, i) not in test_pairs for u, i in zip(ta.u, ta.i)]
    ta = ta[keep]
    tag_ids = np.sort(ta.tagID.unique())
    t_idx = {t: k for k, t in enumerate(tag_ids)}
    counts = sp.csr_matrix((np.ones(len(ta), dtype=np.float32),
                            (ta.i.to_numpy(), ta.tagID.map(t_idx).to_numpy())),
                           shape=(len(items), len(tag_ids)))
    counts.sum_duplicates()
    df = np.asarray((counts > 0).sum(axis=0)).ravel()
    idf = np.log((1 + len(items)) / (1 + df)) + 1
    tfidf = counts.log1p().multiply(idf).tocsr()
    norms = np.sqrt(np.asarray(tfidf.multiply(tfidf).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    tfidf = sp.diags(1 / norms) @ tfidf

    names = raw["artists"].set_index("id").reindex(items)["name"].fillna("?").to_numpy()
    return Dataset(train=train, test=test, item_names=names, tag_matrix=tfidf.tocsr(),
                   n_users=len(users), n_items=len(items))
