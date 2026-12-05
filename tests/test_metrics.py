import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from discovery_recsys.metrics import (intra_list_diversity, ndcg_at_k, novelty_at_k,  # noqa: E402
                                      recall_at_k, self_information)
from discovery_recsys.rerank import explorer_scores, rerank  # noqa: E402


def test_recall_and_ndcg_perfect_list():
    assert recall_at_k([1, 2, 3], {1, 2, 3}, k=3) == 1.0
    assert np.isclose(ndcg_at_k([1, 2, 3], {1, 2, 3}, k=3), 1.0)


def test_ndcg_rewards_earlier_hits():
    assert ndcg_at_k([1, 9, 9], {1}, k=3) > ndcg_at_k([9, 9, 1], {1}, k=3)


def test_no_hits_scores_zero():
    assert recall_at_k([4, 5], {1}, k=2) == 0.0
    assert ndcg_at_k([4, 5], {1}, k=2) == 0.0


def test_rare_items_are_more_novel():
    info = self_information(np.array([100, 1]), n_users=100)
    assert info[1] > info[0]
    assert novelty_at_k([1], info, k=1) == info[1]


def test_identical_tags_have_zero_diversity():
    tags = sp.csr_matrix(np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    assert np.isclose(intra_list_diversity([0, 1], tags, k=2), 0.0)
    assert np.isclose(intra_list_diversity([0, 2], tags, k=2), 1.0)


def test_rerank_excludes_seen_items_and_lam_zero_keeps_order():
    scores = np.arange(200, dtype=float)[::-1]          # item 0 is best
    tags = sp.identity(200, format="csr")
    info = np.zeros(200)
    out = rerank(scores, seen=np.array([0, 1]), info=info, tag_matrix=tags, lam=0.0, k=5)
    assert out == [2, 3, 4, 5, 6]


def test_explorer_scores_are_percentiles():
    train = sp.csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
    s = explorer_scores(train, info=np.array([1.0, 5.0]))
    assert s.min() == 0.0 and s.max() == 1.0
    assert s[1] > s[0]
