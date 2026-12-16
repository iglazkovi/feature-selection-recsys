import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from source.algo.coldstart.hybridsvd import HybridSVD
from source.algo.coldstart.itemknn import ItemKNN
from source.evaluation import evaluation
from source.time_splits.fixed_holdout import FixedHoldout


@pytest.mark.parametrize('history_weight', [0., .5, 1.])
def test_compact_itemknn_preserves_rankings(monkeypatch, history_weight):
    interactions = csr_matrix([[1, 0, 0], [1, 1, 0], [0, 1, 1], [1, 0, 0],
                               [0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]])
    train_features = csr_matrix([[1., .4], [1., 0.], [0., 1.]])
    cold_features = csr_matrix([[1., .4], [0., 0.], [1., 1.]])
    desc = {'n_users': interactions.shape[0]}
    warm = np.array([True, False, True, True, True, False, True, True])
    events = pd.DataFrame({'item': [0]*5 + [1]*5 + [2]*3, 'user': [0, 2, 3, 4, 6, 2, 3, 4, 6, 7, 0, 6, 7]})
    original = evaluation.score_items
    rankings = []

    def capture(*args, **kwargs):
        parts = original(*args, **kwargs)
        rankings.append(parts[1])
        return parts

    monkeypatch.setattr(evaluation, 'score_items', capture)
    metrics = []
    for compact in (False, True):
        model = ItemKNN({'n_neighbors': 2, 'history_weight': history_weight, 'compact_scoring': compact})
        model.build(interactions, train_features, desc)
        metrics.append(evaluation.evaluate_steps(model, cold_features, events, warm, FixedHoldout({'holdout_size': 2}),
                                                 [0, 1], desc, topn=4, chunk_size=2, use_item_history=True))
    pd.testing.assert_frame_equal(*metrics)
    np.testing.assert_array_equal(rankings[0], rankings[2])
    np.testing.assert_array_equal(rankings[1], rankings[3])


def test_hybridsvd_smaller_problem_preserves_scores():
    rng = np.random.default_rng(42)
    interactions = csr_matrix(rng.integers(0, 2, size=(24, 6)))
    features = csr_matrix(rng.random((6, 3)))
    cold = csr_matrix(rng.random((2, 3)))
    config = {'max_rank': 3, 'alpha': .5, 'scaling': 'item', 'deg': 0.}
    desc = {'n_items': features.shape[0]}
    scores = []
    for factorization in ('linear_operator', 'auto'):
        model = HybridSVD({**config, 'factorization': factorization})
        model.build(interactions, features, desc)
        scores.append((model.predict(cold, desc), model.prepare_item_history(cold, desc, [[0], [2]])(0, 2)))
    np.testing.assert_allclose(scores[0], scores[1], atol=1e-10)
