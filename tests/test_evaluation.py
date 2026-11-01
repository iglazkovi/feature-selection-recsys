import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from source.algo.coldstart.base import BaseRecommender
from source.evaluation.evaluation import build_strata, evaluate_coldstart, topn_recommendations


class FeatureAwareModel(BaseRecommender):
    def __init__(self):
        super().__init__({})
        self.chunk_sizes = []

    def predict(self, features, data_description):
        self.chunk_sizes.append(features.shape[0])
        scores = np.zeros((features.shape[0], data_description["n_users"]))
        has_features = features.getnnz(axis=1) > 0
        scores[~has_features, 0] = 1.0
        scores[has_features, 1] = 1.0
        return scores


def _holdout():
    return pd.DataFrame({"item": [0, 1], "known": [[], []], "target": [[0], [1]]})


def test_topn_recommendations_clamps_to_available_columns():
    scores = np.array([[0.1, 0.9], [0.8, 0.2]])

    result = topn_recommendations(scores, topn=10)

    assert result.tolist() == [[1, 0], [0, 1]]


def test_evaluate_coldstart_scores_empty_feature_rows_and_chunks():
    model = FeatureAwareModel()
    features = csr_matrix([[0, 0], [1, 0]])

    result = evaluate_coldstart(model, features, _holdout(), np.ones(2, dtype=bool), {"n_users": 2}, topn=10, chunk_size=1)

    assert result[0]["HR@2"] == 1.0
    assert result[0]["N_items"] == 2
    assert model.chunk_sizes == [1, 1]


def test_evaluate_coldstart_stratifies_metadata_and_pure_cold_items():
    features = csr_matrix([[0, 0], [1, 0]])

    result = evaluate_coldstart(
        FeatureAwareModel(), features, _holdout(), np.ones(2, dtype=bool), {"n_users": 2},
        topn=2, strata=build_strata(np.array([True, False])),
    )
    rows = {row["scope"]: row for row in result}

    assert rows["overall"]["N_items"] == 2
    assert rows["metadata_available"]["N_items"] == 1
    assert rows["pure_cold"]["N_items"] == 1
    assert rows["pure_cold"]["HR@2"] == 1.0
