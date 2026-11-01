import argparse

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from source.algo.coldstart.base import BaseRecommender
from source.gridsearch import gridsearch_coldstart, select_features
from source.selection.base import BaseFeatureSelector
from source.selection.cache import SelectionCache
from source.time_splits.all_remaining import AllRemaining


class FakeModel(BaseRecommender):
    def build(self, interactions, features, data_description):
        self.n_users = interactions.shape[0]

    def predict(self, features, data_description):
        scores = np.zeros((features.shape[0], self.n_users))
        scores[:, 0] = 1.0
        return scores


class CountingSelector(BaseFeatureSelector):
    calls = 0

    def select_features(self, interactions, features, data_description):
        CountingSelector.calls += 1
        return np.arange(features.shape[1])


def _data():
    return {
        "train": csr_matrix([[1, 0], [0, 1]]),
        "features": csr_matrix([[1, 0], [0, 1]]),
        "cold_item_features": csr_matrix([[1, 0], [0, 1]]),
        "eval_events": pd.DataFrame({"item": [0, 1], "user": [0, 0], "timestamp": [0, 0]}),
        "warm_users": np.ones(2, dtype=bool),
        "data_description": {"n_users": 2, "n_items": 2},
    }


def _search(namespace, model_grid, cache):
    return gridsearch_coldstart(
        namespace, FakeModel, model_grid, CountingSelector, {"percentage_fs": [1.0]},
        _data(), AllRemaining({}), cache, "counting",
    )


def _select(train, features, cache):
    data = {"train": train, "features": features, "data_description": {}}
    return select_features(CountingSelector, "counting", {"percentage_fs": 1.0}, data, cache)


def test_optuna_search_uses_categorical_grid():
    namespace = argparse.Namespace(
        search_backend="optuna", optuna_sampler_seed=2024, seed=2024, n_trials=1, target_metric="NDCG", topn=1,
    )

    optimal, results = _search(namespace, {"quality": ["good"]}, SelectionCache("memory"))

    assert optimal["model"] == {"quality": "good"}
    assert optimal["selection"] == {"percentage_fs": 1.0}
    assert results["score"].tolist() == [1.0]


def test_random_grid_reuses_feature_selection_for_same_selection_config():
    CountingSelector.calls = 0
    namespace = argparse.Namespace(
        search_backend="random_grid", seed=2024, n_trials=2, target_metric="NDCG", topn=1,
    )

    _search(namespace, {"quality": ["a", "b"]}, SelectionCache("memory"))

    assert CountingSelector.calls == 1


def test_feature_selection_cache_uses_train_matrix_in_key():
    CountingSelector.calls = 0
    cache = SelectionCache("memory")
    features = csr_matrix(np.eye(2))

    _select(csr_matrix([[1, 0], [0, 1]]), features, cache)
    _select(csr_matrix([[0, 1], [1, 0]]), features, cache)

    assert CountingSelector.calls == 2


def test_feature_selection_cache_keeps_train_and_trainval_separate():
    CountingSelector.calls = 0
    cache = SelectionCache("memory")
    features = csr_matrix(np.eye(3))

    _select(csr_matrix([[1, 0], [0, 1]]), features, cache)
    _select(csr_matrix([[1, 0, 1], [0, 1, 0]]), features, cache)

    assert CountingSelector.calls == 2


def test_feature_selection_disk_cache_reuses_between_cache_instances(tmp_path):
    CountingSelector.calls = 0
    train = csr_matrix([[1, 0], [0, 1]])
    features = csr_matrix(np.eye(2))

    first = _select(train, features, SelectionCache("disk", str(tmp_path)))
    second = _select(train, features, SelectionCache("disk", str(tmp_path)))

    assert CountingSelector.calls == 1
    assert first.tolist() == second.tolist()
    assert list(tmp_path.glob("*.npy"))
