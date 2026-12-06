import argparse
import json

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import source.gridsearch as search
from source.algo.coldstart.itemknn import ItemKNN
from source.selection.base import BaseFeatureSelector
from source.selection.cache import SelectionCache


NEIGHBORS = [10, 20, 50, 100, 200, 500]


@pytest.mark.parametrize('backend', ['random_grid', 'optuna'])
@pytest.mark.parametrize('ranks', [[5], [5, 10, 20]])
def test_itemknn_evaluates_all_neighbors_for_each_sampled_selector_once(monkeypatch, backend, ranks):
    calls = []

    class CountingSelector(BaseFeatureSelector):
        def select_features(self, interactions, features, data_description):
            calls.append(self.config['rank_fs'])
            return np.array([0])

    def evaluate(data, Model, model_config, selected, *args, **kwargs):
        return pd.DataFrame([{'step': 0, 'scope': 'overall', 'NDCG@10': model_config['n_neighbors']/1000}])

    monkeypatch.setattr(search, 'evaluate_config', evaluate)
    args = argparse.Namespace(search_backend=backend, seed=2024, n_trials=3, target_metric='NDCG', topn=10)
    data = {'train': sparse.eye(2, format='csr'), 'features': sparse.eye(2, format='csr'), 'data_description': {}}
    optimal, trials = search.gridsearch_coldstart(
        args, ItemKNN, {'n_neighbors': NEIGHBORS}, CountingSelector,
        {'rank_fs': ranks, 'percentage_fs': [.5]}, data, None, SelectionCache('memory'), 'counting',
    )
    for _, group in trials.groupby('selection_config'):
        assert sorted(group.model_config.map(json.loads).map(lambda c: c['n_neighbors'])) == NEIGHBORS
    assert len(calls) == trials.selection_config.nunique()
    assert len(trials) == len(calls)*len(NEIGHBORS)
    if backend == 'random_grid':
        assert sorted(calls) == ranks
    assert optimal['model'] == {'n_neighbors': 500}


def test_exhaustive_neighbors_do_not_expand_other_models_trial_budget(monkeypatch):
    class OtherModel:
        pass

    class Selector(BaseFeatureSelector):
        def select_features(self, interactions, features, data_description):
            return np.array([0])

    monkeypatch.setattr(search, 'evaluate_config', lambda *args, **kwargs: pd.DataFrame([
        {'step': 0, 'scope': 'overall', 'NDCG@10': .1},
    ]))
    args = argparse.Namespace(search_backend='random_grid', seed=2024, n_trials=2, target_metric='NDCG', topn=10)
    data = {'train': sparse.eye(2, format='csr'), 'features': sparse.eye(2, format='csr'), 'data_description': {}}
    _, trials = search.gridsearch_coldstart(
        args, OtherModel, {'rank': [1, 2, 3, 4]}, Selector, {'percentage_fs': [.5]},
        data, None, SelectionCache('memory'), 'selector',
    )
    assert len(trials) == 2
