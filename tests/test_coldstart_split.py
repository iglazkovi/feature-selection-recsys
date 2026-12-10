import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from source.data_prep.dataprep import normalize
from source.data_prep.splits.content import stage_features
from source.data_prep.splits.random import make_windows


def _toy_dataset(n_items=20):
    return normalize({
        "interactions": pd.DataFrame({"user": np.arange(n_items) % 4, "item": np.arange(100, 100 + n_items)}),
        "features": csr_matrix(np.eye(n_items)),
        "items": np.arange(100, 100 + n_items),
        "vocab": np.arange(n_items),
    })


def _split(seed=2024):
    return make_windows(_toy_dataset(), {
        "val_fraction": 0.15,
        "test_fraction": 0.15,
        "n_windows": 1,
        "min_user_interactions": 1,
        "min_feature_count": 1,
        "seed": seed,
    })[0]


def test_explicit_random_split_is_70_15_15_and_aligned():
    window = _split()
    train, trainval = window["validation"], window["test"]

    assert train["features"].shape[0] == 14
    assert train["cold_item_features"].shape[0] == 3
    assert trainval["features"].shape[0] == 17
    assert trainval["cold_item_features"].shape[0] == 3
    assert train["train"].shape[1] == 14
    assert trainval["train"].shape[1] == 17
    assert set(train["eval_items"]).isdisjoint(trainval["eval_items"])
    assert set(train["eval_items"]).isdisjoint(train["train_items"])
    assert set(trainval["eval_items"]).isdisjoint(trainval["train_items"])


def test_explicit_random_split_is_reproducible():
    first, second = _split(seed=7), _split(seed=7)

    for stage in ["validation", "test"]:
        assert (first[stage]["features"] != second[stage]["features"]).nnz == 0
        assert (first[stage]["cold_item_features"] != second[stage]["cold_item_features"]).nnz == 0
        assert first[stage]["eval_events"].equals(second[stage]["eval_events"])


def test_window_fractions_include_users_before_warm_filter():
    from source.analysis.feature_shift import feature_shift
    from source.data_prep.splits.random import random_stage

    data = _toy_dataset(4)
    stage = random_stage(data, np.array([0, 1]), np.array([2, 3]), {'min_user_interactions': 1})
    assert len(stage['eval_items']) == 0
    stats = feature_shift(data, stage)
    assert stats['new_item_fraction'] == .5
    assert stats['new_user_fraction'] == .5
    assert np.isnan(stats['train_test_feature_overlap'])


def test_mixed_features_use_only_training_documents_and_numeric_scale():
    from source.selection._vendor.cover.feature_transformer import tfidf

    data = {
        'features': csr_matrix([[1, 0], [1, 0], [0, 1], [0, 0]]),
        'vocab': np.array(['genre=drama', 'genre=comedy']),
        'content': pd.DataFrame({
            'text': ['series space', 'series drama', 'space orphan', None],
            'num=price': [5.5, 10.0, 100.0, np.nan],
        }),
    }
    config = {'min_feature_count': 1}
    train, test, names, n_categorical = stage_features(data, [0, 1], [2, 3], config)
    assert names.tolist() == ['genre=drama', 'num=price', 'text=drama', 'text=series', 'text=space']
    assert n_categorical == 1
    assert train[0, 1] == pytest.approx(.55)
    assert test[0, 1] == pytest.approx(10.)
    assert test[0, 4] == pytest.approx(1.)
    assert test[1].nnz == 0
    assert train[0, 4] > train[0, 3]
    weighted = tfidf(train, None, {'n_categorical_features': n_categorical}, None)
    assert (weighted[:, 1:] != train[:, 1:]).nnz == 0


def test_text_features_drop_unknown_corpus_and_allow_empty_eval():
    from source.data_prep.splits.content import text_features

    train, test, names = text_features(pd.Series(['only', 'singleton']), pd.Series(['only']), 2, 10)
    assert (train.shape, test.shape, names) == ((2, 0), (1, 0), [])
    train, test, names = text_features(pd.Series(['used', 'used']), pd.Series([], dtype=str), 2, 10)
    assert (train.shape, test.shape, names) == ((2, 1), (0, 1), ['text=used'])
