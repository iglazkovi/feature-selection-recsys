import numpy as np
from scipy.sparse import csr_matrix

from source.selection.base import AllSelector, FrequentSelector, NoSelector, PopularSelector, RandomSelector

FEATURES = csr_matrix(np.array([
    [1, 0, 0, 1],
    [1, 1, 0, 0],
    [1, 0, 1, 0],
    [0, 0, 1, 0],
]))
INTERACTIONS = csr_matrix(np.array([
    [0, 1, 0, 1],
    [0, 1, 0, 1],
    [1, 1, 0, 1],
]))


def select(Selector, percentage, **config):
    return list(Selector({'percentage_fs': percentage, **config}).select_features(INTERACTIONS, FEATURES, {}))


def test_all_and_no():
    assert select(AllSelector, 0.5) == [0, 1, 2, 3]
    assert select(NoSelector, 0.5) == []


def test_random_is_seeded_subset():
    first = select(RandomSelector, 0.5, seed_fs=1)
    assert len(first) == 2 == len(set(first))
    assert first == select(RandomSelector, 0.5, seed_fs=1)


def test_frequent_ranks_by_item_count():
    assert select(FrequentSelector, 0.5) == [0, 2]


def test_popular_ranks_by_interactions():
    assert select(PopularSelector, 0.5) == [0, 1]
    assert select(PopularSelector, 0.01) == [0]
