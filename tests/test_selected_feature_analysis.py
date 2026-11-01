import math

from scipy.sparse import csr_matrix

from source.analysis.selected_features import (
    overlap_statistics,
    paired_summary,
    pairwise_stability,
    rank_biased_overlap,
    selected_matrix_statistics,
)


def test_overlap_statistics_separate_actual_and_random_overlap():
    stats = overlap_statistics([0, 1, 2], [1, 2, 3], 10)
    assert stats["intersection"] == 2
    assert stats["overlap_at_budget"] == 2 / 3
    assert stats["jaccard"] == 1 / 2
    assert stats["expected_random_intersection"] == .9
    assert stats["expected_random_overlap"] == .3
    assert stats["overlap_enrichment"] == 2 / .9
    assert 0 <= stats["hypergeom_tail_p"] <= 1


def test_rank_biased_overlap_respects_order():
    assert rank_biased_overlap([1, 2, 3], [1, 2, 3]) == 1
    assert rank_biased_overlap([1, 2, 3], [3, 2, 1]) < 1
    assert rank_biased_overlap([], []) == 1


def test_paired_summary_uses_seed_differences():
    summary = paired_summary([1, 2, 3, 4, 5])
    assert summary["mean"] == 3
    assert summary["count"] == 5
    assert summary["wins"] == 5
    assert summary["ci_low"] < 3 < summary["ci_high"]


def test_pairwise_stability_uses_jaccard():
    summary = pairwise_stability([{1, 2}, {1, 3}, {1, 2}])
    assert summary["pair_count"] == 3
    assert math.isclose(summary["mean_pairwise_jaccard"], (1 / 3 + 1 + 1 / 3) / 3)


def test_selected_matrix_statistics_cover_cold_items_and_measure_redundancy():
    warm = csr_matrix([[1, 1, 0], [1, 1, 1], [0, 0, 1]])
    cold = csr_matrix([[1, 0, 0], [0, 0, 1], [0, 0, 0]])
    interactions = csr_matrix([[1, 0, 1], [0, 1, 0]])
    stats = selected_matrix_statistics(warm, cold, interactions, [0, 1], sample_limit=10)
    assert stats["warm_item_coverage"] == 2 / 3
    assert stats["cold_item_coverage"] == 1 / 3
    assert stats["mean_pairwise_cosine"] == 1
    assert stats["normalized_participation_rank"] == .5
    assert stats["interaction_support_mean"] == 2
