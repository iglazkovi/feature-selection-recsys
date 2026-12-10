from itertools import combinations
import math

import numpy as np
from scipy import sparse
from scipy.stats import hypergeom, t


def rank_biased_overlap(left, right, persistence=0.9):
    if not 0 < persistence < 1:
        raise ValueError("persistence must be between zero and one")
    depth = min(len(left), len(right))
    if depth == 0:
        return 1.0 if len(left) == len(right) else 0.0
    left_seen, right_seen = set(), set()
    weighted = 0.0
    agreement = 0.0
    for rank, (left_value, right_value) in enumerate(
        zip(left[:depth], right[:depth]), start=1
    ):
        left_seen.add(left_value)
        right_seen.add(right_value)
        agreement = len(left_seen & right_seen) / rank
        weighted += agreement * persistence ** (rank - 1)
    return (1 - persistence) * weighted + agreement * persistence**depth


def overlap_statistics(left, right, vocabulary_size):
    left, right = tuple(left), tuple(right)
    if len(left) != len(right):
        raise ValueError("Selections must have the same budget")
    if len(set(left)) != len(left) or len(set(right)) != len(right):
        raise ValueError("Selections must not contain duplicates")
    if vocabulary_size < len(left):
        raise ValueError("Vocabulary cannot be smaller than a selection")
    budget = len(left)
    intersection = len(set(left) & set(right))
    union = 2 * budget - intersection
    expected = budget * budget / vocabulary_size if vocabulary_size else 0.0
    return {
        "selected_count": budget,
        "intersection": intersection,
        "overlap_at_budget": intersection / budget if budget else 1.0,
        "jaccard": intersection / union if union else 1.0,
        "expected_random_intersection": expected,
        "expected_random_overlap": budget / vocabulary_size if vocabulary_size else 0.0,
        "overlap_enrichment": intersection / expected if expected else math.nan,
        "hypergeom_tail_p": (
            float(hypergeom.sf(intersection - 1, vocabulary_size, budget, budget))
            if budget else 1.0
        ),
        "rbo_p90": rank_biased_overlap(left, right, persistence=0.9),
    }


def paired_summary(values, confidence=0.95):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"mean": math.nan, "ci_low": math.nan, "ci_high": math.nan,
                "std": math.nan, "count": 0, "wins": 0, "ties": 0}
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if values.size > 1 else math.nan
    if values.size > 1:
        radius = float(t.ppf((1 + confidence) / 2, values.size - 1)) * std / math.sqrt(values.size)
    else:
        radius = math.nan
    return {
        "mean": mean,
        "ci_low": mean - radius if np.isfinite(radius) else math.nan,
        "ci_high": mean + radius if np.isfinite(radius) else math.nan,
        "std": std,
        "count": int(values.size),
        "wins": int(np.count_nonzero(values > 0)),
        "ties": int(np.count_nonzero(values == 0)),
    }


def pairwise_stability(selections):
    values = []
    for left, right in combinations((set(value) for value in selections), 2):
        union = left | right
        values.append(len(left & right) / len(union) if union else 1.0)
    return {
        "mean_pairwise_jaccard": float(np.mean(values)) if values else math.nan,
        "min_pairwise_jaccard": float(np.min(values)) if values else math.nan,
        "pair_count": len(values),
    }


def gini(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0 or values.sum() == 0:
        return 0.0
    values = np.sort(values)
    ranks = np.arange(1, values.size + 1)
    return float((2 * np.dot(ranks, values) / values.sum() - values.size - 1) / values.size)


def _matrix_diversity(features, indices, *, sample_limit=512, seed=0):
    indices = np.asarray(indices, dtype=np.intp)
    if len(indices) > sample_limit:
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(indices, sample_limit, replace=False))
    selected = features[:, indices].astype(np.float64).tocsc()
    gram = (selected.T @ selected).tocoo()
    diagonal = np.asarray(selected.getnnz(axis=0), dtype=float)
    mask = gram.row != gram.col
    denominator = np.sqrt(diagonal[gram.row[mask]] * diagonal[gram.col[mask]])
    cosine_sum = np.divide(
        gram.data[mask], denominator, out=np.zeros_like(denominator), where=denominator > 0
    ).sum()
    count = len(indices)
    pair_denominator = count * (count - 1)
    trace = diagonal.sum()
    frobenius_squared = float(np.square(gram.data).sum())
    participation_rank = trace * trace / frobenius_squared if frobenius_squared else 0.0
    return {
        "diversity_sample_size": count,
        "mean_pairwise_cosine": float(cosine_sum / pair_denominator) if pair_denominator else 0.0,
        "participation_rank": float(participation_rank),
        "normalized_participation_rank": float(participation_rank / count) if count else 0.0,
    }


def selected_matrix_statistics(
    warm_features,
    cold_features,
    train_interactions,
    indices,
    *,
    sample_limit=512,
    seed=0,
):
    if not sparse.issparse(warm_features) or not sparse.issparse(cold_features):
        raise TypeError("Feature matrices must be scipy sparse matrices")
    indices = np.asarray(indices, dtype=np.intp)
    if indices.ndim != 1 or len(np.unique(indices)) != len(indices):
        raise ValueError("indices must be one-dimensional and unique")
    if len(indices) and (indices.min() < 0 or indices.max() >= warm_features.shape[1]):
        raise ValueError("selected index outside the vocabulary")
    warm = warm_features[:, indices]
    cold = cold_features[:, indices]
    document_frequency = np.asarray(warm.getnnz(axis=0), dtype=float)
    item_degree = np.asarray(train_interactions.getnnz(axis=0), dtype=float)
    if item_degree.shape != (warm.shape[0],):
        raise ValueError("Interaction items and warm feature rows are misaligned")
    weighted_support = np.asarray((warm != 0).T @ item_degree).ravel()
    warm_counts = np.asarray(warm.getnnz(axis=1)).ravel()
    cold_counts = np.asarray(cold.getnnz(axis=1)).ravel()

    def distribution(prefix, values):
        result = {
            f"{prefix}_mean": float(np.mean(values)) if len(values) else math.nan,
            f"{prefix}_q10": float(np.quantile(values, 0.1)) if len(values) else math.nan,
            f"{prefix}_q90": float(np.quantile(values, 0.9)) if len(values) else math.nan,
        }
        if prefix == "interaction_support":
            result[f"{prefix}_median"] = float(np.median(values)) if len(values) else math.nan
        return result

    probabilities = document_frequency / warm.shape[0] if warm.shape[0] else np.array([])
    top_count = max(1, int(math.ceil(0.1 * len(document_frequency)))) if len(document_frequency) else 0
    top_share = (
        float(np.sort(document_frequency)[-top_count:].sum() / document_frequency.sum())
        if document_frequency.sum() else 0.0
    )
    result = {
        "selected_count": len(indices),
        "input_feature_count": warm_features.shape[1],
        "feature_density": probabilities.mean() if probabilities.size else math.nan,
        "warm_item_coverage": float(np.mean(warm_counts > 0)) if len(warm_counts) else math.nan,
        "cold_item_coverage": float(np.mean(cold_counts > 0)) if len(cold_counts) else math.nan,
        "warm_features_per_item": float(np.mean(warm_counts)) if len(warm_counts) else math.nan,
        "cold_features_per_item": float(np.mean(cold_counts)) if len(cold_counts) else math.nan,
        "warm_features_per_covered_item": (
            float(np.mean(warm_counts[warm_counts > 0])) if np.any(warm_counts > 0) else 0.0
        ),
        "cold_features_per_covered_item": (
            float(np.mean(cold_counts[cold_counts > 0])) if np.any(cold_counts > 0) else 0.0
        ),
        "document_frequency_gini": gini(document_frequency),
        "top_decile_activation_share": top_share,
        **distribution("document_frequency", document_frequency),
        **distribution("interaction_support", weighted_support),
    }
    result.update(_matrix_diversity(warm_features, indices, sample_limit=sample_limit, seed=seed))
    return result


def feature_type(label):
    label = str(label)
    return label.split("=", 1)[0] if "=" in label else "feature"


def feature_type_counts(labels):
    counts = {}
    for label in labels:
        kind = feature_type(label)
        counts[kind] = counts.get(kind, 0) + 1
    return counts
