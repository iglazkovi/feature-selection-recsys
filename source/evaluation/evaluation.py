import numpy as np
import pandas as pd

METRICS = ['HR', 'Recall', 'Precision', 'MRR', 'NDCG']
CELL_BUDGET = 20_000_000


def topn_recommendations(scores, topn=10):
    assert isinstance(scores, np.ndarray), 'Scores must be a dense numpy array!'
    if scores.ndim != 2:
        raise ValueError(f'Scores must be a 2D array, got shape {scores.shape}.')

    topn = min(max(int(topn), 0), scores.shape[1])
    if topn == 0 or scores.shape[0] == 0:
        return np.empty((scores.shape[0], 0), dtype=np.intp)

    kth = scores.shape[1] - topn
    candidates = np.argpartition(scores, kth, axis=1)[:, -topn:]
    candidate_scores = np.take_along_axis(scores, candidates, axis=1)
    order = np.argsort(-candidate_scores, axis=1)
    return np.take_along_axis(candidates, order, axis=1)


def resolve_chunk_size(chunk_size, n_items, n_users):
    if chunk_size is None:
        chunk_size = CELL_BUDGET // max(n_users, 1)
    return max(int(chunk_size), 1) if n_items else 1


def rank_candidate_scores(scores, candidate_users, n_users, topn, mask_excluded):
    if topn == 0:
        return np.empty((len(scores), 0), dtype=np.intp)
    local = topn_recommendations(scores, topn + 1)
    values = np.take_along_axis(scores, local, axis=1)
    predicted = candidate_users[local[:, :topn]]
    ties = (values[:, :-1] == values[:, 1:]).any(axis=1)
    for row in np.flatnonzero(ties | np.isneginf(values[:, topn - 1])):
        full = np.full((1, n_users), -np.inf)
        full[0, candidate_users] = scores[row]
        ranked = topn_recommendations(full, topn)[0]
        if mask_excluded:
            ranked[np.isneginf(full[0, ranked])] = -1
        predicted[row] = ranked
    return predicted


def score_items(model, features, holdout, warm_users, data_description, topn, chunk_size=None, predict=None,
                candidate_users=None):
    num_items = features.shape[0]
    if len(holdout) != num_items:
        raise ValueError(f'Holdout length {len(holdout)} does not match feature rows {num_items}.')

    topn = min(max(int(topn), 0), int(warm_users.sum()))
    holdout = holdout.reset_index(drop=True)
    has_candidate_exclusions = 'excluded_users' in holdout
    excluded_users = holdout.get('excluded_users', holdout['known'])
    chunk_size = resolve_chunk_size(chunk_size, num_items, data_description['n_users'])
    per_item = {metric: np.zeros(num_items) for metric in METRICS}
    predicted = np.empty((num_items, topn), dtype=np.intp)
    if candidate_users is not None:
        user_positions = np.full(len(warm_users), -1, dtype=np.intp)
        user_positions[candidate_users] = np.arange(len(candidate_users))

    for start in range(0, num_items, chunk_size):
        stop = min(start + chunk_size, num_items)
        known = holdout['known'].iloc[start:stop].tolist()
        if predict is None:
            batch_scores = model.predict_with_history(features[start:stop, :], data_description, known)
        else:
            batch_scores = predict(start, stop)
        scores = np.array(batch_scores, dtype=np.float64)
        if candidate_users is None:
            scores[:, ~warm_users] = -np.inf
            for pos, excluded in enumerate(excluded_users.iloc[start:stop]):
                scores[pos, excluded] = -np.inf
            predicted_users = topn_recommendations(scores, topn=topn)
            assert predicted_users.shape[0] == stop - start
            if has_candidate_exclusions:
                # A short candidate list can leave masked entries at the end of the top-k array.
                ranked_scores = np.take_along_axis(scores, predicted_users, axis=1)
                predicted_users[np.isneginf(ranked_scores)] = -1
        else:
            for pos, excluded in enumerate(excluded_users.iloc[start:stop]):
                positions = user_positions[excluded]
                scores[pos, positions[positions >= 0]] = -np.inf
            predicted_users = rank_candidate_scores(scores, candidate_users, len(warm_users), topn,
                                                    has_candidate_exclusions)
        predicted[start:stop] = predicted_users

        for pos, holdout_users in enumerate(holdout['target'].iloc[start:stop]):
            record_hits(per_item, start + pos, predicted_users[pos], holdout_users, topn)
    return per_item, predicted, topn


def record_hits(per_item, row, ranking, holdout_users, topn):
    hits_mask = np.isin(ranking, holdout_users)
    if hits_mask.any():
        per_item['HR'][row] = 1.0
        per_item['MRR'][row] = 1 / (np.where(hits_mask)[0][0] + 1.0)
        per_item['Recall'][row] = hits_mask.sum() / len(holdout_users)
        per_item['Precision'][row] = hits_mask.sum() / topn

        dcg = np.sum(1.0 / np.log2(np.where(hits_mask)[0] + 2))
        idcg = np.sum(1.0 / np.log2(np.arange(min(len(holdout_users), topn)) + 2))
        per_item['NDCG'][row] = dcg / idcg


def user_group_metrics(predicted, holdout, groups, topn):
    rows = []
    for name, users in groups.items():
        counts = len(holdout)
        per_item = {metric: np.zeros(counts) for metric in METRICS}
        evaluated = np.zeros(counts, dtype=bool)
        covered = set()
        n_targets = 0
        members = set(users)
        for row, (ranking, target, known) in enumerate(zip(predicted, holdout['target'], holdout['known'])):
            known_set = set(known)
            covered.update(u for u in ranking if u in members and u not in known_set)
            relevant = [u for u in target if u in members and u not in known_set]
            if relevant:
                evaluated[row] = True
                n_targets += len(relevant)
                record_hits(per_item, row, ranking, relevant, topn)
        metrics = {f'{m}@{topn}': v[evaluated].mean() if evaluated.any() else np.nan for m, v in per_item.items()}
        rows.append({'scope': name, **metrics, f'COV@{topn}': len(covered) / len(users) if len(users) else np.nan,
                     'N_items': int(evaluated.sum()), 'N_targets': n_targets})
    return rows


def summarize(per_item, predicted, holdout, mask, n_warm, topn):
    num_items = int(mask.sum())
    results = {f'{metric}@{topn}': float(values[mask].mean()) if num_items else 0.0 for metric, values in per_item.items()}
    covered = np.unique(predicted[mask])
    results[f'COV@{topn}'] = np.count_nonzero(covered >= 0) / n_warm if num_items and n_warm else 0.0
    results['N_items'] = num_items
    results['N_targets'] = int(holdout['target'][mask].map(len).sum()) if num_items else 0
    return results


def evaluate_coldstart(model, features, holdout, warm_users, data_description, topn, chunk_size=None,
                       strata=None, user_groups=None, predict=None, candidate_users=None):
    holdout = holdout.reset_index(drop=True)
    strata = strata or {'overall': np.ones(features.shape[0], dtype=bool)}
    per_item, predicted, topn = score_items(model, features, holdout, warm_users, data_description, topn, chunk_size,
                                            predict, candidate_users)
    n_warm = int(warm_users.sum())
    rows = [{'scope': scope, **summarize(per_item, predicted, holdout, mask, n_warm, topn)} for scope, mask in strata.items()]
    if user_groups is not None:
        rows.extend(user_group_metrics(predicted, holdout, user_groups, topn))
    return rows


def build_strata(empty_items):
    return {
        'overall': np.ones(len(empty_items), dtype=bool),
        'metadata_available': ~empty_items,
        'pure_cold': empty_items,
    }


def evaluate_steps(model, cold_item_features, eval_events, warm_users, time_split, steps, data_description, topn,
                   chunk_size=None, empty_items=None, user_groups=None, use_item_history=False):
    if empty_items is None:
        empty_items = np.zeros(cold_item_features.shape[0], dtype=bool)
    rows = []
    prepare_history = getattr(model, 'prepare_item_history', None) if use_item_history else None
    prepare_candidate_scoring = getattr(model, 'prepare_candidate_scoring', None)
    candidates = np.flatnonzero(warm_users) if prepare_candidate_scoring else None
    prepare_candidates = (prepare_candidate_scoring(candidates)
                          if candidates is not None and 0 < len(candidates) < len(warm_users) else None)
    for step in steps:
        holdout = time_split.build(eval_events, step)
        if holdout.empty:
            continue
        items = holdout['item'].to_numpy()
        features = cold_item_features[items]
        predict = None
        if prepare_candidates is not None:
            known_users = holdout['known'].tolist() if step > 0 and use_item_history else None
            predict = prepare_candidates(features, known_users)
        elif step > 0 and prepare_history is not None:
            predict = prepare_history(features, data_description, holdout['known'].tolist())
        for metrics in evaluate_coldstart(
            model,
            features,
            holdout,
            warm_users,
            data_description,
            topn,
            chunk_size=chunk_size,
            strata=build_strata(empty_items[items]), user_groups=user_groups, predict=predict,
            candidate_users=candidates if prepare_candidates is not None else None,
        ):
            rows.append({'step': step, **metrics})
    return pd.DataFrame(rows)
