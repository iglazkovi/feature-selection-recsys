import json
import random

import pandas as pd

from source.algo.coldstart.base import build_model
from source.evaluation.evaluation import evaluate_steps
from source.helpers.preprocessing import apply_selection, empty_items
from source.helpers.sampler import random_grid, split_grid_config, suggest_categorical_params


def select_features(FeatureSelector, selection_name, selection_config, data, cache):
    return cache.get_or_compute(
        selection_name, selection_config, data,
        lambda: FeatureSelector(selection_config).select_features(data['train'], data['features'], data['data_description']),
    )


def evaluate_config(data, Model, model_config, selected, time_split, steps, topn, chunk_size=None):
    train_features = apply_selection(data['features'], selected)
    eval_features = apply_selection(data['cold_item_features'], selected)
    model = build_model(Model, model_config, data['train'], train_features, data['data_description'])
    return evaluate_steps(
        model, eval_features, data['eval_events'], data['warm_users'], time_split,
        steps, data['data_description'], topn, chunk_size=chunk_size, empty_items=empty_items(eval_features),
    )


def gridsearch_coldstart(namespace, Model, model_param_grid, FeatureSelector, selection_param_grid, data, time_split, cache, selection_name):
    overlap = set(model_param_grid) & set(selection_param_grid)
    if overlap:
        raise ValueError(f'Model and selector parameters must have different names, both define {sorted(overlap)}; add the _fs suffix to selector parameters.')
    grid = {**model_param_grid, **selection_param_grid}
    target = f'{namespace.target_metric}@{namespace.topn}'
    trials = []
    scores = {}
    best = None

    def run_trial(params):
        nonlocal best
        key = json.dumps(params, sort_keys=True, default=str)
        if key in scores:
            return scores[key]
        model_config, selection_config = split_grid_config(params, model_param_grid, selection_param_grid)
        selected = select_features(FeatureSelector, selection_name, selection_config, data, cache)
        metrics = evaluate_config(
            data, Model, model_config, selected, time_split, [0],
            namespace.topn, getattr(namespace, 'evaluation_chunk_size', None),
        )
        overall = metrics[metrics['scope'] == 'overall'] if not metrics.empty else metrics
        score = float(overall[target].iloc[0]) if not overall.empty else float('-inf')
        if best is None or score > best[0]:
            best = (score, model_config, selection_config)
        trials.append({
            'model_config': json.dumps(model_config, sort_keys=True),
            'selection_config': json.dumps(selection_config, sort_keys=True),
            'score': score,
        })
        scores[key] = score
        return score

    search_backend = getattr(namespace, 'search_backend', 'random_grid')
    if search_backend == 'random_grid':
        candidates, names = random_grid(grid, n=namespace.n_trials, rng=random.Random(namespace.seed))
        for values in candidates:
            run_trial(dict(zip(names, values)))
    elif search_backend == 'optuna':
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(seed=getattr(namespace, 'optuna_sampler_seed', namespace.seed))
        study = optuna.create_study(direction='maximize', sampler=sampler)
        study.optimize(lambda trial: run_trial(suggest_categorical_params(trial, grid)), n_trials=namespace.n_trials)
    else:
        raise ValueError(f"Unknown search backend '{search_backend}'. Use random_grid or optuna.")
    return {'model': best[1], 'selection': best[2]}, pd.DataFrame(trials)
