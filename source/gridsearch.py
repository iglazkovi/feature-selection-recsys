import json
import random
from time import perf_counter

import pandas as pd

from source.algo.coldstart.base import build_model
from source.evaluation.evaluation import evaluate_steps
from source.helpers.preprocessing import apply_selection, empty_items
from source.helpers.sampler import random_grid, split_grid_config, suggest_categorical_params
from source.selection.diagnostics import diagnostic_columns


def select_features(FeatureSelector, selection_name, selection_config, data, cache, return_diagnostics=False):
    def compute():
        selector = FeatureSelector(selection_config)
        if hasattr(selector, 'bind_runtime'):
            selector.bind_runtime(cache)
        start = perf_counter()
        selected = selector.select_features(data['train'], data['features'], data['data_description'])
        seconds = perf_counter() - start
        diagnostics = selector.get_diagnostics() if hasattr(selector, 'get_diagnostics') else None
        return selected, {**(diagnostics or {}), 'selection_seconds': seconds}

    version = getattr(FeatureSelector, 'diagnostics_version', None)
    if hasattr(FeatureSelector, 'cache_version'):
        version = FeatureSelector.cache_version(selection_config)
    selected, diagnostics = cache.get_or_compute_result(
        selection_name, selection_config, data, compute,
        diagnostics_version=['selection_seconds', version],
    )
    return (selected, diagnostics) if return_diagnostics else selected


def evaluate_config(data, Model, model_config, selected, time_split, steps, topn, chunk_size=None,
                    group_users=False, use_item_history=False):
    add_empty_feature = getattr(Model, 'add_empty_feature', True)
    train_features = apply_selection(data['features'], selected, add_empty_feature=add_empty_feature)
    eval_features = apply_selection(data['cold_item_features'], selected, add_empty_feature=add_empty_feature)
    empty = empty_items(eval_features) if add_empty_feature else eval_features.getnnz(axis=1) == 0
    model = build_model(Model, model_config, data['train'], train_features, data['data_description'])
    metrics = evaluate_steps(
        model, eval_features, data['eval_events'], data['warm_users'], time_split,
        steps, data['data_description'], topn, chunk_size=chunk_size, empty_items=empty,
        user_groups=data['user_groups'] if group_users else None,
        use_item_history=use_item_history,
    )
    if hasattr(model, 'get_training_diagnostics'):
        for name, value in model.get_training_diagnostics().items():
            metrics[f'model_{name}'] = value
    return metrics


def gridsearch_coldstart(namespace, Model, model_param_grid, FeatureSelector, selection_param_grid, data, time_split,
                        cache, selection_name, diagnostics_callback=None, use_item_history=False):
    prepare = getattr(FeatureSelector, 'prepare_param_grid', None)
    if prepare is not None:
        fractions = selection_param_grid.get('percentage_fs', [])
        selection_param_grid = prepare(selection_param_grid, *data['features'].shape, fractions[0])
    linked = {}
    if getattr(Model, 'selector_rank_parameter', None) in selection_param_grid:
        linked = {
            name: selector_parameter for name, selector_parameter in Model.selector_parameter_links.items()
            if selector_parameter in selection_param_grid
        }
    model_search_grid = {name: values for name, values in model_param_grid.items() if name not in linked}
    grid = {**model_search_grid, **selection_param_grid}
    full_grid = {name: grid[name] for name in getattr(Model, 'full_grid_parameters', ()) if name in grid}
    search_grid = {name: values for name, values in grid.items() if name not in full_grid}
    full_candidates, full_names = random_grid(full_grid, n=0)
    target = f'{namespace.target_metric}@{namespace.topn}'
    validation_steps = list(dict.fromkeys(getattr(namespace, 'validation_steps', None) or [0]))
    if len(model_param_grid.get('history_weight', [])) > 1 and not any(
        step > 0 and not time_split.build(data['eval_events'], step).empty for step in validation_steps
    ):
        raise ValueError('ItemKNN history weight search needs validation items at k > 0.')
    trials = []
    scores = {}
    best = None

    def run_trial(params):
        nonlocal best
        key = json.dumps(params, sort_keys=True, default=str)
        if key in scores:
            return scores[key]
        model_config, selection_config = split_grid_config(params, model_search_grid, selection_param_grid)
        model_config.update({name: selection_config[selector_parameter] for name, selector_parameter in linked.items()})
        selected, diagnostics = select_features(
            FeatureSelector, selection_name, selection_config, data, cache, return_diagnostics=True,
        )
        if diagnostics is not None and diagnostics_callback is not None:
            diagnostics_callback(selection_config, diagnostics)
        metrics = evaluate_config(
            data, Model, model_config, selected, time_split, validation_steps,
            namespace.topn, getattr(namespace, 'evaluation_chunk_size', None),
            use_item_history=use_item_history,
        )
        overall = metrics[metrics['scope'] == 'overall'] if not metrics.empty else metrics
        scores_by_step = overall.set_index('step')[target].to_dict() if not overall.empty else {}
        score = float(overall[target].mean()) if scores_by_step else float('-inf')
        if best is None or score > best[0]:
            best = (score, model_config, selection_config)
        trials.append({
            'model_config': json.dumps(model_config, sort_keys=True),
            'selection_config': json.dumps(selection_config, sort_keys=True),
            'score': score,
            'scores_by_step': json.dumps(scores_by_step, sort_keys=True),
            **diagnostic_columns(diagnostics),
            **({name: overall.iloc[0][name] for name in overall if name.startswith('model_')}
               if not overall.empty else {}),
        })
        scores[key] = score
        return score

    def run_candidate(params):
        return max(run_trial({**params, **dict(zip(full_names, values))}) for values in full_candidates)

    search_backend = getattr(namespace, 'search_backend', 'random_grid')
    if search_backend == 'random_grid':
        candidates, names = random_grid(search_grid, n=namespace.n_trials, rng=random.Random(namespace.seed))
        for values in candidates:
            run_candidate(dict(zip(names, values)))
    elif search_backend == 'optuna':
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(seed=getattr(namespace, 'optuna_sampler_seed', namespace.seed))
        study = optuna.create_study(direction='maximize', sampler=sampler)
        study.optimize(lambda trial: run_candidate(suggest_categorical_params(trial, search_grid)), n_trials=namespace.n_trials)
    else:
        raise ValueError(f"Unknown search backend '{search_backend}'. Use random_grid or optuna.")
    return {'model': best[1], 'selection': best[2]}, pd.DataFrame(trials)
