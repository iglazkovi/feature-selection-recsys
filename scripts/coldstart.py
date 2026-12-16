import argparse
import json
import os
from functools import partial

try:
    import libcontext
except ModuleNotFoundError:
    from scripts import libcontext
import yaml

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, 'scripts', 'configs', 'experiments', 'coldstart.yaml')


def load_yaml(path, default=None):
    if not os.path.isfile(path):
        if default is not None:
            return default
        raise FileNotFoundError(path)
    with open(path, encoding='utf-8') as stream:
        return yaml.safe_load(stream) or {}


def resolve_config_path(namespace):
    config_path = namespace.config_path
    if not os.path.isabs(config_path) and not os.path.isdir(config_path):
        config_path = os.path.join(PROJECT_ROOT, config_path)
    return config_path


def load_dataset_config(namespace):
    dataset_config = load_yaml(os.path.join(resolve_config_path(namespace), 'datasets', f'{namespace.dataset}.yml'))
    if namespace.split not in dataset_config.get('splits', {}):
        raise ValueError(f'Dataset config {namespace.dataset}.yml has no parameters for the {namespace.split} split.')
    split_config = {
        'min_feature_count': dataset_config.get('min_feature_count', 1),
        **dataset_config['splits'][namespace.split],
    }
    if 'max_text_features' in dataset_config:
        split_config.setdefault('max_text_features', dataset_config['max_text_features'])
    if getattr(namespace, 'seed', None) is not None:
        split_config['seed'] = int(namespace.seed)
    return dataset_config, split_config


def prepare_windows(namespace):
    from source.data_prep.data_loader import load_dataset
    from source.data_prep.splits.registry import make_windows

    dataset_config, split_config = load_dataset_config(namespace)
    dataset = load_dataset(namespace.dataset, namespace.dataset_path, dataset_config)
    print(f"dataset {namespace.dataset}: users {dataset['n_users']}, items {dataset['n_items']}, "
          f"interactions {len(dataset['events'])}, raw categorical features {dataset['features'].shape[1]}")
    return dataset_config, dataset, make_windows(namespace.split, dataset, split_config)


def output_directory(namespace):
    return getattr(namespace, 'output_dir', None) or os.path.join(
        namespace.result_path, namespace.exp_name, namespace.split, namespace.dataset, namespace.time_split
    )


def get_selection_dict():
    from source.selection.base import AllSelector, FrequentSelector, NoSelector, PopularSelector, RandomSelector
    from source.selection.mrbess import MrBeSSSelector
    from source.selection.cover import CoVerSelector
    from source.selection.canonical import CanonicalSelector
    from source.selection.canonical_maxvol import CanonicalMaxVolSelector

    return {
        'no': NoSelector,
        'all': AllSelector,
        'random': RandomSelector,
        'frequent': FrequentSelector,
        'popular': PopularSelector,
        'mrbess': MrBeSSSelector,
        'cover': CoVerSelector,
        'canonical': CanonicalSelector,
        'canonical_bfgs': CanonicalSelector,
        'canonical_maxvol_als': CanonicalMaxVolSelector,
        'canonical_maxvol_freq': CanonicalMaxVolSelector,
        'canonical_maxvol_bfgs': CanonicalMaxVolSelector,
    }


def main(namespace):
    namespace.n_trials = getattr(namespace, 'n_trials', None) or getattr(namespace, 'gridsize', None) or 1
    import pandas as pd

    from source.algo.coldstart.registry import get_model_class
    from scripts.analyze_selected_features import save_analysis
    from scripts.plot_results import plot_completed_run
    from source.analysis.dataset_stats import dataset_statistics
    from source.analysis.feature_shift import window_feature_shift
    from source.analysis.selected_features import feature_type_counts, selected_matrix_statistics
    from source.data_prep.splits.base import describe_stage
    from source.gridsearch import evaluate_config, gridsearch_coldstart, select_features
    from source.helpers.preprocessing import selected_feature_names
    from source.selection.cache import build_feature_selection_cache
    from source.selection.diagnostics import SelectionDiagnostics, diagnostic_columns
    from source.time_splits.registry import get_time_split_class

    selection_dict = get_selection_dict()

    config_path = resolve_config_path(namespace)
    unknown = [name for name in namespace.selection if name not in selection_dict]
    if unknown:
        raise ValueError(f'Unknown selection {unknown}. Possible variants: {sorted(selection_dict)}')
    model_param_grid = {
        model_name: load_yaml(os.path.join(config_path, 'models', f'{model_name}.yml'), default={})
        for model_name in namespace.models
    }
    if getattr(namespace, 'fast_models', False):
        if 'itemknn' in model_param_grid:
            model_param_grid['itemknn']['compact_scoring'] = [True]
        if 'hybridsvd' in model_param_grid:
            model_param_grid['hybridsvd']['factorization'] = ['auto']
    fixed_weight = getattr(namespace, 'itemknn_history_weight', None)
    weight_grid = getattr(namespace, 'itemknn_history_weights', None)
    if fixed_weight is not None and weight_grid is not None:
        raise ValueError('Choose either --itemknn_history_weight or --itemknn_history_weights.')
    if 'itemknn' in model_param_grid:
        if weight_grid is not None:
            model_param_grid['itemknn']['history_weight'] = weight_grid
        elif fixed_weight is not None:
            model_param_grid['itemknn']['history_weight'] = [fixed_weight]
    selection_param_grid = {
        selection_name: load_yaml(os.path.join(config_path, 'selection', f'{selection_name}.yml'), default={})
        for selection_name in namespace.selection
    }
    time_split_config = load_yaml(os.path.join(config_path, 'time_splits', f'{namespace.time_split}.yml'), default={})
    time_split = get_time_split_class(namespace.time_split)(time_split_config)

    dataset_config, dataset, windows = prepare_windows(namespace)
    if getattr(namespace, 'evaluation_chunk_size', None) is None:
        namespace.evaluation_chunk_size = dataset_config.get('evaluation_chunk_size')
    selection_cache = build_feature_selection_cache(namespace)
    selection_diagnostics = SelectionDiagnostics()
    use_item_history = getattr(namespace, 'use_item_history', False)

    results, trials, selections, selection_stats = [], [], [], []
    for window_id, window in enumerate(windows):
        print(f'window {window_id} {window["bounds"]}')
        print(f'  validation: {describe_stage(window["validation"])}')
        print(f'  test: {describe_stage(window["test"])}')
        test = window['test']
        for percentile in namespace.percentiles:
            for selection_name in namespace.selection:
                FeatureSelector = selection_dict[selection_name]
                selection_grid = {**selection_param_grid[selection_name], 'percentage_fs': [percentile]}
                for model_name in namespace.models:
                    Model = get_model_class(model_name)
                    model_grid = model_param_grid[model_name]
                    model_uses_history = use_item_history or (model_name == 'itemknn' and 'history_weight' in model_grid)
                    optimal, tuning = gridsearch_coldstart(
                        namespace, Model, model_grid, FeatureSelector, selection_grid,
                        window['validation'], time_split, selection_cache, selection_name,
                        diagnostics_callback=partial(selection_diagnostics.record, window_id, 'validation', selection_name),
                        use_item_history=model_uses_history,
                    )
                    selected, diagnostics = select_features(
                        FeatureSelector, selection_name, optimal['selection'], test, selection_cache,
                        return_diagnostics=True,
                    )
                    selection_diagnostics.record(window_id, 'test', selection_name, optimal['selection'], diagnostics)
                    model_config = optimal['model']
                    metrics = evaluate_config(
                        test, Model, model_config, selected, time_split, namespace.steps,
                        namespace.topn, namespace.evaluation_chunk_size, group_users=True,
                        use_item_history=model_uses_history,
                    )
                    labels = {
                        'window': window_id,
                        'percentile': percentile,
                        'selection': selection_name,
                        'model': model_name,
                    }
                    print(f'  {labels} best {optimal["model"]} {optimal["selection"]}')
                    print(metrics[metrics['scope'] == 'overall'].to_string(index=False))
                    results.append(pd.DataFrame({
                        **labels,
                        'n_selected': len(selected),
                        'model_config': json.dumps(model_config, sort_keys=True),
                        'selection_config': json.dumps(optimal['selection'], sort_keys=True),
                        'bounds': json.dumps(window['bounds']),
                        **diagnostic_columns(diagnostics),
                    }, index=metrics.index).join(metrics))
                    trials.append(tuning.assign(**labels))
                    names = selected_feature_names(test['feature_names'], selected)
                    selections.append({
                        **labels,
                        'selection_config': optimal['selection'],
                        'n_features': int(test['features'].shape[1]),
                        'selection_seconds': diagnostics['selection_seconds'],
                        'indices': selected.tolist(),
                        'features': names,
                    })
                    selection_stats.append({
                        **labels,
                        'selection_seconds': diagnostics['selection_seconds'],
                        **selected_matrix_statistics(test['features'], test['cold_item_features'], test['train'], selected),
                        'feature_types': json.dumps(feature_type_counts(names), ensure_ascii=False),
                    })

    dir_to_save = output_directory(namespace)
    os.makedirs(dir_to_save, exist_ok=True)
    pd.DataFrame([dataset_statistics(dataset['events'])]).to_csv(os.path.join(dir_to_save, 'dataset_stats.csv'), index=False)
    selection_diagnostics.save(dir_to_save)
    results = pd.concat(results, ignore_index=True)
    results.to_csv(os.path.join(dir_to_save, 'results.csv'), index=False)
    pd.concat(trials, ignore_index=True).to_csv(os.path.join(dir_to_save, 'trials.csv'), index=False)
    pd.DataFrame(selection_stats).to_csv(os.path.join(dir_to_save, 'selection_stats.csv'), index=False)
    pd.DataFrame(window_feature_shift(dataset, windows)).to_csv(os.path.join(dir_to_save, 'feature_shift.csv'), index=False)
    with open(os.path.join(dir_to_save, 'selections.jsonl'), 'w', encoding='utf-8') as stream:
        for row in selections:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    with open(os.path.join(dir_to_save, 'config.yaml'), 'w', encoding='utf-8') as stream:
        yaml.safe_dump(
            {**vars(namespace), 'dataset_config': dataset_config, 'time_split_config': time_split_config,
             'feature_encoding': 'tfidf_numeric_categorical'},
            stream, sort_keys=False, allow_unicode=True,
        )
    print(f'selection cache: {selection_cache.hits} hits, {selection_cache.misses} misses')
    save_analysis(dir_to_save)
    plot_completed_run(results, namespace, dir_to_save)
    print(f'saved to {dir_to_save}')
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Cold-start feature selection experiment. Unset options are taken from --config.')
    parser.add_argument('--config', type=str, default=DEFAULT_CONFIG, help='YAML file with default values')
    parser.add_argument('--exp_name', type=str, help='name of the experiment')
    parser.add_argument('--models', nargs='+', type=str, help='models from source/algo/coldstart/registry.py')
    parser.add_argument('--dataset', type=str, help='dataset name, see scripts/configs/datasets')
    parser.add_argument('--result_path', type=str, help='directory to save experiment results')
    parser.add_argument('--dataset_path', type=str, help='directory where prepared datasets are stored')
    parser.add_argument('--output_dir', type=str, help='direct directory for this experiment output')
    parser.add_argument('--selection', nargs='+', type=str, help='feature selection methods')
    parser.add_argument('--percentiles', nargs='+', type=float, help='fractions of the whole feature set to keep')
    parser.add_argument('--config_path', type=str, help='directory with models, selection, datasets and time_splits configs')
    parser.add_argument('--split', type=str, choices=['temporal', 'random'])
    parser.add_argument('--time_split', type=str, choices=['all_remaining', 'next_one', 'fixed_holdout'])
    parser.add_argument('--steps', nargs='+', type=int, help='numbers of known users k for sequential evaluation')
    parser.add_argument('--validation_steps', nargs='+', type=int,
                        help='k values whose validation scores are averaged for hyperparameter selection (default: 0)')
    parser.add_argument('--use_item_history', action='store_true', default=None,
                        help='Use known item interactions in ItemKNN and HybridSVD predictions at k > 0')
    parser.add_argument('--fast_models', action='store_true', default=None,
                        help='Use compact ItemKNN scoring and the smaller HybridSVD spectral problem')
    parser.add_argument('--itemknn_history_weight', type=float,
                        help='Enable ItemKNN item history with this weight between 0 and 1; features get the remaining weight')
    parser.add_argument('--itemknn_history_weights', nargs='+', type=float,
                        help='History weights to evaluate for each ItemKNN configuration; requires validation with k > 0')
    parser.add_argument('--topn', type=int)
    parser.add_argument('--gridsize', type=int)
    parser.add_argument('--n_trials', type=int, help='Number of sampled configurations. For ItemKNN, samples selector configurations and tests all configured neighbor counts.')
    parser.add_argument('--target_metric', type=str)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--search_backend', type=str, choices=['random_grid', 'optuna'])
    parser.add_argument('--optuna_sampler_seed', type=int)
    parser.add_argument('--evaluation_chunk_size', type=int)
    parser.add_argument('--feature_selection_cache', type=str, choices=['disk', 'memory', 'none'])
    parser.add_argument('--feature_selection_cache_dir', type=str)
    args = vars(parser.parse_args(argv))
    config = load_yaml(args.pop('config'))
    config.pop('defaults', None)
    config.pop('hydra', None)
    config.update({key: value for key, value in args.items() if value is not None})
    return argparse.Namespace(**config)


if __name__ == '__main__':
    main(parse_args())
