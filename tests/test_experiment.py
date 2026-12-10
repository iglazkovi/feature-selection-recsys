from pathlib import Path

import pytest

from scripts.coldstart import main, parse_args
from source.data_prep.data_loader import prepared_path

DATA_PATH = Path(__file__).resolve().parents[1] / 'data'
DATASETS = ['amazon_video_games', 'amazon_beauty', 'amazon_beauty_2014', 'amazon_video_games_2018', 'ebnerd', 'mind', 'goodreads_crime', 'hm', 'kion', 'steam', 'beeradvocate']


def run_experiment(tmp_path, dataset, *args):
    if not (prepared_path(DATA_PATH, dataset) / 'interactions.parquet').is_file():
        pytest.skip(f'{dataset} is not prepared')
    results = main(parse_args([
        '--result_path', str(tmp_path), '--dataset_path', str(DATA_PATH), '--dataset', dataset,
        '--steps', '0', '--n_trials', '1', '--feature_selection_cache', 'memory', *args,
    ]))
    overall = results[results['scope'] == 'overall']
    assert overall['N_items'].gt(0).all()
    assert overall['NDCG@10'].between(0, 1).all()
    return results


@pytest.mark.parametrize('dataset', DATASETS)
def test_experiment_on_dataset(tmp_path, dataset):
    results = run_experiment(tmp_path, dataset, '--models', 'popular', 'itemknn', '--selection', 'all', '--percentiles', '1.0')
    assert (tmp_path / 'experiment' / 'temporal' / dataset / 'all_remaining' / 'results.csv').is_file()
    assert set(results['model']) == {'popular', 'itemknn'}
    plots = tmp_path / 'experiment' / 'temporal' / dataset / 'all_remaining' / 'plots'
    for model in ['popular', 'itemknn']:
        assert (plots / f'NDCG_at_10_{model}_{dataset}.png').stat().st_size > 0


@pytest.mark.parametrize('split', ['temporal', 'random'])
@pytest.mark.parametrize('time_split', ['all_remaining', 'next_one', 'fixed_holdout'])
def test_experiment_settings(tmp_path, split, time_split):
    results = run_experiment(
        tmp_path, 'amazon_video_games', '--models', 'itemknn', '--split', split, '--time_split', time_split,
        '--selection', 'no', 'all', 'random', 'frequent', 'popular', '--percentiles', '0.2',
    )
    assert set(results['selection']) == {'no', 'all', 'random', 'frequent', 'popular'}
