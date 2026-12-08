import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import source.selection.canonical_maxvol as module
from source.selection.cache import SelectionCache
from source.selection.canonical import CanonicalProblem
from source.selection.canonical_maxvol import CanonicalMaxVolSelector, feature_basis


def data():
    rng = np.random.default_rng(37)
    return (sparse.csr_matrix((rng.random((18, 14)) < .4).astype(float)),
            sparse.csr_matrix((rng.random((14, 9)) < .5).astype(float)))


def config(optimizer='als_pursuit', **kwargs):
    return dict(percentage_fs=.4, cp_rank_fs=2, history_dim_fs=3, ridge_fs=.01,
                optimizer_fs=optimizer, max_iter_fs=1000 if optimizer=='varpro_bfgs' else 10,
                n_starts_fs=1, warmup_iter_fs=3, cg_max_iter_fs=100, **kwargs)


def test_basis_preserves_feature_subspace_and_respects_budget():
    embedding = np.random.default_rng(20).normal(size=(19, 4))
    basis, rank = feature_basis(embedding, 7)
    assert rank == 4
    np.testing.assert_allclose(basis.T @ basis, np.eye(4), atol=1e-12)
    np.testing.assert_allclose(basis @ (basis.T @ embedding), embedding, atol=1e-12)
    basis, rank = feature_basis(embedding, 2)
    assert basis.shape == (19, 2) and rank == 4
    basis, rank = feature_basis(np.column_stack([embedding, embedding[:, 0]]), 7)
    assert rank == 4


def test_frequency_weighting_changes_maxvol_choice(monkeypatch):
    a = sparse.csr_matrix((1, 4))
    f = sparse.csr_matrix([[8, 1, 0], [0, 1, 0], [0, 1, 1], [0, 1, 0]])
    embedding = np.array([[1.25], [1.0], [.2]])
    diagnostics = {'n_selected': 3, 'encoder_fit_seconds': 0.0}
    monkeypatch.setattr(CanonicalMaxVolSelector, '_encode',
                        lambda self, interactions, features: (embedding, diagnostics, False))

    unweighted = CanonicalMaxVolSelector(config())
    zero = CanonicalMaxVolSelector(config(frequency_alpha_fs=0.0))
    weighted = CanonicalMaxVolSelector(config(frequency_alpha_fs=0.5))

    np.testing.assert_array_equal(unweighted.select_features(a, f, {}), [0])
    np.testing.assert_array_equal(zero.select_features(a, f, {}), [0])
    np.testing.assert_array_equal(weighted.select_features(a, f, {}), [1])
    assert weighted.get_diagnostics()['frequency_alpha'] == 0.5


@pytest.mark.parametrize('optimizer', ['als_pursuit', 'varpro_bfgs'])
def test_training_uses_all_features_then_calls_upstream_maxvol(optimizer, monkeypatch):
    a, f = data()
    calls, captured = [], []
    original, upstream = CanonicalProblem.fit, module.maxvol_rect

    def fit(problem, *args, **kwargs):
        calls.append((args, kwargs))
        return original(problem, *args, **kwargs)

    def maxvol(basis, **kwargs):
        result = upstream(basis, **kwargs)
        captured.append((basis.copy(), kwargs, result[0].copy()))
        return result

    monkeypatch.setattr(CanonicalProblem, 'fit', fit)
    monkeypatch.setattr(module, 'maxvol_rect', maxvol)
    selector = CanonicalMaxVolSelector(config(optimizer))
    selected = selector.select_features(a, f, {})
    assert calls[0][0][1] == f.shape[1]
    assert calls[0][1]['optimizer'] == optimizer
    assert len(selected) == 4 and len(set(selected)) == 4
    basis, options, expected = captured[0]
    np.testing.assert_array_equal(selected, np.sort(expected))
    assert options['dr_min'] == options['dr_max'] == 4-basis.shape[1]
    stats = selector.get_diagnostics()
    assert stats['encoder_n_selected'] == 9 and stats['n_selected'] == 4
    assert stats['n_active_groups'] <= 4
    assert stats['sse_scope'] == 'full_encoder'
    assert stats['selection_stop_reason'] == 'maxvol_complete'
    if optimizer == 'varpro_bfgs':
        assert stats['converged'] and stats['scaled_gradient_inf'] <= 1e-6


def test_encoder_is_reused_across_budgets_and_representations(monkeypatch):
    a, f = data()
    cache = SelectionCache('memory')
    calls, original = [], CanonicalProblem.fit

    def fit(problem, *args, **kwargs):
        calls.append(1)
        return original(problem, *args, **kwargs)

    monkeypatch.setattr(CanonicalProblem, 'fit', fit)
    first = CanonicalMaxVolSelector(config())
    first.bind_runtime(cache)
    first.select_features(a, f, {})
    settings = config(embedding_fs='right')
    settings['percentage_fs'] = .6
    second = CanonicalMaxVolSelector(settings)
    second.bind_runtime(cache)
    selected = second.select_features(a, f, {})
    assert len(calls) == 1
    assert len(selected) == 5
    assert second.get_diagnostics()['encoder_fit_reused']
    assert first.get_diagnostics()['train_sse'] == second.get_diagnostics()['train_sse']
    assert second.get_diagnostics()['requested_embedding_rank'] == 2


def test_zero_embedding_and_no_selection_cases_are_explicit():
    a, f = data()
    selector = CanonicalMaxVolSelector(config())
    selected = selector.select_features(a*0, f, {})
    expected = np.sort(np.argsort(-np.asarray(f.getnnz(axis=0)).ravel(), kind='stable')[:4])
    np.testing.assert_array_equal(selected, expected)
    assert selector.get_diagnostics()['selection_stop_reason'] == 'zero_embedding_frequency_fallback'
    for percentage in [0., 1.]:
        settings = config()
        settings['percentage_fs'] = percentage
        selector = CanonicalMaxVolSelector(settings)
        np.testing.assert_array_equal(selector.select_features(a, f, {}), np.arange(9 if percentage else 0))


@pytest.mark.parametrize('alias', ['canonical_maxvol_als', 'canonical_maxvol_bfgs', 'canonical_maxvol_freq'])
def test_hybrid_runs_in_existing_pipeline(alias, tmp_path, monkeypatch):
    from scripts import coldstart
    a, f = data()
    stage = dict(train=a, features=f, cold_item_features=f[:2],
        eval_events=pd.DataFrame(dict(item=[0, 1], user=[0, 1], timestamp=[0, 1])),
        warm_users=np.ones(18, dtype=bool),
        user_groups=dict(niche=np.arange(6), median=np.arange(6, 12), popular=np.arange(12, 18)),
        feature_names=np.array([f'kind={i}' for i in range(9)]),
        data_description=dict(n_users=18, n_items=14, n_features=9))
    monkeypatch.setattr(coldstart, 'prepare_windows', lambda args: ({}, {'events': stage['eval_events']}, [dict(bounds={}, validation=stage, test=stage)]))
    monkeypatch.setattr('source.analysis.feature_shift.window_feature_shift', lambda *args: [])
    original = coldstart.load_yaml

    def settings(path, *args, **kwargs):
        if str(path).endswith(f'/selection/{alias}.yml'):
            values = config('varpro_bfgs' if alias.endswith('bfgs') else 'als_pursuit')
            values.pop('percentage_fs')
            if alias == 'canonical_maxvol_freq':
                values['frequency_alpha_fs'] = .5
            return {key: [value] for key, value in values.items()}
        return original(path, *args, **kwargs)

    monkeypatch.setattr(coldstart, 'load_yaml', settings)
    results = coldstart.main(coldstart.parse_args(['--models', 'itemknn', '--selection', alias,
        '--percentiles', '.4', '--steps', '0', '--topn', '2', '--n_trials', '1',
        '--feature_selection_cache', 'memory', '--output_dir', str(tmp_path)]))
    assert set(results.scope) == {'overall', 'metadata_available', 'pure_cold', 'niche', 'median', 'popular'}
    assert results.n_selected.eq(4).all()
    assert results.fs_encoder_n_features.eq(9).all()
    assert results.fs_selection_stop_reason.eq('maxvol_complete').all()
    if alias == 'canonical_maxvol_freq':
        assert results.fs_frequency_alpha.eq(.5).all()


def test_common_comparison_and_plot_include_maxvol(tmp_path, monkeypatch):
    from argparse import Namespace
    from scripts import coldstart, plot_results

    rng = np.random.default_rng(37)
    a = sparse.csr_matrix((rng.random((18, 14)) < .4).astype(float))
    f = sparse.csr_matrix((rng.random((14, 40)) < .5).astype(float))
    stage = dict(train=a, features=f, cold_item_features=f[:2],
        eval_events=pd.DataFrame(dict(item=[0, 0, 0, 1, 1, 1], user=[0, 1, 6, 7, 12, 13], timestamp=np.arange(6))),
        warm_users=np.ones(18, dtype=bool),
        user_groups=dict(niche=np.arange(6), median=np.arange(6, 12), popular=np.arange(12, 18)),
        feature_names=np.array([f'kind={i}' for i in range(40)]),
        data_description=dict(n_users=18, n_items=14, n_features=40))
    monkeypatch.setattr(coldstart, 'prepare_windows', lambda args: ({}, {'events': stage['eval_events']}, [dict(bounds={}, validation=stage, test=stage)]))
    monkeypatch.setattr('source.analysis.feature_shift.window_feature_shift', lambda *args: [])
    original = coldstart.load_yaml

    def settings(path, *args, **kwargs):
        if str(path).endswith('/selection/canonical.yml'):
            return dict(cp_rank_fs=[2], history_dim_fs=[3], ridge_fs=[.01], max_iter_fs=[3], n_starts_fs=[1])
        if str(path).endswith('/selection/mrbess.yml'):
            return dict(rank_fs=[2], max_iter_fs=[5])
        if str(path).endswith('/selection/cover.yml'):
            return dict(embedding_rank_fs=[2], alpha_fs=[.5], deg_fs=[0.])
        if str(path).endswith('/selection/canonical_maxvol_als.yml'):
            return dict(cp_rank_fs=[2], history_dim_fs=[3], ridge_fs=[.01], max_iter_fs=[5],
                        n_starts_fs=[1], optimizer_fs=['als_pursuit'], embedding_fs=['joint', 'right'])
        return original(path, *args, **kwargs)

    monkeypatch.setattr(coldstart, 'load_yaml', settings)
    args = coldstart.parse_args(['--models', 'itemknn', '--dataset', 'amazon_video_games',
        '--selection', 'no', 'all', 'random', 'frequent', 'popular', 'mrbess', 'cover', 'canonical', 'canonical_maxvol_als',
        '--n_trials', '4',
        '--percentiles', '.1', '.3', '--steps', '0', '1', '--topn', '2',
        '--feature_selection_cache', 'memory', '--output_dir', str(tmp_path/'metrics')])
    results = coldstart.main(args)
    assert set(results.selection) == set(args.selection)
    assert results.selection.nunique() == 9
    new = results[results.selection.eq('canonical_maxvol_als') & results.scope.eq('overall')]
    assert new.n_selected.tolist() == [4, 4, 12, 12]
    assert new.fs_encoder_n_features.eq(40).all()
    assert new['NDCG@2'].between(0, 1).all()
    plot_results.build_plots(results.assign(dataset=args.dataset), Namespace(
        model='itemknn', metric='NDCG@2', scope='overall', selection=None,
        step=0, percentile=.1, exp_dir=str(tmp_path/'comparison')))
    assert (tmp_path/'comparison/plots/NDCG_at_2_itemknn_amazon_video_games.png').is_file()
