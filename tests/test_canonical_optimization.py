import numpy as np
import pytest
from scipy import sparse

from source.algo.coldstart.canonical import CanonicalRec
from source.gridsearch import select_features
from source.selection.cache import SelectionCache
from source.selection.canonical import CanonicalProblem, CanonicalSelector
from source.selection.canonical_optimization import VariableProjection, screen_supports, support_proposals


def problem(seed=37):
    rng = np.random.default_rng(seed)
    a = sparse.csr_matrix((rng.random((18, 14)) < .4).astype(float))
    f = sparse.csr_matrix((rng.random((14, 9)) < .5).astype(float))
    p = CanonicalProblem(a, f, 3)
    selected = np.array([0, 2, 4, 7])
    factors = p._initialize(2, selected, np.random.default_rng(2024), 100, 1e-10)
    return p, selected, factors


def test_elimination_and_compressed_loss_match_original_sparse_problem():
    p, selected, factors = problem()
    solver = VariableProjection(p, selected, factors, .01)
    x = solver.pack(*factors)
    state = solver.prepare(x)
    fitted = solver.factors(x)
    value, sse, gradients = p.loss(*fitted, .01, gradient=True)
    np.testing.assert_allclose(state['objective'], value, atol=1e-13)
    np.testing.assert_allclose(state['sse'], sse, atol=1e-11)
    expected = np.concatenate([gradients[0].ravel(), gradients[1][:, selected].ravel()])/solver.scale
    np.testing.assert_allclose(state['gradient'], expected, atol=1e-12)
    assert np.linalg.norm(gradients[2][:, selected]) < 1e-11


def test_reduced_gradient_and_hessian_match_finite_differences():
    p, selected, factors = problem()
    solver = VariableProjection(p, selected, factors, .01)
    x = solver.pack(*factors)
    rng = np.random.default_rng(20)
    d = rng.normal(size=len(x))
    d /= np.linalg.norm(d)
    eps = 1e-5
    finite_gradient = (solver.objective(x+eps*d)[0]-solver.objective(x-eps*d)[0])/(2*eps)
    np.testing.assert_allclose(finite_gradient, solver.objective(x)[1] @ d, atol=1e-8, rtol=1e-5)
    finite_hessian = (solver.objective(x+eps*d)[1]-solver.objective(x-eps*d)[1])/(2*eps)
    np.testing.assert_allclose(solver.hessp(x, d), finite_hessian, atol=1e-7, rtol=1e-5)
    e = rng.normal(size=len(x))
    np.testing.assert_allclose(e @ solver.hessp(x, d), d @ solver.hessp(x, e), atol=1e-10)


def test_gradient_convergence_and_native_prediction_formula():
    p, selected, factors = problem()
    config = dict(rank=2, history_dim=3, ridge=.01, optimizer='varpro_bfgs', max_iter=1000,
                  tol=1e-6, warmup_iter=5, n_starts=2, support_max_iter=2)
    model = CanonicalRec(config)
    model.build(p.a, p.f[:, selected], {})
    statistics = model.training_statistics_
    assert statistics['converged']
    assert statistics['stop_reason'] == 'gradient_tolerance'
    assert statistics['scaled_gradient_inf'] <= config['tol']
    assert statistics['eliminated_gradient_inf'] <= config['tol']
    assert statistics['all_starts_converged']
    expected = (p.f[:, selected] @ model.feature_factors_) @ model.user_factors_.T
    np.testing.assert_allclose(model.predict(p.f[:, selected], {}), expected)


def test_iteration_limit_is_not_convergence():
    p, _, _ = problem()
    p.fit(rank=2, size=4, ridge=.01, optimizer='varpro_bfgs', max_iter=1,
          tol=1e-14, warmup_iter=0, n_starts=1, support_max_iter=0)
    assert not p.diagnostics_['converged']
    assert p.diagnostics_['stop_reason'] == 'max_iter'
    assert p.diagnostics_['scaled_gradient_inf'] > 1e-14


def test_group_budget_and_each_subproblem_descent():
    p, _, _ = problem()
    p.fit(rank=2, size=4, ridge=.01, optimizer='varpro_bfgs', max_iter=1000,
          warmup_iter=5, n_starts=2, support_max_iter=2)
    assert len(p.selected_) == 4
    outside = np.setdiff1d(np.arange(p.n_features), p.selected_)
    assert not p.left_[:, outside].any()
    assert not p.right_[:, outside].any()
    history = p.diagnostics_['history']
    for key in {(row['restart'], row['fit_id']) for row in history}:
        values = [row['train_objective'] for row in history if (row['restart'], row['fit_id']) == key]
        assert np.all(np.diff(values) <= 1e-12)


def test_positive_regularization_required():
    p, _, _ = problem()
    with pytest.raises(ValueError, match='positive ridge'):
        p.fit(optimizer='varpro_bfgs', ridge=0)


def test_proposals_are_distinct_and_preserve_budget_and_original_factors():
    p, selected, factors = problem()
    before = [value.copy() for value in factors]
    proposals = support_proposals(p, factors, selected, .01, .5, 6)
    assert len(proposals) == len({tuple(row['selected']) for row in proposals}) == 6
    removed, added = set(), set()
    for row in proposals:
        assert len(row['selected']) == len(selected)
        assert row['swaps'] == len(np.setdiff1d(row['selected'], selected))
        removed.update(np.setdiff1d(selected, row['selected']))
        added.update(np.setdiff1d(row['selected'], selected))
        outside = np.setdiff1d(np.arange(p.n_features), row['selected'])
        assert not row['initial'][1][:, outside].any()
        assert not row['initial'][2][:, outside].any()
    assert len(removed) > 1 and len(added) > 1
    for actual, expected in zip(factors, before):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('screening_steps', [0, 3])
def test_refitting_can_accept_replacement_rejected_by_the_previous_exchange(screening_steps):
    p, _, _ = problem(1)
    options = dict(rank=2, size=4, ridge=.01, optimizer='varpro_bfgs', max_iter=1000,
                   warmup_iter=5, n_starts=1, cg_max_iter=100)
    p.fit(**options, support_max_iter=0)
    value, support = p.diagnostics_['train_objective'], p.selected_.copy()
    previous = p._exchange(p.c_, p.left_, p.right_, p.selected_, .01, .05, 100, 1e-4)
    assert previous[6] == 0
    if screening_steps == 0:
        screened, _ = screen_supports(p, (p.c_, p.left_, p.right_), p.selected_, .01, .05, 6, 0, 100, 1e-4)
        assert all(row['value'] > value for row in screened)
    p.fit(**options, support_max_iter=1, support_warmup_iter=screening_steps)
    stats = p.diagnostics_
    assert stats['converged']
    assert stats['train_objective'] < value-1e-6
    assert not np.array_equal(p.selected_, support)
    assert stats['total_swaps'] > 0
    assert stats['screened_supports'] == 6
    assert stats['refitted_supports'] == 2
    assert stats['smooth_fits'] == 3
    assert stats['support_warmup_iterations'] == 6*screening_steps
    accepted = [row for row in stats['history'] if row['accepted_swaps']]
    assert len(accepted) == 1
    assert accepted[0]['support_accepted']
    assert accepted[0]['scaled_gradient_inf'] <= stats['gradient_tolerance']


def test_failed_refits_keep_the_converged_support_and_do_not_claim_search_completion(monkeypatch):
    p, _, _ = problem(1)
    options = dict(rank=2, size=4, ridge=.01, optimizer='varpro_bfgs', max_iter=1000,
                   warmup_iter=5, n_starts=1, cg_max_iter=100)
    p.fit(**options, support_max_iter=0)
    value, support = p.diagnostics_['train_objective'], p.selected_.copy()
    original, calls = VariableProjection.solve, []

    def fail_proposals(self, *args):
        factors, stats = original(self, *args)
        if calls:
            stats.update(converged=False, stop_reason='optimizer_stalled')
        calls.append(1)
        return factors, stats

    monkeypatch.setattr(VariableProjection, 'solve', fail_proposals)
    p.fit(**options, support_max_iter=1)
    stats = p.diagnostics_
    np.testing.assert_array_equal(p.selected_, support)
    assert stats['train_objective'] == pytest.approx(value, abs=1e-12)
    assert stats['converged']
    assert stats['total_swaps'] == 0
    assert stats['failed_support_refits'] == stats['refitted_supports'] == 2
    assert stats['support_stop_reason'] == 'proposal_fit_failed'
    assert not stats['support_search_complete']
    assert not any(row['support_accepted'] for row in stats['history'] if row['fit_id'] > 0)


def test_previous_bfgs_support_cache_is_not_used(tmp_path):
    p, _, _ = problem()
    data = {'train': p.a, 'features': p.f, 'data_description': {}}
    config = dict(percentage_fs=.5, cp_rank_fs=2, history_dim_fs=3, optimizer_fs='varpro_bfgs',
                  ridge_fs=.01, max_iter_fs=1000, warmup_iter_fs=5, n_starts_fs=1, support_max_iter_fs=1)
    cache = SelectionCache('disk', str(tmp_path))
    cache.get_or_compute_result('canonical_bfgs', config, data,
                                lambda: (np.array([0]), {'algorithm': 'old', 'selection_seconds': 1.25}),
                                diagnostics_version=['selection_seconds', 4])
    selected, stats = select_features(CanonicalSelector, 'canonical_bfgs', config, data, cache, True)
    assert len(selected) == 4
    assert 'screened_supports' in stats
    assert cache.misses == 2


def test_unchanged_als_can_reuse_the_previous_cache(tmp_path, monkeypatch):
    p, _, _ = problem()
    data = {'train': p.a, 'features': p.f, 'data_description': {}}
    config = dict(percentage_fs=.5, optimizer_fs='als_pursuit')
    cache = SelectionCache('disk', str(tmp_path))
    expected = np.array([0, 2, 4, 7])
    cache.get_or_compute_result('canonical', config, data,
                                lambda: (expected, {'algorithm': 'canonical_als_pursuit', 'selection_seconds': 1.25}),
                                diagnostics_version=['selection_seconds', 4])

    def no_fit(*args, **kwargs):
        raise AssertionError('Unchanged ALS must use the existing feature selection cache')

    monkeypatch.setattr(CanonicalProblem, 'fit', no_fit)
    selected, stats = select_features(CanonicalSelector, 'canonical', config, data, cache, True)
    np.testing.assert_array_equal(selected, expected)
    assert stats['algorithm'] == 'canonical_als_pursuit'
    assert stats['selection_seconds'] == 1.25
    assert cache.misses == cache.hits == 1
