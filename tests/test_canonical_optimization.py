import numpy as np
import pytest
from scipy import sparse

from source.algo.coldstart.canonical import CanonicalRec
from source.selection.canonical import CanonicalProblem
from source.selection.canonical_optimization import VariableProjection


def problem():
    rng = np.random.default_rng(37)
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
