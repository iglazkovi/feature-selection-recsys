from numbers import Integral
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg
from sklearn.utils.extmath import randomized_svd

from source.selection.base import BaseFeatureSelector


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def project_groups(left, right, size):
    importance = np.square(left).sum(axis=0) + np.square(right).sum(axis=0)
    selected = np.argsort(-importance, kind='stable')[:size]
    l_projected, r_projected = np.zeros_like(left), np.zeros_like(right)
    l_projected[:, selected], r_projected[:, selected] = left[:, selected], right[:, selected]
    return l_projected, r_projected, selected


def balance_factors(c, left, right):
    norms = np.vstack([np.linalg.norm(c, axis=0), np.linalg.norm(left, axis=1),
                       np.linalg.norm(right, axis=1)])
    active = (norms > 0).all(axis=0)
    target = np.zeros(c.shape[1])
    target[active] = np.exp(np.log(norms[:, active]).mean(axis=0))
    scales = np.divide(target[None, :], norms, out=np.zeros_like(norms), where=norms > 0)
    return c * scales[0], left * scales[1, :, None], right * scales[2, :, None]


class CanonicalProblem:
    def __init__(self, interactions, features, history_dim=20, seed=2024,
                 target_interactions=None, target_features=None):
        a = sparse.csr_matrix(interactions, dtype=np.float64, copy=True)
        self.f = sparse.csr_matrix(features, dtype=np.float64, copy=True)
        for matrix in (a, self.f):
            matrix.sum_duplicates()
            matrix.eliminate_zeros()
        self.n_users, self.n_items = a.shape
        self.n_features = self.f.shape[1]
        self.users = np.flatnonzero(np.diff(a.indptr))
        self.a = a[self.users]
        if target_interactions is None:
            self.target_a, self.target_f = self.a, self.f
        else:
            self.target_a = sparse.csr_matrix(target_interactions, dtype=np.float64, copy=True)[self.users]
            self.target_f = sparse.csr_matrix(target_features, dtype=np.float64, copy=True)
            for matrix in (self.target_a, self.target_f):
                matrix.sum_duplicates()
                matrix.eliminate_zeros()
        self.baseline_sse = float(self.target_a.multiply(self.target_a).sum())
        self.normalizer = max(self.baseline_sse, 1.)
        dim = min(history_dim, *self.a.shape)
        self.g = np.empty((len(self.users), 0))
        if dim and self.baseline_sse and self.n_features and self.f.nnz:
            u, singular, _ = randomized_svd(self.a, n_components=dim, n_iter=4, random_state=seed)
            self.g = u * singular

    def components(self, c, left, right):
        z = self.g @ c
        t = self.a @ (self.f @ left.T)
        v = self.target_f @ right.T
        return z, t, v

    def loss(self, c, left, right, ridge, components=None, gradient=False):
        z, t, v = self.components(c, left, right) if components is None else components
        q = z * t
        av = self.target_a @ v
        sse = self.baseline_sse - 2 * np.sum(q * av) + np.sum((q.T @ q) * (v.T @ v))
        penalty = .5 * ridge * (np.square(c).sum() + np.square(left).sum() + np.square(right).sum())
        objective = .5 * max(float(sse), 0.) / self.normalizer + penalty
        if not gradient:
            return float(objective), max(float(sse), 0.)
        dq = (q @ (v.T @ v) - av) / self.normalizer
        dv = (v @ (q.T @ q) - self.target_a.T @ q) / self.normalizer
        dc = self.g.T @ (dq * t) + ridge * c
        dl = (self.f.T @ (self.a.T @ (dq * z))).T + ridge * left
        dr = (self.target_f.T @ dv).T + ridge * right
        return float(objective), max(float(sse), 0.), (dc, dl, dr)

    def _fit_projected(self, rank=10, size=None, ridge=.0001, max_iter=100, tol=1e-6, seed=2024):
        size = self.n_features if size is None else size
        rng = np.random.default_rng(seed)
        c = np.zeros((self.g.shape[1], rank))
        left = np.zeros((rank, self.n_features))
        right = np.zeros_like(left)
        selected = np.arange(size, dtype=np.intp)
        history = []
        reason, converged = 'max_iter', False
        if not size or not self.g.shape[1] or not self.f.nnz:
            reason, converged = 'degenerate_training_data', True
        else:
            c = rng.normal(size=c.shape) / np.maximum(np.linalg.norm(self.g, axis=0)[:, None], 1e-12)
            left = rng.normal(size=left.shape)
            right = rng.normal(size=right.shape)
            inactive = np.asarray(self.f.getnnz(axis=0)).ravel() == 0
            left[:, inactive] = right[:, inactive] = 0
            t = self.a @ (self.f @ left.T)
            v = self.target_f @ right.T
            t_scale = np.sqrt(np.mean(np.square(t), axis=0))
            v_scale = np.sqrt(np.mean(np.square(v), axis=0))
            left /= np.where(t_scale > 0, t_scale, 1)[:, None]
            right /= np.where(v_scale > 0, v_scale, 1)[:, None]
            left, right, selected = project_groups(left, right, size)
            z, t, v = self.components(c, left, right)
            prediction_norm = np.sqrt(max(float(np.sum(((z*t).T @ (z*t)) * (v.T @ v))), 0.))
            if prediction_norm > 0:
                c *= np.sqrt(self.normalizer) / prediction_norm
            c, left, right = balance_factors(c, left, right)

        value, sse = self.loss(c, left, right, ridge)
        history.append(self._row(0, value, sse, None, None, 0))
        step_c = step_lr = None
        quiet = 0
        if reason == 'max_iter':
            for iteration in range(1, max_iter + 1):
                previous_value, previous_sse = value, sse
                old = (c, left, right)
                _, _, (dc, _, _) = self.loss(c, left, right, ridge, gradient=True)
                if step_c is None:
                    step_c = max(np.linalg.norm(c), 1e-3) / max(np.linalg.norm(dc), 1e-12)
                z, t, v = self.components(c, left, right)
                accepted_c = False
                for _ in range(40):
                    candidate = c - step_c * dc
                    new_value, new_sse = self.loss(candidate, left, right, ridge,
                                                  (self.g @ candidate, t, v))
                    change = float(np.square(candidate - c).sum())
                    if np.isfinite(new_value) and new_value <= value - 1e-4 * change / step_c:
                        c, value, sse = candidate, new_value, new_sse
                        accepted_c = True
                        break
                    step_c *= .5
                _, _, (_, dl, dr) = self.loss(c, left, right, ridge, gradient=True)
                if step_lr is None:
                    step_lr = max(np.hypot(np.linalg.norm(left), np.linalg.norm(right)), 1e-3) / max(np.hypot(np.linalg.norm(dl), np.linalg.norm(dr)), 1e-12)
                accepted_lr = False
                old_selected = selected
                for _ in range(40):
                    l_new, r_new, support = project_groups(left - step_lr * dl, right - step_lr * dr, size)
                    new_value, new_sse = self.loss(c, l_new, r_new, ridge)
                    change = float(np.square(l_new - left).sum() + np.square(r_new - right).sum())
                    if np.isfinite(new_value) and new_value <= value - 1e-4 * change / step_lr:
                        left, right, selected = l_new, r_new, support
                        value, sse = new_value, new_sse
                        accepted_lr = True
                        break
                    step_lr *= .5
                if accepted_c or accepted_lr:
                    c, left, right = balance_factors(c, left, right)
                    value, sse = self.loss(c, left, right, ridge)
                coefficient_change = np.sqrt(sum(np.square(new - prev).sum() for new, prev in zip((c, left, right), old)))
                swaps = len(np.setdiff1d(selected, old_selected))
                history.append(self._row(iteration, value, sse, previous_sse - sse, coefficient_change, swaps))
                if not accepted_c and not accepted_lr:
                    reason = 'line_search_stalled'
                    break
                quiet = quiet + 1 if previous_value - value <= tol * max(abs(previous_value), 1e-12) else 0
                if quiet >= 5:
                    reason, converged = 'objective_tolerance', True
                    break
                step_c *= 1.2
                step_lr *= 1.2
        self.c_, self.left_, self.right_ = c, left, right
        z, t, _ = self.components(c, left, right)
        self.user_factors_ = z * t
        self.selected_ = np.sort(selected)
        self.diagnostics_ = {
            'algorithm': 'canonical_projected_gradient', 'stop_reason': reason,
            'converged': converged, 'n_iter': len(history) - 1, 'requested_rank': rank,
            'effective_history_dim': self.g.shape[1], 'n_selected': size,
            'n_active_groups': int(np.count_nonzero(np.square(left).sum(axis=0) + np.square(right).sum(axis=0))),
            'n_users': self.n_users, 'n_train_items': self.n_items, 'n_features': self.n_features,
            'baseline_sse': self.baseline_sse, 'initial_sse': history[0]['train_sse'],
            'train_sse': sse, 'relative_train_sse': sse / self.baseline_sse if self.baseline_sse else None,
            'train_objective': value, 'ridge': ridge, 'history': history,
        }
        return self

    def _initial_support(self, size, initialization, restart, rng):
        frequency = np.asarray(self.f.getnnz(axis=0)).ravel()
        popularity = np.asarray(self.f.T @ np.asarray(self.a.sum(axis=0)).ravel()).ravel()
        scores = {'frequent': frequency, 'popular': popularity}
        if initialization == 'random':
            return np.sort(rng.permutation(self.n_features)[:size])
        mode = initialization if restart != 1 else ('popular' if initialization == 'frequent' else 'frequent')
        selected = np.argsort(-scores[mode], kind='stable')[:size]
        if restart >= 2 and size < self.n_features:
            count = min(max(1, size // 5), self.n_features - size)
            retained = rng.permutation(selected)[:size-count]
            outside = np.setdiff1d(np.arange(self.n_features), selected)
            selected = np.concatenate([retained, rng.choice(outside, count, replace=False)])
        return np.sort(selected)

    def _initialize(self, rank, selected, rng, cg_max_iter, cg_tol):
        c = np.zeros((self.g.shape[1], rank))
        order = np.concatenate([[0], rng.permutation(np.arange(1, self.g.shape[1]))])
        coordinates = np.resize(order, rank)
        c[coordinates, np.arange(rank)] = 1.
        g_scale = np.sqrt(np.mean(np.square(self.g), axis=0))
        c /= np.maximum(g_scale[:, None], 1e-12)
        left = np.zeros((rank, self.n_features))
        left[:, selected] = rng.uniform(.8, 1.2, (rank, len(selected)))
        t = self.a @ (self.f @ left.T)
        scale = np.sqrt(np.mean(np.square(t), axis=0))
        left /= np.where(scale > 0, scale, 1)[:, None]
        right = np.zeros_like(left)
        right = self._solve_block('right', c, left, right, selected, 0., cg_max_iter, cg_tol)[0]
        return balance_factors(c, left, right)

    def _solve_block(self, block, c, left, right, selected, ridge, cg_max_iter, cg_tol):
        f = (self.target_f if block == 'right' else self.f)[:, selected].tocsr()
        z, t, v = self.components(c, left, right)
        q = z * t
        normalizer = self.normalizer
        gram_v, gram_q = v.T @ v, q.T @ q
        if block == 'c':
            current = c
            rhs = self.g.T @ ((self.target_a @ v) * t) / normalizer
            def forward(x):
                return self.g.T @ (((self.g @ x * t) @ gram_v) * t) / normalizer + ridge * x
            diagonal = (np.square(self.g).T @ np.square(t)) * np.diag(gram_v)[None, :] / normalizer + ridge
        elif block == 'left':
            current = left[:, selected]
            rhs = (f.T @ (self.a.T @ ((self.target_a @ v) * z))).T / normalizer
            def forward(x):
                hx = self.a @ (f @ x.T)
                return (f.T @ (self.a.T @ (((hx * z) @ gram_v) * z))).T / normalizer + ridge * x
            diagonal = self._left_diagonal(f, z, gram_v, ridge)
        else:
            current = right[:, selected]
            rhs = (f.T @ (self.target_a.T @ q)).T / normalizer
            def forward(x):
                return (f.T @ ((f @ x.T) @ gram_q)).T / normalizer + ridge * x
            diagonal = np.diag(gram_q)[:, None] * np.asarray(f.multiply(f).sum(axis=0)).ravel()[None, :] / normalizer + ridge
        shape = current.shape
        direct = None
        if block == 'c' and current.size <= 256:
            gram = np.zeros((current.size, current.size))
            for start in range(0, self.a.shape[0], 2048):
                stop = start + 2048
                design = (self.g[start:stop, :, None] * t[start:stop, None, :]).reshape(-1, current.size)
                gram += design.T @ design
            gram *= np.tile(gram_v, (self.g.shape[1], self.g.shape[1])) / normalizer
            gram.flat[::current.size + 1] += ridge
            scale = np.sqrt(np.maximum(np.diag(gram), 1e-12))
            scaled = gram / scale[:, None] / scale[None, :]
            direct = np.linalg.lstsq(scaled, rhs.ravel() / scale, rcond=1e-12)[0]
            direct = (direct / scale).reshape(shape)
        elif block == 'right' and len(selected) <= 256:
            feature_values, feature_vectors = np.linalg.eigh((f.T @ f).toarray())
            user_values, user_vectors = np.linalg.eigh(gram_q)
            eigenvalues = np.maximum(feature_values, 0)[:, None] * np.maximum(user_values, 0)[None, :] / normalizer + ridge
            projected = feature_vectors.T @ rhs.T @ user_vectors
            cutoff = np.finfo(float).eps * current.size * eigenvalues.max(initial=0)
            coefficients = np.divide(projected, eigenvalues, out=np.zeros_like(projected), where=eigenvalues > cutoff)
            direct = (feature_vectors @ coefficients @ user_vectors.T).T
        if direct is not None and np.linalg.norm(forward(direct) - rhs) <= cg_tol * np.linalg.norm(rhs):
            if block == 'c':
                return direct, 0
            result = np.zeros_like(left)
            result[:, selected] = direct
            return result, 0
        operator = LinearOperator((current.size, current.size), matvec=lambda x: forward(x.reshape(shape)).ravel(), dtype=np.float64)
        diagonal = np.maximum(diagonal.ravel(), 1e-12)
        preconditioner = LinearOperator(operator.shape, matvec=lambda x: x / diagonal, dtype=np.float64)
        solution, info = cg(operator, rhs.ravel(), x0=current.ravel(), M=preconditioner,
                            rtol=cg_tol, atol=0., maxiter=cg_max_iter)
        if block == 'c':
            return solution.reshape(shape), info
        result = np.zeros_like(left)
        result[:, selected] = solution.reshape(shape)
        return result, info

    def _left_diagonal(self, features, z, gram_v, ridge):
        diagonal = np.zeros((z.shape[1], features.shape[1]))
        for start in range(0, self.a.shape[0], 2048):
            stop = start + 2048
            history = self.a[start:stop] @ features
            diagonal += (history.multiply(history).T @ np.square(z[start:stop])).T
        return diagonal * np.diag(gram_v)[:, None] / self.normalizer + ridge

    def _sweep(self, c, left, right, selected, ridge, cg_max_iter, cg_tol):
        value, sse = self.loss(c, left, right, ridge)
        truncated = 0
        for block in ('right', 'c', 'left'):
            candidate, info = self._solve_block(block, c, left, right, selected, ridge, cg_max_iter, cg_tol)
            truncated += int(info > 0)
            if not np.isfinite(candidate).all() or info < 0:
                continue
            proposed = {'c': (candidate, left, right), 'left': (c, candidate, right),
                        'right': (c, left, candidate)}[block]
            new_value, new_sse = self.loss(*proposed, ridge)
            if new_value <= value:
                c, left, right = balance_factors(*proposed)
                value, sse = self.loss(c, left, right, ridge)
        return c, left, right, value, sse, truncated

    def _exchange(self, c, left, right, selected, ridge, swap_fraction, cg_max_iter, cg_tol):
        value, sse = self.loss(c, left, right, ridge)
        outside = np.setdiff1d(np.arange(self.n_features), selected)
        if not len(outside):
            return c, left, right, selected, value, sse, 0, 0
        _, _, (_, dl, dr) = self.loss(c, left, right, ridge, gradient=True)
        scores = np.square(dl).sum(axis=0) + np.square(dr).sum(axis=0)
        entrants = outside[np.argsort(-scores[outside], kind='stable')]
        importance = np.square(left).sum(axis=0) + np.square(right).sum(axis=0)
        leavers = selected[np.argsort(importance[selected], kind='stable')]
        count = min(max(1, int(np.ceil(len(selected) * swap_fraction))), len(outside), len(selected))
        truncated = 0
        for size in dict.fromkeys([count, 1]):
            support = np.sort(np.concatenate([np.setdiff1d(selected, leavers[:size]), entrants[:size]]))
            l_new, r_new = np.zeros_like(left), np.zeros_like(right)
            l_new[:, support], r_new[:, support] = left[:, support], right[:, support]
            for factor, gradient, previous in ((l_new, dl, left), (r_new, dr, right)):
                direction = -gradient[:, entrants[:size]]
                norms = np.linalg.norm(direction, axis=0)
                fallback = np.ones_like(direction) / np.sqrt(direction.shape[0])
                direction = np.divide(direction, norms[None, :], out=fallback, where=norms[None, :] > 0)
                amplitude = max(float(np.median(np.linalg.norm(previous[:, selected], axis=0))), 1e-6)
                factor[:, entrants[:size]] = amplitude * direction
            candidate = self._sweep(c.copy(), l_new, r_new, support, ridge, cg_max_iter, cg_tol)
            truncated += candidate[-1]
            if candidate[3] < value - 1e-12 * max(abs(value), 1.):
                return *candidate[:3], support, candidate[3], candidate[4], size, truncated
        return c, left, right, selected, value, sse, 0, truncated

    def fit(self, rank=10, size=None, ridge=.0001, max_iter=20, tol=1e-6, seed=2024,
            optimizer='als_pursuit', n_starts=3, initialization='frequent',
            exchange_every=3, swap_fraction=.05, cg_max_iter=20, cg_tol=1e-4,
            warmup_iter=20, support_max_iter=6, support_candidates=6, support_refits=2, support_warmup_iter=3):
        if optimizer not in {'als_pursuit', 'projected_gradient', 'varpro_bfgs'}:
            raise ValueError('Unknown canonical optimizer.')
        if optimizer == 'varpro_bfgs' and not (np.isfinite(ridge) and ridge > 0):
            raise ValueError('varpro_bfgs requires a finite positive ridge.')
        _integer(max_iter, 'max_iter')
        _integer(n_starts, 'n_starts')
        if optimizer == 'projected_gradient':
            return self._fit_projected(rank, size, ridge, max_iter, tol, seed)
        size = self.n_features if size is None else size
        if not size or not self.g.shape[1] or not self.f.nnz:
            result = self._fit_projected(rank, size, ridge, max_iter, tol, seed)
            self.diagnostics_.update(optimizer=optimizer, n_starts=0, best_restart=0, total_swaps=0)
            return result
        if optimizer == 'varpro_bfgs':
            _integer(support_candidates, 'support_candidates')
            _integer(support_refits, 'support_refits')
            _integer(support_warmup_iter, 'support_warmup_iter', 0)
            from source.selection.canonical_optimization import fit_varpro
            return fit_varpro(self, rank, size, ridge, max_iter, tol, seed, n_starts, initialization,
                              swap_fraction, cg_max_iter, cg_tol, warmup_iter, support_max_iter,
                              support_candidates, support_refits, support_warmup_iter)
        best, all_history, total_swaps, cg_truncations = None, [], 0, 0
        for restart in range(n_starts):
            rng = np.random.default_rng(np.random.SeedSequence([seed, restart]))
            selected = self._initial_support(size, initialization, restart, rng)
            initial_support = selected.copy()
            c, left, right = self._initialize(rank, selected, rng, cg_max_iter, cg_tol)
            value, sse = self.loss(c, left, right, ridge)
            initial_sse = sse
            row = {**self._row(0, value, sse, None, None, 0), 'restart': restart, 'accepted_swaps': 0}
            history, quiet, swaps_for_start = [row], 0, 0
            converged, reason = False, 'max_iter'
            for iteration in range(1, max_iter + 1):
                old = (c, left, right)
                old_value, old_sse = value, sse
                c, left, right, value, sse, truncated = self._sweep(c, left, right, selected, ridge, cg_max_iter, cg_tol)
                cg_truncations += truncated
                swapped = 0
                checked = iteration % exchange_every == 0 and size < self.n_features
                if checked:
                    c, left, right, selected, value, sse, swapped, truncated = self._exchange(
                        c, left, right, selected, ridge, swap_fraction, cg_max_iter, cg_tol)
                    cg_truncations += truncated
                swaps_for_start += swapped
                change = np.sqrt(sum(np.square(new - prev).sum() for new, prev in zip((c, left, right), old)))
                history.append({**self._row(iteration, value, sse, old_sse - sse, change, swapped),
                                'restart': restart, 'accepted_swaps': swapped})
                quiet = quiet + 1 if old_value - value <= tol * max(abs(old_value), 1e-12) else 0
                if quiet >= 3 and (checked or size == self.n_features):
                    converged, reason = True, 'objective_tolerance'
                    break
            total_swaps += swaps_for_start
            all_history.extend(history)
            if best is None or value < best['value']:
                best = dict(value=value, sse=sse, c=c, left=left, right=right, selected=selected,
                            initial_sse=initial_sse, restart=restart, n_iter=iteration,
                            converged=converged, reason=reason, swaps=swaps_for_start,
                            support_changes=len(np.setdiff1d(selected, initial_support)))
        self.c_, self.left_, self.right_ = best['c'], best['left'], best['right']
        z, t, _ = self.components(self.c_, self.left_, self.right_)
        self.user_factors_, self.selected_ = z * t, best['selected']
        self.diagnostics_ = {
            'algorithm': 'canonical_als_pursuit', 'optimizer': optimizer,
            'initialization': initialization, 'stop_reason': best['reason'], 'converged': best['converged'],
            'n_iter': best['n_iter'], 'total_iterations': len(all_history) - n_starts,
            'n_starts': n_starts, 'best_restart': best['restart'], 'total_swaps': total_swaps,
            'best_restart_swaps': best['swaps'], 'support_changes': best['support_changes'],
            'cg_truncations': cg_truncations, 'requested_rank': rank,
            'effective_history_dim': self.g.shape[1], 'n_selected': size,
            'n_active_groups': int(np.count_nonzero(np.square(self.left_).sum(axis=0) + np.square(self.right_).sum(axis=0))),
            'n_users': self.n_users, 'n_train_items': self.n_items, 'n_features': self.n_features,
            'baseline_sse': self.baseline_sse, 'initial_sse': best['initial_sse'],
            'train_sse': best['sse'], 'relative_train_sse': best['sse'] / self.baseline_sse,
            'train_objective': best['value'], 'ridge': ridge, 'history': all_history,
        }
        return self

    def _row(self, iteration, objective, sse, decrease, change, swaps):
        return {'iteration': iteration, 'train_objective': objective, 'train_sse': sse,
                'relative_train_sse': sse / self.baseline_sse if self.baseline_sse else None,
                'sse_decrease': decrease, 'coefficient_change': change, 'proposed_swaps': swaps}


class CanonicalSelector(BaseFeatureSelector):
    diagnostics_version = 5

    @classmethod
    def cache_version(cls, config):
        return cls.diagnostics_version if config.get('optimizer_fs') == 'varpro_bfgs' else 4

    def __init__(self, config):
        super().__init__(config)
        self.rank = _integer(config.get('cp_rank_fs', 10), 'cp_rank_fs')
        self.history_dim = _integer(config.get('history_dim_fs', 20), 'history_dim_fs')
        self.max_iter = _integer(config.get('max_iter_fs', 20), 'max_iter_fs')
        self.seed = _integer(config.get('seed_fs', 2024), 'seed_fs', 0)
        self.ridge = float(config.get('ridge_fs', .0001))
        self.tol = float(config.get('tol_fs', 1e-6))
        self.optimizer = config.get('optimizer_fs', 'als_pursuit')
        self.initialization = config.get('initialization_fs', 'frequent')
        self.n_starts = _integer(config.get('n_starts_fs', 3), 'n_starts_fs')
        self.exchange_every = _integer(config.get('exchange_every_fs', 3), 'exchange_every_fs')
        self.cg_max_iter = _integer(config.get('cg_max_iter_fs', 20), 'cg_max_iter_fs')
        self.cg_tol = float(config.get('cg_tol_fs', 1e-4))
        self.swap_fraction = float(config.get('swap_fraction_fs', .05))
        self.warmup_iter = int(config.get('warmup_iter_fs', 20))
        self.support_max_iter = int(config.get('support_max_iter_fs', 6))
        self.support_candidates = int(config.get('support_candidates_fs', 6))
        self.support_refits = int(config.get('support_refits_fs', 2))
        self.support_warmup_iter = int(config.get('support_warmup_iter_fs', 3))
        self.parent_cache = None

    def bind_runtime(self, cache):
        self.parent_cache = cache
        return self

    def select_features(self, interactions, features, data_description):
        start = perf_counter()
        key = (id(interactions), id(features), self.history_dim, self.seed)
        if self.parent_cache is not None and getattr(self.parent_cache, '_canonical_stage', None) == key:
            problem = self.parent_cache._canonical_problem
        else:
            problem = CanonicalProblem(interactions, features, self.history_dim, self.seed)
            if self.parent_cache is not None:
                self.parent_cache._canonical_stage = key
                self.parent_cache._canonical_problem = problem
        size = 0 if self.percentage == 0 or not problem.n_features else self.budget(problem.n_features)
        problem.fit(self.rank, size, self.ridge, self.max_iter, self.tol, self.seed, **self.optimizer_options())
        self.diagnostics_ = {**problem.diagnostics_, 'compute_seconds': perf_counter() - start}
        selected = problem.selected_.copy()
        for name in ('c_', 'left_', 'right_', 'user_factors_', 'selected_', 'diagnostics_'):
            delattr(problem, name)
        return selected

    def get_diagnostics(self):
        return dict(self.diagnostics_)

    def optimizer_options(self):
        return dict(optimizer=self.optimizer, n_starts=self.n_starts, initialization=self.initialization,
                    exchange_every=self.exchange_every, swap_fraction=self.swap_fraction,
                    cg_max_iter=self.cg_max_iter, cg_tol=self.cg_tol,
                    warmup_iter=self.warmup_iter, support_max_iter=self.support_max_iter,
                    support_candidates=self.support_candidates, support_refits=self.support_refits,
                    support_warmup_iter=self.support_warmup_iter)
