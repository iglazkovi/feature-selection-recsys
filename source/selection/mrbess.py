import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, aslinearoperator, svds

from source.selection.base import BaseFeatureSelector


def _top_rows(scores, size):
    return np.argsort(-scores, kind='stable')[:size]


def _right_vectors(matrix, rank, seed):
    op = aslinearoperator(matrix)
    smaller = min(op.shape)
    rank = min(rank, smaller)
    if rank == 0:
        return np.empty((op.shape[1], 0))
    if smaller <= max(32, 2 * rank):
        if op.shape[0] <= op.shape[1]:
            transposed = op.rmatmat(np.eye(smaller))
            gram = op.matmat(transposed)
        else:
            projected = op.matmat(np.eye(smaller))
            gram = op.rmatmat(projected)
        values, vectors = np.linalg.eigh((gram + gram.T) / 2)
        order = np.argsort(-values, kind='stable')[:rank]
        values, vectors = values[order], vectors[:, order]
        cutoff = np.finfo(float).eps * max(op.shape) * max(values[0], 0)
        keep = values > cutoff
        values, vectors = values[keep], vectors[:, keep]
        if op.shape[0] <= op.shape[1]:
            return op.rmatmat(vectors) / np.sqrt(values)
        return vectors
    start = np.random.default_rng(seed).standard_normal(smaller)
    probe = op.rmatvec(start) if op.shape[0] <= op.shape[1] else op.matvec(start)
    if not np.any(probe):
        return np.empty((op.shape[1], 0))
    _, values, vt = svds(op, k=rank, v0=start, which='LM')
    order = np.argsort(-values, kind='stable')
    keep = values[order] > np.finfo(float).eps * max(op.shape) * values.max()
    return vt[order[keep]].T


def _fit_support(x, y, active, rank, seed, rcond, response_basis=None):
    xa = x[:, active]
    gram = (xa.T @ xa).toarray()
    values, vectors = np.linalg.eigh((gram + gram.T) / 2)
    keep = values > rcond * max(values[-1], 0)
    w = vectors[:, keep] / np.sqrt(values[keep])
    return _fit_projected_regression(xa, y, w, rank, seed, response_basis)


def _fit_projected_regression(xa, y, w, rank, seed, response_basis=None):
    projected = LinearOperator(
        (w.shape[1], y.shape[1]),
        matvec=lambda v: w.T @ (xa.T @ (y @ v)),
        rmatvec=lambda u: y.T @ (xa @ (w @ u)),
        matmat=lambda v: w.T @ (xa.T @ (y @ v)),
        rmatmat=lambda u: y.T @ (xa @ (w @ u)),
        dtype=np.float64,
    )
    v = _right_vectors(projected, rank, seed)
    if v.shape[1] < rank:
        if response_basis is None:
            response_basis = _right_vectors(y, rank, seed)
        remainder = response_basis - v @ (v.T @ response_basis)
        extra, singular, _ = np.linalg.svd(remainder, full_matrices=False)
        extra = extra[:, singular > 1e-10][:, :rank - v.shape[1]]
        v = np.column_stack([v, extra])
    yv = y @ v
    b = w @ (w.T @ (xa.T @ yv))
    residual = yv - xa @ b
    captured = float(np.square(yv).sum() - np.square(residual).sum())
    return b, v, residual, captured


class MrBeSSSelector(BaseFeatureSelector):
    diagnostics_version = 1

    def __init__(self, config):
        super().__init__(config)
        self.rank = self._positive_int(config.get('rank_fs', 10), 'rank_fs')
        self.max_iter = self._positive_int(config.get('max_iter_fs', 100), 'max_iter_fs')
        self.seed = self._nonnegative_int(config.get('seed_fs', 2024), 'seed_fs')
        self.tol = float(config.get('tol_fs', 1e-5))
        self.rcond = float(config.get('rcond_fs', 1e-10))

    @staticmethod
    def _nonnegative_int(value, name):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f'{name} must be a nonnegative integer.')
        return int(value)

    @classmethod
    def _positive_int(cls, value, name):
        value = cls._nonnegative_int(value, name)
        if value == 0:
            raise ValueError(f'{name} must be positive.')
        return value

    def get_diagnostics(self):
        n_items, n_users, n_features = self.fit_shape_
        return {
            'converged': self.converged_,
            'stop_reason': self.stop_reason_,
            'n_iter': self.n_iter_,
            'best_iteration': self.best_iteration_,
            'selected_support_is_last': self.selected_support_is_last_,
            'requested_rank': self.rank,
            'effective_rank': self.effective_rank_,
            'n_train_items': n_items,
            'n_users': n_users,
            'n_features': n_features,
            'n_selected': len(self.selected_),
            'baseline_sse': self.baseline_sse_,
            'initial_sse': self.history_[0]['train_sse'] if self.history_ else self.baseline_sse_,
            'train_sse': self.loss_,
            'last_sse': self.history_[-1]['train_sse'] if self.history_ else self.loss_,
            'relative_train_sse': self.loss_ / self.baseline_sse_ if self.baseline_sse_ else None,
            'train_objective': self.loss_ / (2 * n_items) if n_items else None,
            'history': self.history_,
        }

    def select_features(self, interactions, features, data_description):
        x = sparse.csr_matrix(features, dtype=np.float64, copy=True)
        y = sparse.csr_matrix(interactions, dtype=np.float64).T.tocsr()
        x.sum_duplicates()
        y.sum_duplicates()
        if x.shape[0] != y.shape[0]:
            raise ValueError('Feature rows must match interaction columns (items).')
        n_items, n_features = x.shape
        size = 0 if self.percentage == 0 else self.budget(n_features)
        self.n_iter_ = 0
        self.converged_ = True
        self.loss_ = float(y.multiply(y).sum())
        self.baseline_sse_ = self.loss_
        self.fit_shape_ = (n_items, y.shape[1], n_features)
        self.effective_rank_ = min(self.rank, size, n_items, y.shape[1])
        self.best_iteration_ = 0
        self.selected_support_is_last_ = True
        self.history_ = []
        if size == 0 or n_items == 0 or y.shape[1] == 0 or y.nnz == 0:
            self.stop_reason_ = (
                'empty_budget' if size == 0 else 'no_training_items' if n_items == 0
                else 'no_users' if y.shape[1] == 0 else 'no_signal'
            )
            self.selected_ = np.arange(size, dtype=np.intp)
            return self.selected_.copy()

        norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=0)).ravel())
        scale = np.divide(np.sqrt(n_items), norms, out=np.zeros_like(norms), where=norms > 0)
        x = x.multiply(scale).tocsr()
        rank = self.effective_rank_
        response_basis = _right_vectors(y, rank, self.seed)
        scores = np.square(x.T @ (y @ response_basis)).sum(axis=1)
        active = np.sort(_top_rows(scores, size))
        visited = set()
        best_captured = -np.inf
        previous = None
        self.converged_ = False
        self.stop_reason_ = 'max_iter'
        for iteration in range(self.max_iter):
            visited.add(tuple(active))
            b, v, residual, captured = _fit_support(
                x, y, active, rank, self.seed, self.rcond, response_basis,
            )
            self.n_iter_ = iteration + 1
            if captured > best_captured:
                best_captured = captured
                best_active, best_scores = active.copy(), np.square(b).sum(axis=1)
                self.best_iteration_ = self.n_iter_
            primal_dual = np.asarray(x.T @ residual) / n_items
            primal_dual[active] = b
            scores = np.square(primal_dual).sum(axis=1)
            proposal = np.sort(_top_rows(scores, size))
            coefficient_change = None
            if previous is not None:
                old_active, old_b, old_v = previous
                _, old_pos, new_pos = np.intersect1d(old_active, active, return_indices=True)
                cross = np.sum((old_b[old_pos].T @ b[new_pos]) * (old_v.T @ v))
                change_squared = max(float(np.square(old_b).sum() + np.square(b).sum() - 2 * cross), 0)
                coefficient_change = float(np.sqrt(change_squared))
            train_sse = max(self.baseline_sse_ - captured, 0.0)
            self.history_.append({
                'iteration': self.n_iter_,
                'train_sse': train_sse,
                'train_objective': train_sse / (2 * n_items),
                'relative_train_sse': train_sse / self.baseline_sse_ if self.baseline_sse_ else None,
                'sse_decrease': self.history_[-1]['train_sse'] - train_sse if self.history_ else None,
                'coefficient_change': coefficient_change,
                'proposed_swaps': int(size - len(np.intersect1d(active, proposal))),
            })
            if np.array_equal(proposal, active):
                self.converged_ = True
                self.stop_reason_ = 'support_stable'
                break
            if coefficient_change is not None and coefficient_change <= self.tol:
                self.converged_ = True
                self.stop_reason_ = 'coefficient_tolerance'
                break
            if tuple(proposal) in visited:
                self.stop_reason_ = 'support_cycle'
                break
            previous = (active, b, v)
            active = proposal
        self.selected_support_is_last_ = self.best_iteration_ == self.n_iter_
        if not self.converged_:
            warnings.warn(
                f'MrBeSS stopped: {self.stop_reason_} after {self.n_iter_} iterations; '
                f'returning the best fitted support from iteration {self.best_iteration_}.',
                RuntimeWarning, stacklevel=2,
            )
        self.loss_ = max(self.loss_ - best_captured, 0.0)
        self.selected_ = best_active[_top_rows(best_scores, size)].astype(np.intp)
        return self.selected_.copy()
