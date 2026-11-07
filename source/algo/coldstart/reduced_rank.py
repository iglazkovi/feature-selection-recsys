import numpy as np
from scipy import sparse

from source.selection.mrbess import MrBeSSSelector, _fit_projected_regression

from .base import BaseRecommender


class RegressionProblem:
    def __init__(self, interactions, features, rcond=1e-10):
        x = sparse.csr_matrix(features, dtype=np.float64, copy=True)
        self.y = sparse.csr_matrix(interactions, dtype=np.float64).T.tocsr()
        x.sum_duplicates()
        self.y.sum_duplicates()
        self.n_items, self.n_features = x.shape
        self.n_users = self.y.shape[1]
        self.rcond = rcond
        self.baseline_sse = float(self.y.multiply(self.y).sum())
        self.rank_limit = min(self.n_items, self.n_features, self.n_users)
        norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=0)).ravel())
        self.scale = np.divide(np.sqrt(self.n_items), norms, out=np.zeros_like(norms), where=norms > 0)
        self.x = x.multiply(self.scale).tocsr()
        self.values = self.vectors = None
        if self.rank_limit and np.any(self.x.data) and self.baseline_sse:
            gram = (self.x.T @ self.x).toarray()
            self.values, self.vectors = np.linalg.eigh((gram + gram.T) / 2)

    def fit(self, rank, ridge, seed):
        if self.values is None:
            return (np.empty((self.n_features, 0)), np.empty((self.n_users, 0)), np.empty(0), np.empty(0))
        if ridge == 0:
            keep = self.values > self.rcond * max(self.values[-1], 0)
            w = self.vectors[:, keep] / np.sqrt(self.values[keep])
        else:
            shifted = np.maximum(self.values, 0) + self.n_items * ridge
            w = self.vectors / np.sqrt(shifted)
        b, v, residual, _ = _fit_projected_regression(
            self.x, self.y, w, min(rank, self.rank_limit), seed,
            response_basis=np.empty((self.n_users, 0)),
        )
        fitted = self.x @ b
        gains = np.sum(np.square(fitted) + 2 * fitted * residual, axis=0)
        coefficient_norms = np.square(b).sum(axis=0)
        return self.scale[:, None] * b, v, gains, coefficient_norms


class ReducedRankRec(BaseRecommender):
    add_empty_feature = False
    selector_rank_parameter = 'rank_fs'
    selector_parameter_links = {'rank': 'rank_fs', 'seed': 'seed_fs', 'rcond': 'rcond_fs'}

    def __init__(self, config):
        super().__init__(config)
        self.rank = MrBeSSSelector._positive_int(config.get('rank', 10), 'rank')
        self.seed = MrBeSSSelector._nonnegative_int(config.get('seed', 2024), 'seed')
        self.rcond = float(config.get('rcond', 1e-10))
        self.ridge = float(config.get('ridge', 0.0))
        if not np.isfinite(self.ridge) or self.ridge < 0:
            raise ValueError('ridge must be finite and nonnegative.')
        self.noniterative = True

    def build(self, interactions, features, data_description):
        problem = RegressionProblem(interactions, features, self.rcond)
        self._use_fit(problem, problem.fit(self.rank, self.ridge, self.seed))

    def _use_fit(self, problem, fit):
        left, right, gains, coefficient_norms = fit
        self.n_features_, self.n_users_ = problem.n_features, problem.n_users
        self.feature_factors_, self.user_factors_ = left[:, :self.rank], right[:, :self.rank]
        train_sse = max(problem.baseline_sse - float(gains[:self.rank].sum()), 0.0)
        penalty = self.ridge * float(coefficient_norms[:self.rank].sum()) / 2
        self.training_statistics_ = {
            'train_all_users_sse': train_sse,
            'train_all_users_baseline_sse': problem.baseline_sse,
            'regularized_train_objective': train_sse / (2 * problem.n_items) + penalty if problem.n_items else None,
        }

    @classmethod
    def fit_ranks(cls, problem, config, ranks):
        models = [cls({**config, 'rank': rank}) for rank in ranks]
        if not models:
            return []
        fit = problem.fit(max(model.rank for model in models), models[0].ridge, models[0].seed)
        for model in models:
            model._use_fit(problem, fit)
        return models

    def predict(self, features, data_description):
        return self.predict_for_users(features)

    def predict_for_users(self, features, users=None):
        x = sparse.csr_matrix(features, dtype=np.float64)
        right = self.user_factors_ if users is None else self.user_factors_[users]
        return np.asarray((x @ self.feature_factors_) @ right.T)
