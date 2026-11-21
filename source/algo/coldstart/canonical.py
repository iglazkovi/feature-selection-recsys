import numpy as np
from scipy import sparse

from source.selection.canonical import CanonicalProblem, CanonicalSelector
from .base import BaseRecommender


class CanonicalRec(BaseRecommender):
    add_empty_feature = False
    selector_rank_parameter = 'cp_rank_fs'
    selector_parameter_links = {
        'rank': 'cp_rank_fs', 'history_dim': 'history_dim_fs', 'ridge': 'ridge_fs',
        'max_iter': 'max_iter_fs', 'tol': 'tol_fs', 'seed': 'seed_fs',
        'optimizer': 'optimizer_fs', 'n_starts': 'n_starts_fs', 'initialization': 'initialization_fs',
        'exchange_every': 'exchange_every_fs', 'swap_fraction': 'swap_fraction_fs',
        'cg_max_iter': 'cg_max_iter_fs', 'cg_tol': 'cg_tol_fs',
        'warmup_iter': 'warmup_iter_fs', 'support_max_iter': 'support_max_iter_fs',
        'support_candidates': 'support_candidates_fs', 'support_refits': 'support_refits_fs',
        'support_warmup_iter': 'support_warmup_iter_fs',
    }

    def __init__(self, config):
        super().__init__(config)
        self.parameters = CanonicalSelector({
            'cp_rank_fs': config.get('rank', 10), 'history_dim_fs': config.get('history_dim', 20),
            'ridge_fs': config.get('ridge', .0001), 'max_iter_fs': config.get('max_iter', 20),
            'tol_fs': config.get('tol', 1e-6), 'seed_fs': config.get('seed', 2024),
            **{f'{key}_fs': value for key, value in config.items() if key in {
                'optimizer', 'n_starts', 'initialization', 'exchange_every', 'swap_fraction', 'cg_max_iter', 'cg_tol',
                'warmup_iter', 'support_max_iter', 'support_candidates', 'support_refits', 'support_warmup_iter'}},
        })

    def build(self, interactions, features, data_description):
        p = self.parameters
        fit = CanonicalProblem(interactions, features, p.history_dim, p.seed)
        fit.fit(p.rank, ridge=p.ridge, max_iter=p.max_iter, tol=p.tol, seed=p.seed, **p.optimizer_options())
        self.feature_factors_ = fit.right_.T
        self.user_factors_ = fit.user_factors_
        self.users_ = fit.users
        self.n_users_, self.n_features_ = fit.n_users, fit.n_features
        self.training_statistics_ = fit.diagnostics_
        if p.optimizer == 'als_pursuit' and p.ridge > 0 and fit.g.size and fit.n_features and fit.baseline_sse:
            from source.selection.canonical_optimization import VariableProjection
            rng = np.random.default_rng(np.random.SeedSequence([p.seed, fit.diagnostics_['best_restart']]))
            initial = fit._initialize(p.rank, fit.selected_, rng, p.cg_max_iter, p.cg_tol)
            audit = VariableProjection(fit, fit.selected_, initial, p.ridge)
            gradients = fit.loss(fit.c_, fit.left_, fit.right_, p.ridge, gradient=True)[2]
            active = [gradients[0], gradients[1][:, fit.selected_], gradients[2][:, fit.selected_]]
            scaled = max(float(np.max(np.abs(g/s))) for g, s in zip(active, audit.scales))
            self.training_statistics_.update(gradient_inf=max(float(np.max(np.abs(g))) for g in active),
                                             scaled_gradient_inf=scaled, gradient_converged=scaled <= p.tol,
                                             gradient_tolerance=p.tol)

    def get_training_diagnostics(self):
        return {key: value for key, value in self.training_statistics_.items() if key != 'history'}

    def predict(self, features, data_description):
        return self.predict_for_users(features)

    def predict_for_users(self, features, users=None):
        f = sparse.csr_matrix(features, dtype=np.float64)
        if users is None:
            scores = np.zeros((f.shape[0], self.n_users_))
            scores[:, self.users_] = (f @ self.feature_factors_) @ self.user_factors_.T
            return scores
        indices = np.arange(self.n_users_)[users]
        factors = np.zeros((len(indices), self.user_factors_.shape[1]))
        positions = np.searchsorted(self.users_, indices)
        valid = positions < len(self.users_)
        valid[valid] &= self.users_[positions[valid]] == indices[valid]
        factors[valid] = self.user_factors_[positions[valid]]
        return (f @ self.feature_factors_) @ factors.T
