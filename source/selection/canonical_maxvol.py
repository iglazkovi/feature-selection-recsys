import json
from time import perf_counter

import numpy as np

from source.selection._vendor.teneva.maxvol import maxvol_rect
from source.selection.canonical import CanonicalProblem, CanonicalSelector
from source.selection.canonical_optimization import VariableProjection


def feature_basis(embedding, size, rcond=1e-10):
    vectors, values, _ = np.linalg.svd(embedding, full_matrices=False)
    rank = int(np.count_nonzero(values > rcond*values[0])) if len(values) else 0
    return vectors[:, :min(rank, size)], rank


class CanonicalMaxVolSelector(CanonicalSelector):
    diagnostics_version = 1

    def __init__(self, config):
        super().__init__(config)
        self.rcond = float(config.get('rcond_fs', 1e-10))
        self.embedding_type = config.get('embedding_fs', 'joint')
        self.frequency_alpha = float(config.get('frequency_alpha_fs', 0.0))

    @classmethod
    def cache_version(cls, config):
        return cls.diagnostics_version

    def _encode(self, interactions, features):
        options = self.optimizer_options()
        key = (id(interactions), id(features), self.rank, self.history_dim, self.ridge, self.max_iter,
               self.tol, self.seed, json.dumps(options, sort_keys=True))
        if self.parent_cache is not None:
            cache = getattr(self.parent_cache, '_canonical_maxvol_encodings', None)
            if cache is None:
                cache = self.parent_cache._canonical_maxvol_encodings = {}
            if key in cache:
                embedding, diagnostics = cache[key]
                return embedding, diagnostics, True
        started = perf_counter()
        problem = CanonicalProblem(interactions, features, self.history_dim, self.seed)
        problem.fit(self.rank, problem.n_features, self.ridge, self.max_iter, self.tol, self.seed, **options)
        embedding = np.column_stack([problem.left_.T, problem.right_.T])
        diagnostics = dict(problem.diagnostics_)
        if problem.g.shape[1] and problem.n_features and problem.f.nnz:
            factors = problem.c_, problem.left_, problem.right_
            selected = np.arange(problem.n_features)
            projection = VariableProjection(problem, selected, factors, self.ridge)
            gradients = problem.loss(*factors, self.ridge, gradient=True)[2]
            scaled = [g/s for g, s in zip(gradients, projection.scales)]
            diagnostics.update(
                final_gradient_inf=float(max(np.max(np.abs(g)) for g in gradients)),
                final_scaled_gradient_inf=float(max(np.max(np.abs(g)) for g in scaled)),
                final_gradient_scaling='current_block_diagonal',
            )
            diagnostics['final_gradient_converged'] = diagnostics['final_scaled_gradient_inf'] <= self.tol
        diagnostics['encoder_fit_seconds'] = perf_counter()-started
        if self.parent_cache is not None:
            cache[key] = embedding, diagnostics
        return embedding, diagnostics, False

    def select_features(self, interactions, features, data_description):
        started = perf_counter()
        n_features = features.shape[1]
        size = 0 if self.percentage == 0 or not n_features else self.budget(n_features)
        if size == 0 or size == n_features:
            self.diagnostics_ = dict(algorithm='canonical_maxvol', n_features=n_features, n_selected=size,
                stop_reason='all_features' if size else 'empty_budget', compute_seconds=perf_counter()-started)
            return np.arange(size, dtype=np.intp)
        embedding, diagnostics, reused = self._encode(interactions, features)
        embedding = {'joint': embedding, 'right': embedding[:, self.rank:]}[self.embedding_type]
        basis, rank = feature_basis(embedding, size, self.rcond)
        if basis.shape[1]:
            if self.frequency_alpha:
                frequency = np.asarray((features != 0).sum(axis=0)).ravel()
                weights = (np.maximum(frequency, 1) / features.shape[0]) ** (self.frequency_alpha / 2)
                basis = basis * weights[:, None]
            extension = size-basis.shape[1]
            selected, _ = maxvol_rect(basis, dr_min=extension, dr_max=extension)
            selected = np.sort(selected)
            reason = 'maxvol_complete'
        else:
            frequency = np.asarray((features != 0).sum(axis=0)).ravel()
            selected = np.sort(np.argsort(-frequency, kind='stable')[:size])
            reason = 'zero_embedding_frequency_fallback'
        self.diagnostics_ = {
            **diagnostics, 'algorithm': f'canonical_maxvol_{self.optimizer}',
            'selection_source': f'{self.embedding_type}_factor_column_space', 'sse_scope': 'full_encoder',
            'encoder_n_selected': diagnostics['n_selected'], 'encoder_n_features': n_features,
            'encoder_n_active_groups': diagnostics.get('n_active_groups'),
            'n_selected': size, 'n_active_groups': int(np.count_nonzero(np.linalg.norm(embedding[selected], axis=1))),
            'encoder_fit_reused': reused, 'encoder_embedding_rank': rank,
            'requested_embedding_rank': embedding.shape[1], 'effective_embedding_rank': basis.shape[1],
            'selection_stop_reason': reason, 'compute_seconds': perf_counter()-started,
        }
        if self.frequency_alpha:
            self.diagnostics_['frequency_alpha'] = self.frequency_alpha
        return selected
