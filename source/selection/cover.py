import numpy as np
from scipy import sparse

from source.selection._vendor.cover.cache import FeatureSelectionCache
from source.selection._vendor.cover.hsvd_selector import HSVDSelector
from source.selection.base import BaseFeatureSelector


class _Runtime(FeatureSelectionCache):
    def record_timing(self, event):
        self.last_event = dict(event)


class CoVerSelector(BaseFeatureSelector):
    diagnostics_version = 4

    @classmethod
    def prepare_param_grid(cls, param_grid, n_items, n_features, percentage):
        prepared = {key: list(values) for key, values in param_grid.items()}
        if 'embedding_rank_fs' not in prepared or percentage == 0 or not n_features or not n_items:
            return prepared
        size = min(n_features, max(1, int(round(percentage * n_features))))
        if size == n_features:
            return prepared
        ranks = prepared['embedding_rank_fs']
        limit = min(size, n_items - 1, n_features - 1)
        if ranks and limit > 0 and all(rank > limit for rank in ranks):
            ranks = [limit]
        upstream_grid = {'rank_fs': ranks}
        upstream_grid = HSVDSelector.prepare_param_grid(
            upstream_grid, n_items, n_features, (size + .5) / n_features,
        )
        prepared['embedding_rank_fs'] = upstream_grid['rank_fs']
        return prepared

    def __init__(self, config):
        super().__init__(config)
        self.rank = int(config.get('embedding_rank_fs', 100))
        self.alpha = float(config.get('alpha_fs', .5))
        self.deg = float(config.get('deg_fs', 0.))
        self.num_threads = config.get('num_threads_fs')
        self.parent_cache = None

    def bind_runtime(self, cache):
        self.parent_cache = cache
        return self

    def _runtime(self, interactions, features):
        if self.parent_cache is None:
            return _Runtime(mode='memory', num_threads=self.num_threads)
        key = (id(interactions), id(features), self.num_threads)
        if getattr(self.parent_cache, '_cover_stage', None) != key:
            self.parent_cache._cover_stage = key
            self.parent_cache._cover_runtime = _Runtime(mode='memory', num_threads=self.num_threads)
        return self.parent_cache._cover_runtime

    def select_features(self, interactions, features, data_description):
        if not isinstance(interactions, sparse.csr_matrix):
            interactions = sparse.csr_matrix(interactions, dtype=np.float64)
        if not isinstance(features, sparse.csr_matrix):
            features = sparse.csr_matrix(features, dtype=np.float64)
        n_items, n_features = features.shape
        size = 0 if self.percentage == 0 or n_features == 0 else self.budget(n_features)
        self.diagnostics_ = {
            'algorithm': 'colleague_hsvd_maxvol', 'requested_embedding_rank': self.rank,
            'effective_embedding_rank': 0, 'n_train_items': n_items,
            'n_users': interactions.shape[0], 'n_features': n_features, 'n_selected': size,
            'stop_reason': 'maxvol_complete',
        }
        if size == 0 or size == n_features:
            self.diagnostics_['stop_reason'] = 'empty_budget' if size == 0 else 'all_features'
            return np.arange(size, dtype=np.intp)
        if n_items == 0:
            self.diagnostics_['stop_reason'] = 'no_training_items'
            return np.arange(size, dtype=np.intp)
        effective_rank = min(self.rank, size, n_items - 1, n_features - 1)
        source_config = {
            'alpha_fs': self.alpha, 'deg_fs': self.deg, 'rank_fs': effective_rank,
            'similarity_type_fs': self.config.get('similarity_type_fs', 'cosine'),
            'transformation_type_fs': self.config.get('transformation_type_fs', 'tfidf'),
            'selection_type_fs': self.config.get('selection_type_fs', 'maxvol'),
            'pop_first_fs': self.config.get('pop_first_fs', True),
            'dtype_fs': self.config.get('dtype_fs', 'float32'),
            'svd_solver_fs': self.config.get('svd_solver_fs', 'randomized'),
            'svd_n_iter_fs': self.config.get('svd_n_iter_fs', 4),
            'svd_n_oversamples_fs': self.config.get('svd_n_oversamples_fs', 10),
            'seed_fs': self.config.get('seed_fs', 2024),
            'percentage_fs': (size + .5) / n_features,
        }
        selector = HSVDSelector(source_config)
        selector.runtime = runtime = self._runtime(interactions, features)
        selected = np.asarray(selector.select_features(interactions, features, data_description), dtype=np.intp)
        event = runtime.last_event
        self.diagnostics_.update({
            'effective_embedding_rank': effective_rank, 'dtype': selector.dtype_name,
            'svd_solver': selector.svd_solver, 'pop_first': bool(selector.pop_first),
            'backend': 'identity' if self.alpha == 0 else 'cholesky',
            'compute_seconds': event['total_seconds'],
            'collaborative_gram_cache_hit': event['intermediate_hits']['collaborative_gram'],
            'transformed_features_cache_hit': event['intermediate_hits']['transformed_features'],
        })
        return selected

    def get_diagnostics(self):
        return dict(self.diagnostics_)
