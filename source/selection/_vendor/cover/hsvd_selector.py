import time

import numpy as np
from scipy.linalg import cholesky
from scipy.sparse import issparse
from scipy.sparse.linalg import svds
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.utils.extmath import randomized_svd
from source.selection._vendor.teneva.maxvol import maxvol_rect
from threadpoolctl import threadpool_limits

from .feature_transformer import transform_features
from .base import BaseFeatureSelector
from .cache import FeatureSelectionCache


VALID_DTYPES = {'float32': np.float32, 'float64': np.float64}
VALID_SVD_SOLVERS = {'randomized', 'arpack'}


def collaborative_similarity(type, interactions, alpha):
    """Legacy similarity helper retained for compatibility and focused tests."""
    if type == 'simple':
        S = interactions.T.dot(interactions).toarray()
        maximum = np.max(S)
        if maximum > 0:
            S = S / maximum * alpha
        np.fill_diagonal(S, 1.0)
    elif type == 'cosine':
        S = cosine_similarity(interactions.T, interactions.T) * alpha
        np.fill_diagonal(S, 1.0)
    elif type == 'graph':
        raise NotImplementedError('Graph collaborative similarity is not implemented.')
    else:
        raise ValueError(f'Collaborative similarity type "{type}" is not supported.')
    return S


def collaborative_gram(interactions, dtype):
    interactions = interactions.astype(dtype, copy=False)
    return interactions.T.dot(interactions).toarray().astype(dtype, copy=False)


def collaborative_similarity_from_gram(type, gram, alpha):
    S = np.array(gram, order='F', copy=True)
    if type == 'simple':
        maximum = np.max(S)
        if maximum > 0:
            S *= np.asarray(alpha / maximum, dtype=S.dtype)
    elif type == 'cosine':
        norms = np.sqrt(np.maximum(np.diag(S), 0))
        inverse_norms = np.zeros_like(norms)
        nonzero = norms > 0
        inverse_norms[nonzero] = 1.0 / norms[nonzero]
        S *= inverse_norms[:, np.newaxis]
        S *= inverse_norms[np.newaxis, :]
        S *= np.asarray(alpha, dtype=S.dtype)
    elif type == 'graph':
        raise NotImplementedError('Graph collaborative similarity is not implemented.')
    else:
        raise ValueError(f'Collaborative similarity type "{type}" is not supported.')
    np.fill_diagonal(S, 1.0)
    return S


def build_factors(
    saturated,
    rank,
    solver='randomized',
    n_iter=4,
    n_oversamples=10,
    seed=2024,
):
    maximum_rank = min(saturated.shape)
    if rank <= 0 or rank >= maximum_rank:
        raise ValueError(
            f'HSVD rank must be in [1, {maximum_rank - 1}], got {rank} '
            f'for matrix shape {saturated.shape}.'
        )

    if solver == 'randomized':
        _, singular_values, Vt = randomized_svd(
            saturated,
            n_components=rank,
            n_oversamples=n_oversamples,
            n_iter=n_iter,
            power_iteration_normalizer='auto',
            flip_sign=True,
            random_state=seed,
        )
    elif solver == 'arpack':
        _, singular_values, Vt = svds(
            saturated,
            k=rank,
            solver='arpack',
            random_state=seed,
        )
    else:
        raise ValueError(f'HSVD SVD solver "{solver}" is not supported.')

    order = np.argsort(singular_values)[::-1]
    return np.ascontiguousarray(Vt[order, :].T)


class HSVDSelector(BaseFeatureSelector):
    cache_slice_keys = ('percentage_fs',)

    @classmethod
    def validate_config(cls, config, n_items, n_features):
        rank = int(config['rank_fs'])
        percentage = float(config['percentage_fs'])
        n_selected = int(n_features * percentage)
        maximum_factor_rank = min(n_items, n_features) - 1
        if rank > n_selected:
            raise ValueError(
                f'HSVD rank ({rank}) cannot exceed the selected feature '
                f'count ({n_selected}) at percentage_fs={percentage}.'
            )
        if rank > maximum_factor_rank:
            raise ValueError(
                f'HSVD rank ({rank}) cannot exceed the maximum factor rank '
                f'({maximum_factor_rank}) for feature shape '
                f'({n_items}, {n_features}).'
            )

    @classmethod
    def prepare_param_grid(cls, param_grid, n_items, n_features, percentage):
        """Remove ranks that cannot produce a rectangular MaxVol selection."""
        prepared = {key: list(values) for key, values in param_grid.items()}
        ranks = prepared.get('rank_fs')
        if ranks is None:
            return prepared

        n_selected = int(n_features * float(percentage))
        maximum_factor_rank = min(n_items, n_features) - 1
        valid_ranks = [
            rank for rank in ranks
            if int(rank) <= n_selected and int(rank) <= maximum_factor_rank
        ]
        if not valid_ranks:
            raise ValueError(
                'No valid HSVD ranks remain: rank_fs must be no greater than '
                f'the selected feature count ({n_selected}) and no greater than '
                f'the maximum factor rank ({maximum_factor_rank}).'
            )
        prepared['rank_fs'] = valid_ranks
        return prepared

    def __init__(self, config) -> None:
        super().__init__(config)
        self.alpha = config['alpha_fs']
        self.deg = config['deg_fs']
        self.rank = int(config['rank_fs'])
        self.transformation_type = config['transformation_type_fs']
        self.similarity_type = config['similarity_type_fs']
        self.selection_type = config['selection_type_fs']
        self.pop_first = config['pop_first_fs']
        self.percentage = config['percentage_fs']
        dtype_name = config.get('dtype_fs', 'float32')
        if dtype_name not in VALID_DTYPES:
            raise ValueError(f'HSVD dtype "{dtype_name}" is not supported.')
        self.dtype_name = dtype_name
        self.dtype = VALID_DTYPES[dtype_name]
        self.svd_solver = config.get('svd_solver_fs', 'randomized')
        if self.svd_solver not in VALID_SVD_SOLVERS:
            raise ValueError(f'HSVD SVD solver "{self.svd_solver}" is not supported.')
        self.svd_n_iter = int(config.get('svd_n_iter_fs', 4))
        self.svd_n_oversamples = int(config.get('svd_n_oversamples_fs', 10))
        self.seed = int(config.get('seed_fs', 2024))
        if self.svd_n_iter < 0:
            raise ValueError('svd_n_iter_fs must be non-negative.')
        if self.svd_n_oversamples < 0:
            raise ValueError('svd_n_oversamples_fs must be non-negative.')

    def select_features(self, interactions, features, data_description):
        runtime = self.runtime or FeatureSelectionCache(mode='none')
        started = time.perf_counter()
        stage_seconds = {}
        intermediate_hits = {}
        stage_started = time.perf_counter()
        train_hash = runtime.matrix_hash(interactions)
        features_hash = runtime.matrix_hash(features)
        stage_seconds['hashing'] = time.perf_counter() - stage_started
        transform_deg = self.deg if 'bm-25' in self.transformation_type else None
        n_selected = int(features.shape[1] * self.percentage)
        self.validate_config(self.config, features.shape[0], features.shape[1])

        with threadpool_limits(limits=runtime.num_threads):
            transformed_features, hit, elapsed = runtime.get_intermediate(
                (
                    'hsvd_transformed_features', train_hash, features_hash,
                    self.transformation_type, transform_deg,
                    repr(data_description.get('groups')), self.dtype_name,
                ),
                lambda: transform_features(
                    type=self.transformation_type,
                    interactions=interactions,
                    features=features,
                    data_description=data_description,
                    deg=self.deg,
                ).astype(self.dtype, copy=False),
            )
            intermediate_hits['transformed_features'] = hit
            stage_seconds['transformed_features'] = elapsed

            popularity, hit, elapsed = runtime.get_intermediate(
                ('hsvd_popularity', train_hash, self.dtype_name),
                lambda: np.asarray(interactions.sum(axis=0), dtype=self.dtype).squeeze(),
            )
            intermediate_hits['popularity'] = hit
            stage_seconds['popularity'] = elapsed

            identity_fast_path = float(self.alpha) == 0.0
            if identity_fast_path:
                # alpha=0 makes the collaborative similarity exactly I. Avoid
                # building the dense item-item Gram matrix and factoring I.
                intermediate_hits['collaborative_gram'] = None
                stage_seconds['collaborative_gram'] = 0.0
                stage_seconds['similarity'] = 0.0
                stage_seconds['cholesky'] = 0.0
                L_S = None
            else:
                gram, hit, elapsed = runtime.get_intermediate(
                    ('hsvd_collaborative_gram', train_hash, self.dtype_name),
                    lambda: collaborative_gram(interactions, self.dtype),
                )
                intermediate_hits['collaborative_gram'] = hit
                stage_seconds['collaborative_gram'] = elapsed

                stage_started = time.perf_counter()
                similarity = collaborative_similarity_from_gram(
                    self.similarity_type,
                    gram,
                    self.alpha,
                )
                stage_seconds['similarity'] = time.perf_counter() - stage_started

                stage_started = time.perf_counter()
                L_S = cholesky(
                    similarity,
                    lower=True,
                    overwrite_a=True,
                    check_finite=False,
                )
                stage_seconds['cholesky'] = time.perf_counter() - stage_started

            stage_started = time.perf_counter()
            scaled_popularity = popularity.copy()
            scaled_popularity[scaled_popularity == 0.0] = 1.0
            scaled_popularity **= self.deg
            if identity_fast_path:
                saturated = (
                    transformed_features.toarray()
                    if issparse(transformed_features)
                    else np.array(transformed_features, copy=True)
                )
                saturated = np.asarray(saturated, dtype=self.dtype)
                saturated *= scaled_popularity[:, np.newaxis]
            elif self.pop_first:
                saturated = L_S.T @ transformed_features
                saturated = np.asarray(saturated, dtype=self.dtype)
                saturated *= scaled_popularity[:, np.newaxis]
            else:
                if issparse(transformed_features):
                    weighted_features = transformed_features.multiply(
                        scaled_popularity[:, np.newaxis]
                    )
                else:
                    weighted_features = transformed_features * scaled_popularity[:, np.newaxis]
                saturated = np.asarray(L_S.T @ weighted_features, dtype=self.dtype)
            stage_seconds['saturation'] = time.perf_counter() - stage_started

            stage_started = time.perf_counter()
            V = build_factors(
                saturated,
                self.rank,
                solver=self.svd_solver,
                n_iter=self.svd_n_iter,
                n_oversamples=self.svd_n_oversamples,
                seed=self.seed,
            )
            stage_seconds['svd'] = time.perf_counter() - stage_started

            stage_started = time.perf_counter()
            if self.selection_type == 'maxvol':
                extension = n_selected - V.shape[1]
                ranking, _ = maxvol_rect(
                    V,
                    dr_min=extension,
                    dr_max=extension,
                )
            elif self.selection_type == 'norm':
                ranking = np.argsort(-np.linalg.norm(V, axis=1))
            else:
                raise ValueError(
                    f'Selection type for HSVD "{self.selection_type}" is not supported.'
                )
            stage_seconds['ranking'] = time.perf_counter() - stage_started

        selected = ranking[:n_selected]
        runtime.record_timing({
            'event': 'hsvd_compute',
            'dtype': self.dtype_name,
            'svd_solver': self.svd_solver,
            'rank': self.rank,
            'similarity_type': self.similarity_type,
            'collaborative_identity_fast_path': identity_fast_path,
            'transformation_type': self.transformation_type,
            'interactions_shape': list(interactions.shape),
            'features_shape': list(features.shape),
            'n_selected': len(selected),
            'intermediate_hits': intermediate_hits,
            'stage_seconds': stage_seconds,
            'total_seconds': time.perf_counter() - started,
        })
        return selected
