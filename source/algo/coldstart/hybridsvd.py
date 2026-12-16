import numpy as np
from scipy.sparse import csr_matrix, diags, hstack, vstack
from scipy.sparse.linalg import LinearOperator, eigsh, svds, norm
from scipy.linalg import cholesky, solve_triangular
from tqdm.notebook import tqdm

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from .base import BaseRecommender, item_history_matrix


def similarity(features, alpha):
    S = cosine_similarity(features, features) * alpha
    np.fill_diagonal(S, 1.0)
    return S

def scale_interactions(interactions, deg, scaling):
    if scaling == 'user':
        popularity = norm(interactions, ord=0, axis=1)
        popularity[popularity == 0.0] = 1.0
        diagonal = diags(
            popularity ** deg
            ).tocsr()
        return diagonal @ interactions
    elif scaling == 'item':
        popularity = norm(interactions, ord=0, axis=0)
        popularity[popularity == 0.0] = 1.0
        diagonal = diags(
            popularity ** deg
            ).tocsr()
        return interactions @ diagonal
    raise ValueError(f'Unsupported HybridSVD scaling: {scaling}')


def build_factors(interactions, similarity, rank, deg, scaling):
    interactions_scaled = scale_interactions(interactions, deg, scaling)
    L_S = cholesky(similarity, lower=True)
    R_hat = interactions_scaled @ L_S
    U, Sigma, Vt = svds(R_hat, k=rank)
    order = np.argsort(Sigma)[::-1]
    item_factor = np.ascontiguousarray(Vt[order, :].T)
    return item_factor, L_S, R_hat

class HybridSVD(BaseRecommender):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.noniterative = True
        self.truncate_rank = config.get('truncate_rank', config['max_rank'])
        self.max_rank = min(config['max_rank'], self.truncate_rank)
        self.truncate = [10, 50, 100, 200, 500, 1000]
        self.alpha = config['alpha']
        self.deg = config['deg']
        self.scaling = config['scaling']
        self.factorization = config.get('factorization', 'cholesky')

    def build(self, interactions, features, data_description):
        rank_limit = min(interactions.shape) - 1
        if rank_limit < 1:
            raise ValueError(f'HybridSVD requires at least two users and two items, got {interactions.shape}.')
        self.max_rank = min(self.max_rank, rank_limit)
        self.truncate_rank = min(self.truncate_rank, self.max_rank)
        self.truncate = sorted({rank for rank in self.truncate if rank <= self.max_rank} | {self.max_rank})
        if self.factorization in ('linear_operator', 'auto'):
            self.build_with_linear_operator(interactions, features)
        else:
            S = similarity(features, self.alpha)
            self.item_factor, L_S, R_hat = build_factors(interactions, S, self.max_rank, self.deg, self.scaling)
            self.original_item_factor = solve_triangular(L_S.T, self.item_factor, lower=False)
            self.W = self.original_item_factor.T @ S @ features
            self.RSV = R_hat @ self.item_factor
        self.interactions = interactions
        self.features = features

    def build_with_linear_operator(self, interactions, features):
        scaled = scale_interactions(interactions, self.deg, self.scaling).tocsr()
        scaled_transpose = scaled.T
        normalized = normalize(csr_matrix(features))
        diagonal = 1 - self.alpha * np.asarray(normalized.multiply(normalized).sum(axis=1)).ravel()

        def apply_covariance(vector):
            projected = (scaled_transpose @ vector).ravel()
            return scaled @ (diagonal * projected + self.alpha * (normalized @ (normalized.T @ projected)))

        n_users, n_items = scaled.shape
        item_space_dim = n_items + normalized.shape[1]
        item_space = (self.factorization == 'auto' and item_space_dim < n_users
                      and self.alpha >= 0 and np.all(diagonal >= 0))
        if item_space:
            root_diagonal = np.sqrt(diagonal)
            root_alpha = np.sqrt(self.alpha)

            def apply_item_covariance(vector):
                projected = root_diagonal * vector[:n_items] + root_alpha * (normalized @ vector[n_items:])
                projected = scaled_transpose @ (scaled @ projected)
                return np.concatenate([root_diagonal * projected, root_alpha * (normalized.T @ projected)])

            covariance = LinearOperator((item_space_dim, item_space_dim), matvec=apply_item_covariance, dtype=np.float64)
        else:
            covariance = LinearOperator((n_users, n_users), matvec=apply_covariance, dtype=np.float64)
        initial = np.random.default_rng(2024).standard_normal(covariance.shape[0])
        eigenvalues, vectors = eigsh(covariance, k=self.max_rank, which='LA', v0=initial)
        threshold = np.finfo(float).eps * max(scaled.shape) * eigenvalues.max()
        order = np.argsort(eigenvalues)[::-1]
        positive = order[eigenvalues[order] > max(threshold, 0)]
        vectors = vectors[:, positive]
        if item_space:
            projected = root_diagonal[:, None] * vectors[:n_items] + root_alpha * (normalized @ vectors[n_items:])
            self.RSV = scaled @ projected
            self.original_item_factor = (scaled_transpose @ self.RSV) / eigenvalues[positive]
        else:
            singular_values = np.sqrt(eigenvalues[positive])
            self.RSV = vectors * singular_values
            self.original_item_factor = (scaled_transpose @ vectors) / singular_values
        item_factors = self.original_item_factor
        transformed = diagonal[:, None] * item_factors + self.alpha * (normalized @ (normalized.T @ item_factors))
        self.W = transformed.T @ features
    
    def fit_partial(self, interactions, features, data_description, n_iter=1):
        return super().fit_partial(interactions, features, data_description, n_iter)
    
    def predict(self, features, data_description):
        scores = features @ np.linalg.pinv(self.W[:self.truncate_rank, :]) @ self.RSV[:, :self.truncate_rank].T
        return scores

    def prepare_item_history(self, features, data_description, known_users):
        n_train_items = self.interactions.shape[1]
        history = item_history_matrix(known_users, self.interactions.shape[0])
        interactions = hstack([self.interactions, history.T], format='csr')
        item_features = vstack([self.features, features], format='csr')
        model = HybridSVD(self.config)
        model.build(interactions, item_features, {**data_description, 'n_items': interactions.shape[1]})
        rank = model.truncate_rank
        item_factors = model.original_item_factor[n_train_items:, :rank].copy()
        user_factors = model.RSV[:, :rank].T

        def predict(start, stop):
            return item_factors[start:stop] @ user_factors

        return predict
