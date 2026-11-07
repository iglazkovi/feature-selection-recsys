import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import svds, norm
from scipy.linalg import cholesky, solve_triangular
from tqdm.notebook import tqdm

from sklearn.metrics.pairwise import cosine_similarity
from .base import BaseRecommender


def similarity(features, alpha):
    S = cosine_similarity(features, features) * alpha
    np.fill_diagonal(S, 1.0)
    return S

def build_factors(interactions, similarity, rank, deg, scaling):
    if scaling == 'user':
        popularity = norm(interactions, ord=0, axis=1)
        popularity[popularity == 0.0] = 1.0
        diagonal = diags(
            popularity ** deg
            ).tocsr()
        interactions_scaled = diagonal @ interactions
    elif scaling == 'item':
        popularity = norm(interactions, ord=0, axis=0)
        popularity[popularity == 0.0] = 1.0
        diagonal = diags(
            popularity ** deg
            ).tocsr()
        interactions_scaled = interactions @ diagonal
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

    def build(self, interactions, features, data_description):
        rank_limit = min(interactions.shape) - 1
        if rank_limit < 1:
            raise ValueError(f'HybridSVD requires at least two users and two items, got {interactions.shape}.')
        self.max_rank = min(self.max_rank, rank_limit)
        self.truncate_rank = min(self.truncate_rank, self.max_rank)
        self.truncate = sorted({rank for rank in self.truncate if rank <= self.max_rank} | {self.max_rank})
        S = similarity(features, self.alpha)
        item_factor, L_S, R_hat = build_factors(interactions, S, self.max_rank, self.deg, self.scaling) # item_factor = \hat{V} = L_S^\top V = L_S^\top original_item_factor
        self.item_factor = item_factor
        self.original_item_factor = solve_triangular(L_S.T, item_factor, lower=False) # solve \hat{V} = L_S^\top V for upper triangular L_S^\top
        self.W = self.original_item_factor.T @ S @ features # W = VSF
        self.RSV = R_hat @ self.item_factor # \hat{R} \hat{V} = R L_S L_S^\top V = RSV
    
    def fit_partial(self, interactions, features, data_description, n_iter=1):
        return super().fit_partial(interactions, features, data_description, n_iter)
    
    def predict(self, features, data_description):
        scores = features @ np.linalg.pinv(self.W[:self.truncate_rank, :]) @ self.RSV[:, :self.truncate_rank].T
        return scores
