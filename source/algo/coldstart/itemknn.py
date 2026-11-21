import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

from .base import BaseRecommender


class ItemKNN(BaseRecommender):
    full_grid_parameters = ('n_neighbors',)

    def __init__(self, config) -> None:
        super().__init__(config)
        self.noniterative = True
        self.n_neighbors = config['n_neighbors']

    def build(self, interactions, features, data_description):
        self.features = features.copy()
        self.interactions = interactions.copy()

    def predict(self, features, data_description):
        similarity = truncate_similarity(
            cosine_similarity(self.features, features, dense_output=False).T,
            n_neighbors=self.n_neighbors
        ).T
        return (self.interactions @ similarity).T.toarray()


def truncate_similarity(similarity, n_neighbors=100):
    similarity = similarity.tocsr()
    inds = similarity.indices
    ptrs = similarity.indptr
    data = similarity.data
    new_ptrs = [0]
    new_inds = []
    new_data = []
    for i in range(len(ptrs)-1):
        start, stop = ptrs[i], ptrs[i+1]
        if start < stop:
            data_ = data[start:stop]
            topk = min(len(data_), n_neighbors)
            idx = np.argpartition(data_, -topk)[-topk:]
            new_data.append(data_[idx])
            new_inds.append(inds[idx+start])
            new_ptrs.append(new_ptrs[-1]+len(idx))
        else:
            new_ptrs.append(new_ptrs[-1])
    new_data = np.concatenate(new_data) if new_data else np.empty(0, dtype=data.dtype)
    new_inds = np.concatenate(new_inds) if new_inds else np.empty(0, dtype=inds.dtype)
    return csr_matrix(
        (new_data, new_inds, new_ptrs),
        shape=similarity.shape
    )
