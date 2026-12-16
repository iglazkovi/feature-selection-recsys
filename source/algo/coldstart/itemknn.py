import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from .base import BaseRecommender, item_history_matrix


class ItemKNN(BaseRecommender):
    full_grid_parameters = ('n_neighbors', 'history_weight')

    def __init__(self, config) -> None:
        super().__init__(config)
        self.noniterative = True
        self.n_neighbors = config['n_neighbors']
        self.history_weight = config.get('history_weight', 1.0)
        if not 0 <= self.history_weight <= 1:
            raise ValueError('ItemKNN history_weight must be between 0 and 1.')

    def build(self, interactions, features, data_description):
        self.features = features.copy()
        self.interactions = interactions.copy()

    def predict(self, features, data_description):
        return self._predict(features, self.interactions)

    def _predict(self, features, interactions):
        similarity = truncate_similarity(
            cosine_similarity(self.features, features, dense_output=False).T,
            n_neighbors=self.n_neighbors
        ).T
        return (interactions @ similarity).T.toarray()

    def prepare_item_history(self, features, data_description, known_users):
        return self._prepare_item_history(features, known_users, self.interactions)

    def prepare_candidate_scoring(self, candidates):
        if not self.config.get('compact_scoring'):
            return None
        interactions = self.interactions[candidates]

        def prepare(features, known_users):
            if known_users is None:
                return lambda start, stop: self._predict(features[start:stop], interactions)
            return self._prepare_item_history(features, known_users, interactions)

        return prepare

    def _prepare_item_history(self, features, known_users, interactions):
        weight = self.history_weight
        if weight == 0:
            return lambda start, stop: self._predict(features[start:stop], interactions)

        train_items = self.interactions.T.tocsr()
        scoring_items = train_items if interactions is self.interactions else interactions.T.tocsr()
        normalized_train = normalize(train_items).T
        history = normalize(item_history_matrix(known_users, train_items.shape[1]))
        train_content = normalize(self.features).T if weight < 1 else None
        item_content = normalize(features) if train_content is not None else None

        def predict(start, stop):
            similarity = history[start:stop] @ normalized_train
            if train_content is not None:
                content_similarity = item_content[start:stop] @ train_content
                similarity = (1 - weight) * content_similarity + weight * similarity
            similarity = truncate_similarity(similarity, n_neighbors=self.n_neighbors)
            return (similarity @ scoring_items).toarray()

        return predict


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
