import numpy as np

from .base import BaseRecommender


class PopularRec(BaseRecommender):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.noniterative = True

    def build(self, interactions, features, data_description):
        self.popularity_scores = np.sqrt(interactions.sum(axis=1).A.squeeze())

    def predict(self, features, data_description):
        return np.tile(self.popularity_scores, (features.shape[0], 1))
