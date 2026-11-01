import numpy as np

from .base import BaseRecommender


class RandomRec(BaseRecommender):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.noniterative = True
        self.seed = config.get('seed', 2024)
        self.rng = np.random.default_rng(self.seed)

    def build(self, interactions, features, data_description):
        self.n_users = interactions.shape[0]

    def predict(self, features, data_description):
        return self.rng.random((features.shape[0], self.n_users))
