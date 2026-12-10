import numpy as np


class BaseFeatureSelector:
    def __init__(self, config) -> None:
        self.config = config
        self.percentage = config.get('percentage_fs', 1.0)

    def budget(self, n_features):
        return min(n_features, max(1, int(round(self.percentage * n_features))))

    def select_features(self, interactions, features, data_description):
        raise NotImplementedError


class AllSelector(BaseFeatureSelector):
    def select_features(self, interactions, features, data_description):
        return np.arange(features.shape[1])


class NoSelector(BaseFeatureSelector):
    def select_features(self, interactions, features, data_description):
        return np.array([], dtype=np.intp)


class RandomSelector(BaseFeatureSelector):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.seed = config.get('seed_fs', 2024)

    def select_features(self, interactions, features, data_description):
        ranking = np.random.default_rng(seed=self.seed).permutation(features.shape[1])
        return ranking[:self.budget(features.shape[1])]


class FrequentSelector(BaseFeatureSelector):
    def select_features(self, interactions, features, data_description):
        importances = np.asarray((features != 0).sum(axis=0)).ravel()
        ranking = np.argsort(-importances, kind='stable')
        return ranking[:self.budget(features.shape[1])]


class PopularSelector(BaseFeatureSelector):
    diagnostics_version = 1

    def select_features(self, interactions, features, data_description):
        popularity = np.asarray(interactions.sum(axis=0)).ravel()
        importances = np.asarray((features != 0).T @ popularity).ravel()
        ranking = np.argsort(-importances, kind='stable')
        return ranking[:self.budget(features.shape[1])]
