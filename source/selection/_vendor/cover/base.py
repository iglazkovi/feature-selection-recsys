import numpy as np
from scipy.sparse import diags


class RecoverableFeatureSelectionError(RuntimeError):
    """A deterministic selector failure that invalidates one search trial."""

    def __init__(self, message, *, metadata=None):
        super().__init__(message)
        self.metadata = dict(metadata or {})


class BaseFeatureSelector:
    cache_slice_keys = ()

    def __init__(self, config) -> None:
        self.config = config
        self.runtime = None

    def bind_runtime(self, runtime):
        self.runtime = runtime
        return self
    
    def select_features(self, interactions, features, data_description):
        return ...

    def save_selection(self):
        return ...
    
    def load_selection(self):
        return ...


class AllSelector(BaseFeatureSelector):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.percentage = config['percentage_fs']
        
    def select_features(self, interactions, features, data_description):
        ranking = np.arange(features.shape[1])
        return ranking


class NoSelector(BaseFeatureSelector):
    def __init__(self, config) -> None:
        super().__init__(config)
        
    def select_features(self, interactions, features, data_description):
        ranking = []
        return ranking


class RandomSelector(BaseFeatureSelector):
    cache_slice_keys = ('percentage_fs',)

    def __init__(self, config) -> None:
        super().__init__(config)
        self.seed = config['seed_fs']
        self.percentage = config['percentage_fs']
        
    def select_features(self, interactions, features, data_description):
        ranking = np.random.default_rng(seed=self.seed).permutation(features.shape[1])
        return ranking[:int(len(ranking) * self.percentage)]


class PopularSelector(BaseFeatureSelector):
    cache_slice_keys = ('percentage_fs',)

    def __init__(self, config) -> None:
        super().__init__(config)
        self.percentage = config['percentage_fs']
        
    def select_features(self, interactions, features, data_description):
        popularity = interactions.sum(axis=0).A.squeeze()
        importances = (diags(popularity) @ features).sum(axis=0).A.squeeze()
        ranking = np.argsort(-importances)
        return ranking[:int(len(ranking) * self.percentage)]
