import numpy as np
from scipy.sparse import csr_matrix


class BaseRecommender:
    def __init__(self, config) -> None:
        self.config = config

    def build(self, interactions, features, data_description):
        pass

    def fit_partial(self, interactions, features, data_description, n_iter=1):
        pass

    def predict(self, features, data_description):
        pass

    def predict_with_history(self, features, data_description, known_users):
        return self.predict(features, data_description)


def build_model(Model, config, interactions, features, data_description):
    model = Model(config=config)
    model.build(interactions, features, data_description)
    for _ in range(config.get('max_epochs', 0)):
        model.fit_partial(interactions, features, data_description, n_iter=1)
    return model


def item_history_matrix(known_users, n_users):
    items = np.repeat(np.arange(len(known_users)), [len(users) for users in known_users])
    users = [user for history in known_users for user in history]
    return csr_matrix((np.ones(len(users)), (items, users)), shape=(len(known_users), n_users))
