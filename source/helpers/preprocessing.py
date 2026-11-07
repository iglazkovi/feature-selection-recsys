import numpy as np
from scipy.sparse import csr_matrix, hstack


def apply_selection(features, selected, add_empty_feature=True):
    selected_features = features[:, np.asarray(selected, dtype=np.intp)]
    if not add_empty_feature:
        return selected_features.tocsr()
    empty = (selected_features.getnnz(axis=1) == 0).astype(np.float64)
    return hstack([selected_features, csr_matrix(empty).T], format='csr')


def empty_items(features):
    return np.asarray(features[:, -1].todense()).ravel() > 0


def selected_feature_names(feature_names, selected):
    return list(np.asarray(feature_names, dtype=object)[np.asarray(selected, dtype=np.intp)])
