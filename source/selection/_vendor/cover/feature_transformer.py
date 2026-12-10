import numpy as np
from scipy.sparse import diags, hstack

def transform_features(type, interactions, features, data_description, deg=None):
    if 'tfidf_collab' in type:
        return tfidf_collab(features, interactions, data_description, deg)
    elif 'tfidf' in type:
        return tfidf(features, interactions, data_description, deg)
    elif 'group_normalization' in type:
        return popularity_normalization(features, interactions, data_description, deg)
    elif 'bm-25' in type:
        return bm25(features, interactions, data_description, deg)
    else:
        raise ValueError(f'Unrecognized feature transformation. Possible variants: tfidf, group_normalization, bm-25, tfidf_inverse, group_normalization_inverse, bm-25_inverse. Got {type}')

def bm25(feature_df, popularity, deg, data_description):
    k1 = ...
    b = ...
    D = np.ones(feature_df.shape[0])
    if popularity is not None:
        pop = popularity.groupby(data_description['items']).count()[data_description['users']]
        for i in pop.index:
            D[i] = pop.loc[i]
        D = D / D.sum()
    D = D.reshape((feature_df.shape[0], 1))
    features = feature_df.copy()

    tf = features.sum(axis=0)
    tf[tf == 0.0] = 1.0
    idf = (np.log(features.shape[0] / (1.0 + features.sum(axis=1))) + 1.0)
    return features.div(tf, axis=1).mul(idf, axis=0).mul(D ** deg, axis=0), features

def tfidf_collab(features, interactions, data_description, deg):
    """
    Perform the TF-IDF (Term Frequency-Inverse Document Frequency) transformation on a given feature DataFrame and
    scale by the popularity of each item.

    Args:
        feature_df (pd.DataFrame): A DataFrame containing the features to be transformed.
        popularity (pd.DataFrame): A DataFrame containing the interactions to compute item popularity.
        deg (int): A parameter that controls the degree of normalization for popularity.
        data_description (dict): A dictionary containing additional information about the data, including the column names for items and users.

    Returns:
        pd.DataFrame: The transformed features DataFrame after applying the TF-IDF transformation.
        pd.DataFrame: The original features DataFrame before the transformation.
    """

    n_categorical = data_description.get('n_categorical_features', features.shape[1])
    popularity = np.asarray(interactions.sum(axis=0)).ravel()
    weighted = diags(popularity) @ features[:, :n_categorical]
    transformed = tfidf(weighted, interactions, {}, deg)
    return hstack([transformed, features[:, n_categorical:]], format='csr')

def tfidf(features, interactions, data_description, deg):
    """
    Perform the TF-IDF (Term Frequency-Inverse Document Frequency) transformation on a given feature DataFrame and
    scale by the popularity of each item.

    Args:
        feature_df (pd.DataFrame): A DataFrame containing the features to be transformed.
        popularity (pd.DataFrame): A DataFrame containing the interactions to compute item popularity.
        deg (int): A parameter that controls the degree of normalization for popularity.
        data_description (dict): A dictionary containing additional information about the data, including the column names for items and users.

    Returns:
        pd.DataFrame: The transformed features DataFrame after applying the TF-IDF transformation.
        pd.DataFrame: The original features DataFrame before the transformation.
    """

    n_categorical = data_description.get('n_categorical_features', features.shape[1])
    idf_scores = np.asarray(features[:, :n_categorical].sum(axis=0)).ravel()
    idf = np.ones(features.shape[1])
    idf[:n_categorical] = np.log(features.shape[0] / (1.0 + idf_scores)) + 1.0
    return features @ diags(idf)

def popularity_normalization(features, interactions, data_description, deg):
    """
    Perform popularity normalization on the features in the feature_df DataFrame. 
    Features are reweighted inside each feature group for item, by the square root of nonzero features inside group.

    Args:
        feature_df (pd.DataFrame): A DataFrame containing the features to be normalized.
        popularity (pd.DataFrame): A DataFrame containing the popularity information of the items.
        deg (int): A parameter that controls the degree of normalization.
        data_description (dict): A dictionary containing additional information about the data.

    Returns:
        pd.DataFrame: The normalized features DataFrame.
        pd.DataFrame: The original features DataFrame.
    """
    features_copy = features.copy()
    if data_description['groups'] is not None:
        for category in data_description['groups']:
            divisor = np.sqrt(np.array(features_copy[:, data_description['groups'][category]].sum(axis=1)).squeeze())
            divisor[divisor == 0.0] = 1.0
            features_copy[:, data_description['groups'][category]] = diags(1.0 / divisor) @ features_copy[:, data_description['groups'][category]]
    return features_copy



