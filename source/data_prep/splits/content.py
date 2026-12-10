import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer


def text_features(train, evaluation, min_count, max_features):
    empty = (csr_matrix((len(train), 0)), csr_matrix((len(evaluation), 0)), [])
    if len(train) < min_count:
        return empty
    vectorizer = TfidfVectorizer(min_df=min_count, max_features=max_features, sublinear_tf=True)
    try:
        fitted = vectorizer.fit_transform(train.fillna(''))
    except ValueError as error:
        if str(error).startswith(('empty vocabulary', 'After pruning, no terms remain')):
            return empty
        raise
    transformed = (vectorizer.transform(evaluation.fillna('')) if len(evaluation)
                   else csr_matrix((0, fitted.shape[1])))
    return fitted, transformed, ['text=' + word for word in vectorizer.get_feature_names_out()]


def stage_features(dataset, train_items, eval_items, config):
    min_count = config.get('min_feature_count', 1)
    train_cat = dataset['features'][train_items]
    columns = np.flatnonzero(train_cat.getnnz(axis=0) >= min_count)
    training, evaluation = train_cat[:, columns], dataset['features'][eval_items][:, columns]
    names = dataset['vocab'][columns]
    if 'content' not in dataset:
        return training, evaluation, names, len(columns)

    train, test = (dataset['content'].iloc[items] for items in (train_items, eval_items))
    train_text, test_text, terms = text_features(train['text'], test['text'], min_count,
                                                config.get('max_text_features', 100))
    numeric_names = train.columns.drop('text')
    train_numbers = train[numeric_names].to_numpy(dtype=float, copy=True)
    test_numbers = test[numeric_names].to_numpy(dtype=float, copy=True)
    observed = np.isfinite(train_numbers)
    train_numbers[~observed] = 0
    test_numbers[~np.isfinite(test_numbers)] = 0
    scale = np.max(np.abs(train_numbers), axis=0, initial=0)
    eligible = (observed.sum(axis=0) >= min_count) & (scale > 0)
    train_numbers = csr_matrix(train_numbers[:, eligible] / scale[eligible])
    test_numbers = csr_matrix(test_numbers[:, eligible] / scale[eligible])
    return (hstack([training, train_numbers, train_text], format='csr'),
            hstack([evaluation, test_numbers, test_text], format='csr'),
            np.asarray([*names, *numeric_names[eligible], *terms], dtype=object), len(columns))
