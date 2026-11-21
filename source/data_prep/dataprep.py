import os

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz, save_npz, vstack


def transform_indices(data, users, items):
    data_index = {}
    for entity, field in zip(['users', 'items'], [users, items]):
        new_index, data_index[entity] = to_numeric_id(data, field)
        data = data.assign(**{f'{field}': new_index})
    return data, data_index


def to_numeric_id(data, field):
    idx_data = data[field].astype("category")
    idx = idx_data.cat.codes
    idx_map = idx_data.cat.categories.rename(field)
    return idx, idx_map


def pcore_filter_iter(data, user_pcore, item_pcore, userid='user', itemid='item'):
    while user_pcore or item_pcore:
        item_check = True
        valid_items = data[itemid].value_counts() >= item_pcore
        if not valid_items.all():
            valid_items_idx = valid_items.index[valid_items]
            data = data.loc[lambda x: x[itemid].isin(valid_items_idx)]
            item_check = False

        user_check = True
        valid_users = data[userid].value_counts() >= user_pcore
        if not valid_users.all():
            valid_users_idx = valid_users.index[valid_users]
            data = data.loc[lambda x: x[userid].isin(valid_users_idx)]
            user_check = False

        if user_check and item_check:
            break
    return data.copy()


def normalize(raw, config=None):
    config = config or {}
    has_time = 'timestamp' in raw['interactions'].columns
    interactions = raw['interactions'] if has_time else raw['interactions'].assign(timestamp=np.arange(len(raw['interactions'])))
    interactions = (
        interactions[['user', 'item', 'timestamp', *(['liked'] if 'liked' in interactions else [])]]
        .sort_values('timestamp', kind='stable')
        .drop_duplicates(['user', 'item'], keep='first')
    )
    filters = config.get('filters') or {}
    interactions = pcore_filter_iter(interactions, filters.get('min_user_interactions', 0), filters.get('min_item_interactions', 0))
    events, index = transform_indices(interactions, 'user', 'item')
    events = events.astype({'user': np.int64, 'item': np.int64, 'timestamp': np.int64})
    features = csr_matrix(raw['features'], dtype=np.float64)
    position = pd.Index(raw['items']).get_indexer(index['items'])
    padded = vstack([features, csr_matrix((1, features.shape[1]))]).tocsr()
    features = padded[np.where(position >= 0, position, features.shape[0])]
    return {
        'events': events.sort_values(['timestamp', 'item', 'user']).reset_index(drop=True),
        'features': features,
        'vocab': np.asarray(raw['vocab'], dtype=object),
        'user_ids': index['users'],
        'item_ids': index['items'],
        'n_users': len(index['users']),
        'n_items': len(index['items']),
        'has_time': has_time,
    }


def to_seconds(values):
    return (pd.to_datetime(values).astype('datetime64[ns]').astype(np.int64) // 10**9).astype(np.int64)


def split_tokens(values, sep):
    return values.fillna('').astype(str).str.split(sep).map(lambda tokens: [token.strip() for token in tokens if token.strip()])


def bucketize(values, edges):
    values = pd.to_numeric(values, errors='coerce')
    labels = [f'{left}-{right}' for left, right in zip(edges[:-1], edges[1:])]
    return pd.cut(values, bins=edges, labels=labels, right=False).astype(object).where(lambda x: x.notna(), None)


def build_features(items, columns, min_count=2):
    rows, tokens = [], []
    positions = np.arange(len(items))
    for name, values in columns.items():
        exploded = pd.Series(list(values), index=positions).explode().dropna()
        exploded = exploded[exploded.astype(str).str.strip() != '']
        rows.append(exploded.index.to_numpy())
        tokens.append((name + '=' + exploded.astype(str).str.strip()).to_numpy())
    rows = np.concatenate(rows) if rows else np.empty(0, dtype=np.int64)
    codes, vocab = pd.factorize(np.concatenate(tokens) if tokens else np.empty(0, dtype=object))
    matrix = csr_matrix((np.ones(len(rows)), (rows, codes)), shape=(len(items), len(vocab)))
    matrix.sum_duplicates()
    matrix.data[:] = 1.0
    keep = np.asarray(matrix.getnnz(axis=0)) >= min_count
    return matrix[:, keep].tocsr(), np.asarray(vocab, dtype=object)[keep]


def save_prepared(path, raw):
    os.makedirs(path, exist_ok=True)
    columns = [column for column in ['user', 'item', 'timestamp', 'liked'] if column in raw['interactions'].columns]
    interactions = raw['interactions'][columns].astype({'user': str, 'item': str})
    interactions.to_parquet(os.path.join(path, 'interactions.parquet'), index=False)
    save_npz(os.path.join(path, 'features.npz'), csr_matrix(raw['features']))
    pd.DataFrame({'item': np.asarray(raw['items']).astype(str)}).to_parquet(os.path.join(path, 'items.parquet'), index=False)
    pd.DataFrame({'feature': np.asarray(raw['vocab']).astype(str)}).to_parquet(os.path.join(path, 'vocab.parquet'), index=False)


def load_prepared(path):
    return {
        'interactions': pd.read_parquet(os.path.join(path, 'interactions.parquet')),
        'features': load_npz(os.path.join(path, 'features.npz')),
        'items': pd.read_parquet(os.path.join(path, 'items.parquet'))['item'].to_numpy(),
        'vocab': pd.read_parquet(os.path.join(path, 'vocab.parquet'))['feature'].to_numpy(),
    }
