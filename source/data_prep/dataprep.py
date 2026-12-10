import os
import re
from html import unescape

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
    dataset = {
        'events': events.sort_values(['timestamp', 'item', 'user']).reset_index(drop=True),
        'features': features,
        'vocab': np.asarray(raw['vocab'], dtype=object),
        'user_ids': index['users'],
        'item_ids': index['items'],
        'n_users': len(index['users']),
        'n_items': len(index['items']),
        'has_time': has_time,
    }
    if 'content' in raw:
        dataset['content'] = raw['content'].set_index('item').reindex(index['items']).reset_index(drop=True)
    return dataset


def to_seconds(values):
    return (pd.to_datetime(values).astype('datetime64[ns]').astype(np.int64) // 10**9).astype(np.int64)


def split_tokens(values, sep):
    return values.fillna('').astype(str).str.split(sep).map(lambda tokens: [token.strip() for token in tokens if token.strip()])


def combine_text(*fields):
    parts = (value for field in fields for value in (field if isinstance(field, (list, tuple)) else (field,)))
    text = ' '.join(value for value in parts if isinstance(value, str))
    return ' '.join(re.sub(r'<[^<>]*>', ' ', unescape(text)).split())


def build_features(items, columns):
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
    return matrix, np.asarray(vocab, dtype=object)


def save_prepared(path, interactions, items, categories, *, text, numeric=None):
    os.makedirs(path, exist_ok=True)
    columns = [column for column in ['user', 'item', 'timestamp', 'liked'] if column in interactions]
    interactions = interactions[columns].astype({'user': str, 'item': str})
    features, vocab = build_features(items, categories)
    content = pd.DataFrame({'item': np.asarray(items).astype(str), 'text': list(text)})
    for name, values in (numeric or {}).items():
        content[f'num={name}'] = pd.to_numeric(np.asarray(values), errors='coerce')
    interactions.to_parquet(os.path.join(path, 'interactions.parquet'), index=False)
    save_npz(os.path.join(path, 'features.npz'), features)
    content.to_parquet(os.path.join(path, 'items.parquet'), index=False)
    pd.DataFrame({'feature': vocab.astype(str)}).to_parquet(os.path.join(path, 'vocab.parquet'), index=False)


def load_prepared(path):
    content = pd.read_parquet(os.path.join(path, 'items.parquet'))
    return {
        'interactions': pd.read_parquet(os.path.join(path, 'interactions.parquet')),
        'features': load_npz(os.path.join(path, 'features.npz')),
        'items': content['item'].to_numpy(),
        'content': content,
        'vocab': pd.read_parquet(os.path.join(path, 'vocab.parquet'))['feature'].to_numpy(),
    }
