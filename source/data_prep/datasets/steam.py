import ast
import gzip
import os
import re
from array import array

import numpy as np
import pandas as pd

from source.data_prep.dataprep import bucketize, build_features, load_prepared, save_prepared, split_tokens, to_seconds

BASE_URL = 'https://mcauleylab.ucsd.edu/public_datasets/data/steam'
URLS = {name: f'{BASE_URL}/{name}' for name in ['steam_reviews.json.gz', 'steam_games.json.gz']}
USER = re.compile(r"u?'username': (u?'(?:[^'\\]|\\.)*'|u?\"(?:[^\"\\]|\\.)*\")")
PRODUCT = re.compile(r"u?'product_id': u?'(\d+)'")
DATE = re.compile(r"u?'date': u?'(\d{4}-\d{2}-\d{2})'")


def read_reviews(path):
    user_index = {}
    users, items, dates = array('q'), array('q'), []
    liked = bytearray()
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            user, product, date = USER.search(line), PRODUCT.search(line), DATE.search(line)
            if user is None or product is None or date is None:
                continue
            users.append(user_index.setdefault(user.group(1), len(user_index)))
            items.append(int(product.group(1)))
            dates.append(date.group(1))
            liked.append(ast.literal_eval(line).get('recommended') is True)
    return pd.DataFrame({
        'user': np.frombuffer(users, dtype=np.int64),
        'item': np.frombuffer(items, dtype=np.int64),
        'liked': np.frombuffer(liked, dtype=bool),
        'timestamp': to_seconds(pd.Series(dates)).to_numpy(),
    })


def price_value(price):
    return 0.0 if isinstance(price, str) and 'free' in price.lower() else pd.to_numeric(price, errors='coerce')


def read_games(path, include_tags):
    rows = []
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            row = ast.literal_eval(line)
            if 'id' not in row:
                continue
            rows.append({
                'item': int(row['id']),
                'genre': row.get('genres', []),
                'spec': row.get('specs', []),
                'tag': row.get('tags', []) if include_tags else [],
                'developer': row.get('developer'),
                'publisher': row.get('publisher'),
                'early_access': 'yes' if row.get('early_access') else 'no',
                'price': price_value(row.get('price')),
            })
    return pd.DataFrame(rows).drop_duplicates('item')


def prepare(raw_dir, out_dir, params):
    interactions = read_reviews(os.path.join(raw_dir, 'steam_reviews.json.gz'))
    games = read_games(os.path.join(raw_dir, 'steam_games.json.gz'), params.get('include_tags', False))
    features, vocab = build_features(games['item'], {
        'genre': games['genre'],
        'spec': games['spec'],
        'tag': games['tag'],
        'developer': split_tokens(games['developer'], ','),
        'publisher': split_tokens(games['publisher'], ','),
        'early_access': games['early_access'],
        'price': bucketize(games['price'], [0, 0.01, 5, 10, 20, 40, 100000]),
    }, min_count=params.get('min_count', 2))
    save_prepared(out_dir, {'interactions': interactions, 'features': features, 'items': games['item'].to_numpy(), 'vocab': vocab})


def load(config):
    return load_prepared(config['path'])
