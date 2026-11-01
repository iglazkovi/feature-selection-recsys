import os
import zipfile

import pandas as pd

from source.data_prep.dataprep import bucketize, build_features, load_prepared, save_prepared, split_tokens, to_seconds

URLS = {
    'data_original.zip': 'https://github.com/irsafilo/KION_DATASET/raw/f69775be31fa5779907cf0a92ddedb70037fb5ae/data_original.zip',
}


def prepare(raw_dir, out_dir, params):
    archive = zipfile.ZipFile(os.path.join(raw_dir, 'data_original.zip'))
    interactions = pd.read_csv(archive.open('data_original/interactions.csv'))
    interactions = interactions[interactions['watched_pct'].fillna(0) >= params.get('min_watched_pct', 0)]
    interactions = pd.DataFrame({
        'user': interactions['user_id'],
        'item': interactions['item_id'],
        'timestamp': to_seconds(interactions['last_watch_dt']),
    })
    items = pd.read_csv(archive.open('data_original/items.csv'))
    columns = {
        'content_type': items['content_type'],
        'genre': split_tokens(items['genres'], ','),
        'country': split_tokens(items['countries'], ','),
        'for_kids': items['for_kids'].map({1.0: 'yes', 0.0: 'no'}),
        'age_rating': items['age_rating'],
        'studio': split_tokens(items['studios'], ','),
        'director': split_tokens(items['directors'], ','),
        'actor': split_tokens(items['actors'], ','),
        'decade': bucketize(items['release_year'], list(range(1900, 2031, 10))),
    }
    if params.get('use_keywords', True):
        columns['keyword'] = split_tokens(items['keywords'], ',')
    features, vocab = build_features(items['item_id'], columns, min_count=params.get('min_count', 2))
    save_prepared(out_dir, {'interactions': interactions, 'features': features, 'items': items['item_id'].to_numpy(), 'vocab': vocab})


def load(config):
    return load_prepared(config['path'])
