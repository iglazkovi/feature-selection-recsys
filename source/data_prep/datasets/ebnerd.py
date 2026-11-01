import io
import os
import zipfile

import pandas as pd

from source.data_prep.dataprep import build_features, load_prepared, save_prepared, to_seconds

URLS = {
    'ebnerd_small.zip': 'https://ebnerd-dataset.s3.eu-west-1.amazonaws.com/ebnerd_small.zip',
}


def read_parquet(archive, name):
    return pd.read_parquet(io.BytesIO(archive.read(name)))


def prepare(raw_dir, out_dir, params):
    archive = zipfile.ZipFile(os.path.join(raw_dir, params.get('archive', 'ebnerd_small.zip')))
    parts = []
    for split in ['train', 'validation']:
        behaviors = read_parquet(archive, f'{split}/behaviors.parquet')[['user_id', 'impression_time', 'article_ids_clicked']]
        parts.append(behaviors.explode('article_ids_clicked').set_axis(['user', 'timestamp', 'item'], axis=1))
        if params.get('use_history', True):
            history = read_parquet(archive, f'{split}/history.parquet')[['user_id', 'impression_time_fixed', 'article_id_fixed']]
            parts.append(history.explode(['impression_time_fixed', 'article_id_fixed']).set_axis(['user', 'timestamp', 'item'], axis=1))
    interactions = pd.concat(parts, ignore_index=True).dropna()
    interactions = interactions.assign(item=interactions['item'].astype('int64'), timestamp=to_seconds(interactions['timestamp']))

    articles = read_parquet(archive, 'articles.parquet')
    features, vocab = build_features(articles['article_id'], {
        'category': articles['category_str'],
        'subcategory': articles['subcategory'],
        'topic': articles['topics'],
        'entity': articles['entity_groups'],
        'ner': articles['ner_clusters'],
        'type': articles['article_type'],
        'sentiment': articles['sentiment_label'],
        'premium': articles['premium'].map({True: 'yes', False: 'no'}),
    }, min_count=params.get('min_count', 2))
    save_prepared(out_dir, {'interactions': interactions, 'features': features, 'items': articles['article_id'].to_numpy(), 'vocab': vocab})


def load(config):
    return load_prepared(config['path'])
