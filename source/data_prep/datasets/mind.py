import csv
import json
import os

import pandas as pd

from source.data_prep.dataprep import build_features, load_prepared, save_prepared, to_seconds

PARTS = ['train', 'dev']
URLS = {
    f'{part}/{name}': f'https://huggingface.co/datasets/huyva/MIND-small/resolve/main/{part}/{name}'
    for part in PARTS
    for name in ['behaviors.tsv', 'news.tsv']
}
NEWS_COLUMNS = ['item', 'category', 'subcategory', 'title', 'abstract', 'url', 'title_entities', 'abstract_entities']


def entity_ids(*values):
    return [entity['WikidataId'] for value in values if isinstance(value, str) and value for entity in json.loads(value)]


def prepare(raw_dir, out_dir, params):
    behaviors = pd.concat([
        pd.read_csv(os.path.join(raw_dir, part, 'behaviors.tsv'), sep='\t', header=None, names=['impression', 'user', 'time', 'history', 'impressions'])
        for part in PARTS
    ], ignore_index=True)
    behaviors['timestamp'] = to_seconds(pd.to_datetime(behaviors['time'], format='%m/%d/%Y %I:%M:%S %p'))
    clicks = behaviors[['user', 'timestamp']].assign(item=behaviors['impressions'].str.split()).explode('item')
    clicks = clicks[clicks['item'].str.endswith('-1')].assign(item=lambda frame: frame['item'].str[:-2])
    parts = [clicks[['user', 'item', 'timestamp']]]
    if params.get('use_history', True):
        history = behaviors[['user', 'history']].dropna().drop_duplicates()
        history = history.assign(item=history['history'].str.split()).explode('item')
        parts.insert(0, history.assign(timestamp=behaviors['timestamp'].min() - 1)[['user', 'item', 'timestamp']])
    interactions = pd.concat(parts, ignore_index=True)

    news = pd.concat([
        pd.read_csv(os.path.join(raw_dir, part, 'news.tsv'), sep='\t', header=None, names=NEWS_COLUMNS, quoting=csv.QUOTE_NONE)
        for part in PARTS
    ], ignore_index=True).drop_duplicates('item')
    features, vocab = build_features(news['item'], {
        'category': news['category'],
        'subcategory': news['subcategory'],
        'entity': [entity_ids(title, abstract) for title, abstract in zip(news['title_entities'], news['abstract_entities'])],
    }, min_count=params.get('min_count', 2))
    save_prepared(out_dir, {'interactions': interactions, 'features': features, 'items': news['item'].to_numpy(), 'vocab': vocab})


def load(config):
    return load_prepared(config['path'])
