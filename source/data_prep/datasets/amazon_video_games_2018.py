import gzip
import json
import os

import numpy as np
import pandas as pd

from source.data_prep.dataprep import combine_text, load_prepared, save_prepared
from source.data_prep.datasets.amazon_reviews import catalog_price

URLS = {
    'Video_Games_5.json.gz': 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFilesSmall/Video_Games_5.json.gz',
    'meta_Video_Games.json.gz': 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/meta_Video_Games.json.gz',
}


def read_lines(path):
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            yield json.loads(line)


def clean_brand(brand):
    brand = (brand or '').replace('by\n    \n    ', '').strip()
    return np.nan if brand == '' or 'unknown' in brand.lower() else brand


def clean_categories(categories):
    tokens = [token.strip() for token in categories or []]
    return [token for token in tokens if token and len(token) < 50 and '<' not in token and '&' not in token]


def prepare(raw_dir, out_dir, params):
    interactions = pd.DataFrame(
        [(row['reviewerID'], row['asin'], row['unixReviewTime'], float(row.get('overall') or 0) >= 4) for row in read_lines(os.path.join(raw_dir, 'Video_Games_5.json.gz'))],
        columns=['user', 'item', 'timestamp', 'liked'],
    )
    known_items = set(interactions['item'])
    meta = pd.DataFrame(
        [
            (row['asin'], clean_brand(row.get('brand')), clean_categories(row.get('category')),
             combine_text(row.get('title'), row.get('description'), row.get('feature')), catalog_price(row.get('price')))
            for row in read_lines(os.path.join(raw_dir, 'meta_Video_Games.json.gz'))
            if row.get('asin') in known_items
        ],
        columns=['item', 'brand', 'category', 'text', 'price'],
    ).drop_duplicates('item')
    save_prepared(out_dir, interactions, meta['item'], {'brand': meta['brand'], 'category': meta['category']},
                  text=meta['text'], numeric={'price': meta['price']})


def load(config):
    return load_prepared(config['path'])
