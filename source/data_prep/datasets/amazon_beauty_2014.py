import ast
import gzip
from pathlib import Path

import pandas as pd

from source.data_prep.dataprep import combine_text, load_prepared, save_prepared
from source.data_prep.datasets.amazon_reviews import catalog_price
from source.data_prep.datasets.amazon_video_games_2018 import clean_brand, clean_categories, read_lines

BASE = 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon/categoryFiles'
URLS = {name: f'{BASE}/{name}' for name in ('reviews_Beauty_5.json.gz', 'meta_Beauty.json.gz')}


def prepare(raw_dir, out_dir, params):
    raw_dir = Path(raw_dir)
    interactions = pd.DataFrame(
        [(row['reviewerID'], row['asin'], row['unixReviewTime'], row['overall'] >= 4)
         for row in read_lines(raw_dir / 'reviews_Beauty_5.json.gz')],
        columns=['user', 'item', 'timestamp', 'liked'])
    known = set(interactions['item'])
    records = []
    with gzip.open(raw_dir / 'meta_Beauty.json.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = ast.literal_eval(line)
            if row['asin'] in known:
                categories = [value for path in row.get('categories', []) for value in path]
                records.append((row['asin'], clean_brand(row.get('brand')), clean_categories(categories),
                                combine_text(row.get('title'), row.get('description')), catalog_price(row.get('price'))))
    meta = pd.DataFrame(records, columns=['item', 'brand', 'category', 'text', 'price']).drop_duplicates('item')
    save_prepared(out_dir, interactions, meta['item'], {'brand': meta['brand'], 'category': meta['category']},
                  text=meta['text'], numeric={'price': meta['price']})


def load(config):
    return load_prepared(config['path'])
