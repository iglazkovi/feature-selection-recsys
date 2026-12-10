import gzip
import json
from pathlib import Path

import pandas as pd

from source.data_prep.dataprep import combine_text, load_prepared, save_prepared


BASE_URL = 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023'


def urls(category, core, ratings_file=None):
    return {
        (ratings_file or f'{category}.csv.gz'): f'{BASE_URL}/benchmark/{core}/rating_only/{category}.csv.gz',
        f'meta_{category}.jsonl.gz': f'{BASE_URL}/raw/meta_categories/meta_{category}.jsonl.gz',
    }


def catalog_price(value):
    return value.strip().removeprefix('$').replace(',', '') if isinstance(value, str) else value


def prepare_category(raw_dir, out_dir, params, category, ratings_file=None, release='2023'):
    raw_dir = Path(raw_dir)
    interactions = pd.read_csv(raw_dir / (ratings_file or f'{category}.csv.gz'), dtype={'user_id': str, 'parent_asin': str},
                               usecols=['user_id', 'parent_asin', 'timestamp', 'rating'], keep_default_na=False)
    interactions = interactions.rename(columns={'user_id': 'user', 'parent_asin': 'item'})
    interactions['timestamp'] = interactions['timestamp'] // 1000
    interactions['liked'] = interactions.pop('rating') >= 4
    known_items = set(interactions['item'])
    records = []
    with gzip.open(raw_dir / f'meta_{category}.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            item = row['parent_asin']
            if item in known_items:
                brand = (row.get('details') or {}).get('Brand')
                text = combine_text(row.get('title'), row.get('description'), row.get('features'))
                records.append((item, row.get('store'), brand, row.get('categories') or [], text,
                                catalog_price(row.get('price'))))
    meta = pd.DataFrame(records, columns=['item', 'store', 'brand', 'category', 'text', 'price']).drop_duplicates('item')
    save_prepared(out_dir, interactions, meta['item'], {key: meta[key] for key in ['store', 'brand', 'category']},
                  text=meta['text'], numeric={'price': meta['price']})
    (Path(out_dir) / 'release.txt').write_text(release + '\n', encoding='utf-8')


def load(config):
    path = Path(config['path'])
    release = path / 'release.txt'
    dataset = config['name']
    expected = '2023-5core' if dataset == 'amazon_beauty' else '2023'
    if not release.is_file() or release.read_text(encoding='utf-8').strip() != expected:
        raise ValueError(f'Amazon Reviews 2023 data required. Run python scripts/prepare_data.py {dataset} '
                         f'--dataset_path "{path.parent.parent}".')
    return load_prepared(path)
