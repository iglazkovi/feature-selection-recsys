import ast
import gzip
import os

import pandas as pd

from source.data_prep.dataprep import bucketize, build_features, load_prepared, save_prepared

URLS = {
    'beeradvocate.json.gz': 'https://mcauleylab.ucsd.edu/public_datasets/data/beer/beeradvocate.json.gz',
}


def parse_review(line):
    cut = line.find(", 'review/text'")
    return ast.literal_eval(line[:cut] + '}' if cut >= 0 else line)


def prepare(raw_dir, out_dir, params):
    reviews, beers = [], {}
    with gzip.open(os.path.join(raw_dir, 'beeradvocate.json.gz'), 'rt') as stream:
        for line in stream:
            row = parse_review(line)
            if 'beer/beerId' not in row or 'review/time' not in row:
                continue
            reviews.append((row.get('review/profileName'), row['beer/beerId'], int(row['review/time']), float(row.get('review/overall') or 0) >= 4))
            beers.setdefault(row['beer/beerId'], (row.get('beer/brewerId'), row.get('beer/style'), row.get('beer/ABV')))
    interactions = pd.DataFrame(reviews, columns=['user', 'item', 'timestamp', 'liked']).dropna()
    items = pd.DataFrame([(item, *values) for item, values in beers.items()], columns=['item', 'brewer', 'style', 'abv'])
    features, vocab = build_features(items['item'], {
        'brewer': items['brewer'],
        'style': items['style'],
        'abv': bucketize(items['abv'], [0, 4, 5, 6, 7, 8, 10, 12, 100]),
    }, min_count=params.get('min_count', 2))
    save_prepared(out_dir, {'interactions': interactions, 'features': features, 'items': items['item'].to_numpy(), 'vocab': vocab})


def load(config):
    return load_prepared(config['path'])
