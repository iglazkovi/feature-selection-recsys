import calendar
import gzip
import json
import os
from array import array

import numpy as np
import pandas as pd

from source.data_prep.dataprep import bucketize, build_features, load_prepared, save_prepared

BASE_URL = 'https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre'
INTERACTIONS = 'goodreads_interactions_mystery_thriller_crime.json.gz'
BOOKS = 'goodreads_books_mystery_thriller_crime.json.gz'
URLS = {name: f'{BASE_URL}/{name}' for name in [INTERACTIONS, BOOKS]}
MONTHS = {name: number for number, name in enumerate(calendar.month_abbr) if name}


def parse_date(value):
    _, month, day, clock, offset, year = value.split()
    hours, minutes, seconds = clock.split(':')
    shift = (int(offset[1:3]) * 3600 + int(offset[3:5]) * 60) * (1 if offset[0] == '+' else -1)
    return calendar.timegm((int(year), MONTHS[month], int(day), int(hours), int(minutes), int(seconds))) - shift


def read_interactions(path, only_read):
    user_index = {}
    users, items, timestamps = array('q'), array('q'), array('q')
    liked = bytearray()
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            if only_read and not row['is_read']:
                continue
            users.append(user_index.setdefault(row['user_id'], len(user_index)))
            items.append(int(row['book_id']))
            liked.append(int(row.get('rating') or 0) >= 4)
            timestamps.append(parse_date(row['date_added']))
    return pd.DataFrame({'user': np.frombuffer(users, dtype=np.int64), 'item': np.frombuffer(items, dtype=np.int64), 'timestamp': np.frombuffer(timestamps, dtype=np.int64), 'liked': np.frombuffer(liked, dtype=bool)})


def read_books(path):
    rows = []
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            rows.append({
                'item': int(row['book_id']),
                'author': [author['author_id'] for author in row.get('authors', [])],
                'publisher': row.get('publisher') or None,
                'language': row.get('language_code') or None,
                'format': row.get('format') or None,
                'ebook': row.get('is_ebook') or None,
                'series': row.get('series', []),
                'year': row.get('publication_year') or None,
                'pages': row.get('num_pages') or None,
            })
    return pd.DataFrame(rows).drop_duplicates('item')


def prepare(raw_dir, out_dir, params):
    interactions = read_interactions(os.path.join(raw_dir, INTERACTIONS), params.get('only_read', True))
    start = pd.Timestamp(params.get('start', '2007-01-01')).timestamp()
    end = pd.Timestamp(params.get('end', '2018-01-01')).timestamp()
    interactions = interactions[(interactions['timestamp'] >= start) & (interactions['timestamp'] < end)]
    books = read_books(os.path.join(raw_dir, BOOKS))
    features, vocab = build_features(books['item'], {
        'author': books['author'],
        'publisher': books['publisher'],
        'language': books['language'],
        'format': books['format'],
        'ebook': books['ebook'],
        'series': books['series'],
        'decade': bucketize(books['year'], list(range(1800, 2031, 10))),
        'pages': bucketize(books['pages'], [0, 100, 200, 300, 400, 500, 700, 1000, 100000]),
    }, min_count=params.get('min_count', 2))
    save_prepared(out_dir, {'interactions': interactions, 'features': features, 'items': books['item'].to_numpy(), 'vocab': vocab})


def load(config):
    return load_prepared(config['path'])
