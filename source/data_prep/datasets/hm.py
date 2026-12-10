import os

import pandas as pd

from source.data_prep.dataprep import combine_text, load_prepared, save_prepared, to_seconds

URLS = {}
MANUAL = (
    'H&M is distributed only through Kaggle. Accept the competition rules at '
    'https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/rules '
    'and put articles.csv and transactions_train.csv into {raw_dir}, for example with '
    '`kaggle competitions download -c h-and-m-personalized-fashion-recommendations -f <file> -p {raw_dir}`.'
)
REQUIRED = ['articles.csv', 'transactions_train.csv']
ARTICLE_COLUMNS = [
    'product_type_name', 'product_group_name', 'graphical_appearance_name', 'colour_group_name',
    'perceived_colour_value_name', 'perceived_colour_master_name', 'department_name', 'index_name',
    'index_group_name', 'section_name', 'garment_group_name',
]


def prepare(raw_dir, out_dir, params):
    transactions = pd.read_csv(
        os.path.join(raw_dir, 'transactions_train.csv'),
        usecols=['t_dat', 'customer_id', 'article_id'],
        dtype={'customer_id': 'category', 'article_id': 'int64'},
    )
    since = params.get('since')
    if since is not None:
        transactions = transactions[transactions['t_dat'] >= since]
    interactions = pd.DataFrame({
        'user': transactions['customer_id'].cat.codes,
        'item': transactions['article_id'],
        'timestamp': to_seconds(transactions['t_dat']),
    })
    text_columns = ['prod_name', 'detail_desc']
    articles = pd.read_csv(os.path.join(raw_dir, 'articles.csv'), usecols=['article_id', *ARTICLE_COLUMNS, *text_columns])
    categories = {column.removesuffix('_name'): articles[column] for column in ARTICLE_COLUMNS}
    text = (combine_text(*fields) for fields in articles[text_columns].itertuples(index=False, name=None))
    save_prepared(out_dir, interactions, articles['article_id'], categories, text=text)


def load(config):
    return load_prepared(config['path'])
