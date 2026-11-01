import os
from importlib import import_module

from source.data_prep.dataprep import normalize

LOADERS = {
    'amazon_video_games': 'source.data_prep.datasets.amazon_video_games',
    'ebnerd': 'source.data_prep.datasets.ebnerd',
    'mind': 'source.data_prep.datasets.mind',
    'goodreads_crime': 'source.data_prep.datasets.goodreads_crime',
    'hm': 'source.data_prep.datasets.hm',
    'kion': 'source.data_prep.datasets.kion',
    'steam': 'source.data_prep.datasets.steam',
    'beeradvocate': 'source.data_prep.datasets.beeradvocate',
}


def get_loader(dataset_name):
    if dataset_name not in LOADERS:
        raise ValueError(f'Invalid dataset name. Possible variants: {sorted(LOADERS)}, got {dataset_name}')
    return import_module(LOADERS[dataset_name])


def load_dataset(dataset_name, data_path, config=None):
    config = {**(config or {}), 'path': os.path.join(data_path, dataset_name)}
    return normalize(get_loader(dataset_name).load(config), config)
