from source.data_prep.datasets.amazon_reviews import load, prepare_category, urls

CATEGORY = 'Video_Games'
URLS = urls(CATEGORY, '5core')


def prepare(raw_dir, out_dir, params):
    prepare_category(raw_dir, out_dir, params, CATEGORY)
