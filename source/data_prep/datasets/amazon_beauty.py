from source.data_prep.datasets.amazon_reviews import load, prepare_category, urls

CATEGORY = 'All_Beauty'
RATINGS_FILE = 'All_Beauty_5core.csv.gz'
URLS = urls(CATEGORY, '5core', RATINGS_FILE)


def prepare(raw_dir, out_dir, params):
    prepare_category(raw_dir, out_dir, params, CATEGORY, ratings_file=RATINGS_FILE, release='2023-5core')
