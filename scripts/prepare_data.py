import argparse
import http.client
import os
import shutil
import sys
import time
import urllib.error
import urllib.request

try:
    import libcontext
except ModuleNotFoundError:
    from scripts import libcontext

from coldstart import PROJECT_ROOT, load_yaml
from source.data_prep.data_loader import LOADERS, get_loader


MAX_ATTEMPTS = 5
RETRY_DELAY_SECONDS = 5
TIMEOUT_SECONDS = 60
CHUNK_SIZE = 1024 * 1024
RETRYABLE_HTTP_CODES = {408, 416, 425, 429, 500, 502, 503, 504}


def fetch(url, part_path):
    position = os.path.getsize(part_path) if os.path.isfile(part_path) else 0
    headers = {'Range': f'bytes={position}-'} if position else {}
    try:
        response = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=TIMEOUT_SECONDS)
    except urllib.error.HTTPError as error:
        if error.code == 416:
            if error.headers.get('Content-Range', '').rpartition('/')[2] == str(position):
                return
            os.remove(part_path)
        raise
    with response:
        resumed = response.status == 206
        length = response.headers.get('Content-Length')
        expected = int(length) + (position if resumed else 0) if length is not None else None
        with open(part_path, 'ab' if resumed else 'wb') as stream:
            shutil.copyfileobj(response, stream, CHUNK_SIZE)
    size = os.path.getsize(part_path)
    if expected is not None and size != expected:
        raise ConnectionError(f'received {size} of {expected} bytes')


def fetch_with_retries(url, part_path):
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return fetch(url, part_path)
        except (OSError, http.client.HTTPException) as error:
            permanent = isinstance(error, urllib.error.HTTPError) and error.code not in RETRYABLE_HTTP_CODES
            if permanent or attempt == MAX_ATTEMPTS:
                sys.exit(f'Failed to download {url}: {error}. Run the command again to resume.')
            print(f'download interrupted ({error}), retrying in {RETRY_DELAY_SECONDS} s, attempt {attempt + 1} of {MAX_ATTEMPTS}')
            time.sleep(RETRY_DELAY_SECONDS)


def download(urls, raw_dir):
    for filename, url in urls.items():
        path = os.path.join(raw_dir, filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.isfile(path):
            print(f'{filename} already downloaded')
            continue
        print(f'downloading {url}')
        fetch_with_retries(url, path + '.part')
        os.replace(path + '.part', path)


def prepare_dataset(dataset, dataset_path, config_path):
    loader = get_loader(dataset)
    dataset_config = load_yaml(os.path.join(config_path, 'datasets', f'{dataset}.yml'), default={})
    out_dir = os.path.join(dataset_path, dataset)
    raw_dir = os.path.join(out_dir, 'raw')
    os.makedirs(raw_dir, exist_ok=True)
    download(loader.URLS, raw_dir)
    missing = [name for name in getattr(loader, 'REQUIRED', []) if not os.path.isfile(os.path.join(raw_dir, name))]
    if missing:
        sys.exit(loader.MANUAL.format(raw_dir=raw_dir))
    loader.prepare(raw_dir, out_dir, dataset_config.get('prepare') or {})
    print(f'prepared {out_dir}')


def prepare_all(dataset_path, config_path):
    failed = []
    for dataset in LOADERS:
        if not get_loader(dataset).URLS:
            print(f'{dataset}: skipped, requires a manual download')
            continue
        try:
            prepare_dataset(dataset, dataset_path, config_path)
        except SystemExit as error:
            print(error)
            failed.append(dataset)
    if failed:
        sys.exit(f'Failed datasets: {", ".join(failed)}. Run the command again to resume.')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Download and prepare a dataset.')
    parser.add_argument('dataset', type=str, choices=[*sorted(LOADERS), 'all'], help='dataset name, or all for every dataset with automatic download')
    parser.add_argument('--dataset_path', type=str, default='data')
    parser.add_argument('--config_path', type=str, default=os.path.join(PROJECT_ROOT, 'scripts', 'configs'))
    return parser.parse_args(argv)


if __name__ == '__main__':
    args = parse_args()
    if args.dataset == 'all':
        prepare_all(args.dataset_path, args.config_path)
    else:
        prepare_dataset(args.dataset, args.dataset_path, args.config_path)
