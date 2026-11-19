import argparse
import os
import sys
import traceback

try:
    import libcontext
except ModuleNotFoundError:
    from scripts import libcontext

import coldstart
from source.algo.coldstart.registry import MODEL_SPECS
from source.data_prep.data_loader import LOADERS

PERCENTILES = [0.02, 0.05, 0.1, 0.2, 0.5]


def prepared_datasets(names, dataset_path):
    sizes = {}
    for name in names:
        path = os.path.join(dataset_path, name, 'interactions.parquet')
        if os.path.isfile(path):
            sizes[name] = os.path.getsize(path)
        else:
            print(f'{name}: skipped, not prepared')
    return sorted(sizes, key=sizes.get)


def run_full(args):
    failed = []
    datasets = prepared_datasets(args.datasets or LOADERS, args.dataset_path)
    for dataset in datasets:
        namespace = coldstart.parse_args([
            '--exp_name', args.exp_name,
            '--dataset', dataset,
            '--dataset_path', args.dataset_path,
            '--split', 'temporal',
            '--time_split', args.time_split,
            '--models', *MODEL_SPECS,
            '--selection', *coldstart.get_selection_dict(),
            '--percentiles', *[str(percentile) for percentile in args.percentiles],
            '--n_trials', str(args.n_trials),
        ])
        if args.resume and os.path.isfile(os.path.join(coldstart.output_directory(namespace), 'results.csv')):
            print(f'{dataset}: skipped, results exist')
            continue
        print(f'{dataset}: running')
        try:
            coldstart.main(namespace)
        except Exception:
            traceback.print_exc()
            failed.append(dataset)
    if failed:
        sys.exit(f'Failed datasets: {", ".join(failed)}. Fix the cause and run the command again with --resume.')
    print(f'done: {len(datasets)} datasets. Build the plots with: python scripts/plot_results.py results/{args.exp_name}')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Run all models and selectors on all prepared datasets with the temporal split.')
    parser.add_argument('--exp_name', type=str, default='full')
    parser.add_argument('--datasets', nargs='+', type=str, choices=sorted(LOADERS), default=None, help='all prepared datasets by default')
    parser.add_argument('--dataset_path', type=str, default='data')
    parser.add_argument('--time_split', type=str, default='all_remaining', choices=['all_remaining', 'next_one', 'fixed_holdout'])
    parser.add_argument('--percentiles', nargs='+', type=float, default=PERCENTILES)
    parser.add_argument('--n_trials', type=int, default=5)
    parser.add_argument('--resume', action='store_true', help='skip datasets that already have results')
    return parser.parse_args(argv)


if __name__ == '__main__':
    run_full(parse_args())
