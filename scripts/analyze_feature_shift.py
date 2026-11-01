import argparse
import os

import pandas as pd

try:
    import libcontext
except ModuleNotFoundError:
    from scripts import libcontext

from coldstart import parse_args as parse_coldstart_args
from coldstart import prepare_windows
from source.analysis.feature_shift import window_feature_shift


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Shift of item features between training and cold items for every window.')
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--split', type=str, default='temporal', choices=['temporal', 'random'])
    parser.add_argument('--dataset_path', type=str, default='data')
    parser.add_argument('--output', type=str, default=None)
    return parser.parse_args(argv)


if __name__ == '__main__':
    args = parse_args()
    namespace = parse_coldstart_args(['--dataset', args.dataset, '--split', args.split, '--dataset_path', args.dataset_path])
    _, dataset, windows = prepare_windows(namespace)
    shift = pd.DataFrame(window_feature_shift(dataset, windows))
    output = args.output or os.path.join(namespace.result_path, 'feature_shift', f'{args.dataset}_{args.split}.csv')
    os.makedirs(os.path.dirname(output), exist_ok=True)
    shift.to_csv(output, index=False)
    columns = ['window', 'stage', 'cold_items', 'features_shared', 'features_cold_only', 'features_train_only',
               'cold_items_with_cold_only_feature', 'cold_items_without_features_kept', 'js_divergence']
    with pd.option_context('display.width', 200, 'display.max_columns', None):
        print(shift[columns].round(4).to_string(index=False))
    print(f'saved to {output}')
