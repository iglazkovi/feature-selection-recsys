import argparse
import json
import os
from itertools import combinations

import pandas as pd

try:
    import libcontext
except ModuleNotFoundError:
    from scripts import libcontext

from source.analysis.selected_features import overlap_statistics, pairwise_stability


def read_selections(path):
    with open(path) as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    return pd.DataFrame(rows).drop_duplicates(['window', 'percentile', 'selection']).reset_index(drop=True)


def stability(selections):
    rows = []
    for (percentile, selection), group in selections.groupby(['percentile', 'selection']):
        rows.append({'percentile': percentile, 'selection': selection, 'n_windows': len(group), **pairwise_stability(group['features'])})
    return pd.DataFrame(rows)


def overlap(selections):
    rows = []
    for (window, percentile), group in selections.groupby(['window', 'percentile']):
        for (_, left), (_, right) in combinations(group.iterrows(), 2):
            if len(left['features']) != len(right['features']) or not left['features']:
                continue
            rows.append({
                'window': window,
                'percentile': percentile,
                'left': left['selection'],
                'right': right['selection'],
                **overlap_statistics(left['features'], right['features'], int(left['n_features'])),
            })
    return pd.DataFrame(rows)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Stability of selected features across windows and overlap between selection methods.')
    parser.add_argument('result_dir', type=str, help='directory with selections.jsonl')
    return parser.parse_args(argv)


if __name__ == '__main__':
    args = parse_args()
    selections = read_selections(os.path.join(args.result_dir, 'selections.jsonl'))
    with pd.option_context('display.width', 200, 'display.max_columns', None):
        for name, table in [('selection_stability', stability(selections)), ('selection_overlap', overlap(selections))]:
            table.to_csv(os.path.join(args.result_dir, f'{name}.csv'), index=False)
            print(name)
            print(table.round(4).to_string(index=False) if not table.empty else '  not enough selections to compare')
