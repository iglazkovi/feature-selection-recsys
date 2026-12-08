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
    with open(path, encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    selections = pd.DataFrame(rows)
    results_path = os.path.join(os.path.dirname(path), 'results.csv')
    if 'selection_seconds' not in selections and os.path.isfile(results_path):
        keys = ['window', 'percentile', 'selection', 'model']
        timing = 'fs_compute_seconds'
        columns = pd.read_csv(results_path, nrows=0).columns
        if timing in columns and set(keys).issubset(columns) and set(keys).issubset(selections):
            times = pd.read_csv(results_path, usecols=[*keys, timing]).drop_duplicates(keys)
            selections = selections.merge(times.rename(columns={timing: 'selection_seconds'}), on=keys, how='left')
    return selections.drop_duplicates(['model', 'window', 'percentile', 'selection']).reset_index(drop=True)


def stability(selections):
    rows = []
    for (model, percentile, selection), group in selections.groupby(['model', 'percentile', 'selection']):
        rows.append({'model': model, 'percentile': percentile, 'selection': selection, 'n_windows': len(group), **pairwise_stability(group['features'])})
    return pd.DataFrame(rows)


def overlap(selections):
    rows = []
    for (model, window, percentile), group in selections.groupby(['model', 'window', 'percentile']):
        for (_, left), (_, right) in combinations(group.iterrows(), 2):
            if len(left['features']) != len(right['features']) or not left['features']:
                continue
            rows.append({
                'model': model,
                'window': window,
                'percentile': percentile,
                'left': left['selection'],
                'right': right['selection'],
                'left_seconds': left.get('selection_seconds'),
                'right_seconds': right.get('selection_seconds'),
                **overlap_statistics(left['features'], right['features'], int(left['n_features'])),
            })
    columns = ['model', 'window', 'percentile', 'left', 'right', 'left_seconds', 'right_seconds',
               *overlap_statistics([], [], 0)]
    table = pd.DataFrame(rows, columns=columns)
    for offset, column in enumerate(('left_seconds', 'right_seconds'), start=1):
        if column in table:
            values = table.pop(column)
            table.insert(table.columns.get_loc('intersection') + offset, column, values)
    return table


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Stability of selected features across windows and overlap between selection methods.')
    parser.add_argument('result_dir', type=str, help='directory with selections.jsonl')
    return parser.parse_args(argv)


def save_analysis(result_dir, verbose=False):
    selections = read_selections(os.path.join(result_dir, 'selections.jsonl'))
    with pd.option_context('display.width', 200, 'display.max_columns', None):
        for name, table in [('selection_stability', stability(selections)), ('selection_overlap', overlap(selections))]:
            table.to_csv(os.path.join(result_dir, f'{name}.csv'), index=False)
            if verbose:
                print(name)
                print(table.round(4).to_string(index=False) if not table.empty else '  not enough selections to compare')


if __name__ == '__main__':
    save_analysis(parse_args().result_dir, verbose=True)
