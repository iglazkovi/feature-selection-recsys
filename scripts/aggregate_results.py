import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

KEYS = ['scope', 'percentile', 'selection', 'model', 'step']


def aggregate(results, confidence=0.95):
    metrics = [column for column in results.columns if '@' in column]
    keys = [key for key in KEYS if key in results.columns]
    rows = []
    for key, group in results.groupby(keys, sort=True):
        row = dict(zip(keys, key))
        row['n_windows'] = len(group)
        for metric in metrics:
            values = group[metric].dropna().to_numpy(dtype=np.float64)
            if not len(values):
                for suffix in ('', '_ci', '_min', '_max'):
                    row[metric + suffix] = np.nan
                continue
            half_width = 0.0
            if len(values) > 1:
                half_width = stats.t.ppf((1 + confidence) / 2, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
            row[metric] = values.mean()
            row[f'{metric}_ci'] = half_width
            row[f'{metric}_min'] = values.min()
            row[f'{metric}_max'] = values.max()
        rows.append(row)
    return pd.DataFrame(rows)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Mean and confidence interval of metrics over windows.')
    parser.add_argument('result_dir', type=str, help='directory with results.csv')
    parser.add_argument('--confidence', type=float, default=0.95)
    return parser.parse_args(argv)


if __name__ == '__main__':
    args = parse_args()
    results = pd.read_csv(os.path.join(args.result_dir, 'results.csv'))
    grouped = results.get('scope', pd.Series('', index=results.index)).isin(['popular', 'median', 'niche'])
    summary = aggregate(results.loc[~grouped], args.confidence)
    if grouped.any():
        user_summary = aggregate(results.loc[grouped], args.confidence).rename(columns={'scope': 'user_group'})
        path = os.path.join(args.result_dir, 'summary_user_groups.csv')
        user_summary.to_csv(path, index=False)
        print(f'saved {path}')
    else:
        print('No user-group metrics in results.csv. Run the experiment with user-group evaluation to generate summary_user_groups.csv.')
    summary.to_csv(os.path.join(args.result_dir, 'summary.csv'), index=False)
    view = summary[summary['scope'] == 'overall'] if 'scope' in summary else summary
    columns = [column for column in view.columns if column in KEYS or column in ('n_windows', 'HR@10', 'NDCG@10', 'NDCG@10_ci', 'COV@10')]
    with pd.option_context('display.width', 200, 'display.max_columns', None):
        print(view[columns].round(4).to_string(index=False))
    print(f"saved {os.path.join(args.result_dir, 'summary.csv')}")
