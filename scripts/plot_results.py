import argparse
import glob
import math
import os
import sys

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import pandas as pd

from aggregate_results import aggregate

SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
SELECTION_ORDER = ['no', 'all', 'random', 'frequent', 'popular']
BOUNDS = ['no', 'all']
SURFACE = '#fcfcfb'
TEXT_PRIMARY = '#0b0b0b'
TEXT_SECONDARY = '#52514e'
GRID = '#e4e3df'
MAX_COLUMNS = 4


def style_axis(axis, title, xlabel, ylabel):
    axis.set_facecolor(SURFACE)
    axis.set_title(title, color=TEXT_PRIMARY, fontsize=11, loc='left')
    axis.set_xlabel(xlabel, color=TEXT_SECONDARY)
    axis.set_ylabel(ylabel, color=TEXT_SECONDARY)
    axis.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    axis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ['top', 'right']:
        axis.spines[side].set_visible(False)
    for side in ['left', 'bottom']:
        axis.spines[side].set_color(GRID)


def selection_colors(summary):
    present = set(summary['selection'])
    names = [name for name in SELECTION_ORDER if name in present] + sorted(present - set(SELECTION_ORDER))
    if len(names) > len(SERIES):
        raise ValueError(f'At most {len(SERIES)} selection methods fit on one plot; pass --selection to choose them.')
    return {name: SERIES[index] for index, name in enumerate(names)}


def draw_lines(axis, frame, x, metric, colors):
    for selection, color in colors.items():
        group = frame[frame['selection'] == selection].sort_values(x)
        if group.empty:
            continue
        if len(group) > 1:
            axis.fill_between(group[x], group[f'{metric}_min'], group[f'{metric}_max'], color=color, alpha=0.15, linewidth=0)
        else:
            axis.vlines(group[x], group[f'{metric}_min'], group[f'{metric}_max'], color=color, linewidth=1)
        axis.plot(group[x], group[metric], color=color, linewidth=2.5, marker='o', markersize=5,
                  markeredgecolor=SURFACE, markeredgewidth=1.5, label=selection)


def load_results(exp_dir, split, time_split):
    paths = sorted(glob.glob(os.path.join(exp_dir, split, '*', time_split, 'results.csv')))
    if not paths:
        sys.exit(f'No results found in {os.path.join(exp_dir, split, "*", time_split)}.')
    return pd.concat(
        [pd.read_csv(path).assign(dataset=os.path.basename(os.path.dirname(os.path.dirname(path)))) for path in paths],
        ignore_index=True,
    )


def expand_bounds(results):
    parts = [results[~results['selection'].isin(BOUNDS)]]
    for (dataset, _), group in results[results['selection'].isin(BOUNDS)].groupby(['dataset', 'selection']):
        first = group.drop_duplicates(['window', 'model', 'step', 'scope'])
        percentiles = results.loc[results['dataset'] == dataset, 'percentile'].unique()
        parts.extend(first.assign(percentile=percentile) for percentile in percentiles)
    return pd.concat(parts, ignore_index=True)


def plot_panels(frame, x, metric, xlabel, caption, path):
    summary = pd.concat(
        [aggregate(group).assign(dataset=dataset) for dataset, group in frame.groupby('dataset')],
        ignore_index=True,
    )
    colors = selection_colors(summary)
    datasets = sorted(summary['dataset'].unique())
    n_columns = min(MAX_COLUMNS, len(datasets))
    n_rows = math.ceil(len(datasets) / n_columns)
    figure, axes = plt.subplots(n_rows, n_columns, figsize=(3.9 * n_columns, 3.1 * n_rows), squeeze=False, facecolor=SURFACE)
    axes = axes.ravel()
    handles = {}
    for axis, dataset in zip(axes, datasets):
        panel = summary[summary['dataset'] == dataset]
        draw_lines(axis, panel, x, metric, colors)
        values = sorted(panel[x].unique())
        if x == 'percentile':
            axis.set_xscale('log')
            axis.minorticks_off()
        axis.set_xticks(values, [f'{value:g}' for value in values])
        style_axis(axis, dataset, xlabel, metric)
        handles.update(zip(*reversed(axis.get_legend_handles_labels())))
    for axis in axes[len(datasets):]:
        axis.set_visible(False)
    labels = [name for name in colors if name in handles]
    figure.legend([handles[name] for name in labels], labels, loc='lower center', ncol=len(labels), frameon=False,
                  fontsize=9, labelcolor=TEXT_SECONDARY, bbox_to_anchor=(0.5, 1.0))
    figure.text(0.01, -0.01, caption, fontsize=8, color=TEXT_SECONDARY, va='top')
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches='tight')
    plt.close(figure)
    print(f'saved {path}')


def build_plots(results, args):
    if args.metric not in results.columns:
        sys.exit(f"Unknown metric {args.metric}. Available metrics: {sorted(column for column in results.columns if '@' in column)}.")
    if args.model not in set(results['model']):
        sys.exit(f"No results for model {args.model}. Available models: {sorted(set(results['model']))}.")
    results = results[(results['model'] == args.model) & (results['scope'] == args.scope)]
    if args.selection:
        results = results[results['selection'].isin(args.selection)]
    frame = expand_bounds(results)
    at_step = frame[frame['step'] == args.step]
    if at_step.empty:
        sys.exit(f"No results for step {args.step}. Available steps: {sorted(set(frame['step']))}.")
    percentiles = sorted(at_step['percentile'].unique())
    percentile = args.percentile if args.percentile is not None else percentiles[len(percentiles) // 2]
    at_percentile = frame[frame['percentile'] == percentile]
    if at_percentile.empty:
        sys.exit(f'No results for feature fraction {percentile:g}. Available fractions: {percentiles}.')

    output_dir = os.path.join(args.exp_dir, 'plots')
    os.makedirs(output_dir, exist_ok=True)
    tag = args.metric.replace('@', '_at_')
    legend = 'Жирная линия — среднее по окнам, полоса — минимум и максимум по окнам'
    plot_panels(
        at_step, 'percentile', args.metric, 'доля признаков',
        f'Модель {args.model}, шаг {args.step}. {legend}.',
        os.path.join(output_dir, f'{tag}_{args.model}_by_percentile.png'),
    )
    plot_panels(
        at_percentile, 'step', args.metric, 'шаг k (известных пользователей)',
        f'Модель {args.model}, доля признаков {percentile:g}. {legend}.',
        os.path.join(output_dir, f'{tag}_{args.model}_by_step.png'),
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Plots of a metric by feature fraction and by step for all datasets of an experiment.')
    parser.add_argument('exp_dir', type=str, help='experiment directory, results/<exp_name>')
    parser.add_argument('--split', type=str, default='temporal', choices=['temporal', 'random'])
    parser.add_argument('--time_split', type=str, default='all_remaining', choices=['all_remaining', 'next_one', 'fixed_holdout'])
    parser.add_argument('--model', type=str, default='itemknn')
    parser.add_argument('--metric', type=str, default='NDCG@10')
    parser.add_argument('--scope', type=str, default='overall', choices=['overall', 'metadata_available', 'pure_cold'])
    parser.add_argument('--step', type=int, default=0, help='step used in the plot by feature fraction')
    parser.add_argument('--percentile', type=float, default=None, help='feature fraction used in the plot by step, the median one by default')
    parser.add_argument('--selection', nargs='+', type=str, default=None, help='selection methods to show, all by default')
    return parser.parse_args(argv)


if __name__ == '__main__':
    arguments = parse_args()
    build_plots(load_results(arguments.exp_dir, arguments.split, arguments.time_split), arguments)
