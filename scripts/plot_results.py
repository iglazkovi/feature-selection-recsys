from colorsys import hsv_to_rgb
from math import ceil

import argparse
import glob
import os
import sys

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import pandas as pd

SELECTION_COLORS = {
    'no': '#2a78d6',
    'all': '#eb6834',
    'random': '#1baf7a',
    'frequent': '#eda100',
    'popular': '#e87ba4',
    'mrbess': '#008300',
    'cover': '#6250d6',
    'canonical': '#e34948',
    'canonical_maxvol_als': '#7c4b24',
    'canonical_maxvol_freq': '#087f8c',
}
BOUNDS = ['no', 'all']
SURFACE = '#fcfcfb'
TEXT_PRIMARY = '#0b0b0b'
TEXT_SECONDARY = '#52514e'
GRID = '#e4e3df'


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
    colors = {name: color for name, color in SELECTION_COLORS.items() if name in present}
    for index, name in enumerate(sorted(present - SELECTION_COLORS.keys())):
        hue = (0.08 + index * 0.61803398875) % 1
        colors[name] = hsv_to_rgb(hue, 0.72, 0.55)
    return colors


def draw_lines(axis, frame, x, metric, colors):
    for selection, color in colors.items():
        group = frame[frame['selection'] == selection].sort_values(x)
        if group.empty:
            continue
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


def plot_dataset(dataset, data, args, percentile, path, colors):
    windows = sorted(data['window'].unique())
    figure, axes = plt.subplots(len(windows) + 2, 2, figsize=(11, 3.3 * (len(windows) + 2)),
                                sharey=True, squeeze=False, facecolor=SURFACE)
    handles = {}
    for column, (x, fixed, value, xlabel) in enumerate([
        ('step', 'percentile', percentile, 'Known users (k)'),
        ('percentile', 'step', args.step, 'Features retained (%)'),
    ]):
        subset = data[data[fixed] == value]
        grouped = subset.groupby(['selection', x], as_index=False)[args.metric]
        panels = [(f'Window {w}', subset[subset['window'] == w]) for w in windows]
        panels.extend([('Window min', grouped.min()), ('Window max', grouped.max())])
        values = sorted(subset[x].unique())
        for axis, (label, panel) in zip(axes[:, column], panels):
            draw_lines(axis, panel, x, args.metric, colors)
            detail = f'{percentile * 100:g}% features'
            ticks = [f'{v:g}' for v in values]
            if x == 'percentile':
                axis.set_xscale('log')
                axis.minorticks_off()
                ticks = [f'{v * 100:g}' for v in values]
                detail = f'k = {args.step}'
            axis.set_xticks(values, ticks)
            style_axis(axis, '', f'{xlabel}\n{args.model} · {detail} · {label}', args.metric)
            if panel.empty:
                axis.text(0.5, 0.5, 'No data', transform=axis.transAxes, ha='center')
            handles.update(zip(*reversed(axis.get_legend_handles_labels())))
    labels = [name for name in colors if name in handles]
    legend_columns = min(5, max(1, len(labels)))
    legend_height = 0.8 + 0.25 * (ceil(len(labels) / legend_columns) - 1)
    figure.suptitle(dataset, fontsize=15, y=1 - 0.08 / figure.get_figheight())
    figure.legend([handles[name] for name in labels], labels, loc='upper center', ncol=legend_columns,
                  frameon=False, bbox_to_anchor=(0.5, 1 - 0.4 / figure.get_figheight()))
    figure.tight_layout(rect=(0, 0, 1, 1 - legend_height / figure.get_figheight()))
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
    colors = selection_colors(frame)
    for dataset, data in frame.groupby('dataset'):
        path = os.path.join(output_dir, f'{tag}_{args.model}_{dataset}.png')
        plot_dataset(dataset, data, args, percentile, path, colors)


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
