from colorsys import hsv_to_rgb
from math import ceil
from pathlib import Path

import argparse
import glob
import os
import sys

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

SELECTION_COLORS = {
    'no': '#504d48',
    'all': '#77746f',
    'random': '#1baf7a',
    'frequent': '#eda100',
    'popular': '#e87ba4',
    'mrbess': '#008300',
    'cover': '#6250d6',
    'canonical': '#e34948',
    'canonical_maxvol_als': '#7c4b24',
    'canonical_maxvol_freq': '#087f8c',
}
BASELINE_STYLES = {
    'all': {'color': SELECTION_COLORS['all'], 'linewidth': 2.0, 'linestyle': (0, (5, 3))},
    'no': {'linestyle': (0, (3, 2)), 'zorder': 3},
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
        if not group[metric].notna().any():
            continue
        style = {'color': color, 'linewidth': 2.5, **BASELINE_STYLES.get(selection, {})}
        axis.plot(group[x], group[metric], marker='o', markersize=5, clip_on=False,
                  markeredgecolor=SURFACE, markeredgewidth=1.5, label=selection, **style)


def load_results(exp_dir, split, time_split):
    paths = sorted(glob.glob(os.path.join(exp_dir, split, '*', time_split, 'results.csv')))
    if not paths:
        sys.exit(f'No results found in {os.path.join(exp_dir, split, "*", time_split)}.')
    return pd.concat(
        [pd.read_csv(path).assign(dataset=os.path.basename(os.path.dirname(os.path.dirname(path)))) for path in paths],
        ignore_index=True,
    )


def expand_bounds(results):
    parts = [results]
    keys = ['window', 'model', 'step', 'scope']
    for (dataset, _), group in results[results['selection'].isin(BOUNDS)].groupby(['dataset', 'selection']):
        first = group.drop_duplicates(keys)
        available_series = pd.MultiIndex.from_frame(first[keys])
        percentiles = results.loc[results['dataset'] == dataset, 'percentile'].unique()
        for percentile in percentiles:
            present = group.loc[group['percentile'] == percentile, keys]
            missing = ~available_series.isin(pd.MultiIndex.from_frame(present))
            if missing.any():
                parts.append(first.loc[missing].assign(percentile=percentile))
    return pd.concat(parts, ignore_index=True)


def relative_to_all(frame, metric):
    # The caller has already fixed the dataset, model and scope.
    keys = ['window', 'step', 'percentile']
    baseline = frame.loc[frame['selection'] == 'all'].set_index(keys)[metric]
    relative = frame.loc[frame['selection'] != 'all'].join(baseline.rename('all_score'), on=keys)
    denominator = relative['all_score'].where(relative['all_score'] != 0)
    relative[metric] = 100 * relative[metric] / denominator
    return relative


def read_stats(directory, name):
    path = directory / name
    if path.is_file() and path.stat().st_size > 1:
        return pd.read_csv(path)
    return pd.DataFrame()


def format_stat(value, digits=2, percent=False):
    if pd.isna(value):
        return '—'
    if percent:
        return f'{100 * value:,.{digits}f}%'
    return f'{value:,.{digits}f}'


def dataset_header(stats):
    if stats.empty:
        return 'Dataset statistics unavailable'
    row = stats.iloc[0]
    counts = '    ·    '.join(f'{int(row[key]):,} {label}' for key, label in [
        ('n_users', 'users'), ('n_items', 'items'), ('n_interactions', 'interactions')])
    means = []
    for unit in ['user', 'item']:
        mean = row[f'mean_interactions_per_{unit}']
        median = row[f'median_interactions_per_{unit}']
        means.append(f'per {unit}: {mean:,.2f} / {median:,g}')
    return (f'{counts}    ·    Density {row["interaction_density"]:.4%}\n'
            + 'Interactions (mean / median)    ' + '    ·    '.join(means))


def draw_window_stats(axis, stats, shift, window, model, percentile, methods):
    axis.set_axis_off()
    if not shift.empty:
        shift = shift[(shift['window'] == window) & (shift['stage'] == 'test')]
    shared = {} if shift.empty else shift.iloc[0]
    if not stats.empty:
        stats = stats[(stats['model'] == model) & (stats['window'] == window)
                      & (stats['percentile'] == percentile)].set_index('selection')
    rows = []
    for method in methods:
        row = stats.loc[method] if not stats.empty and method in stats.index else {}
        rows.append([method, format_stat(row.get('selected_count'), 0),
                     format_stat(row.get('feature_density'), 2, True),
                     format_stat(row.get('warm_features_per_item')),
                     format_stat(row.get('cold_item_coverage'), 1, True)])
    inputs = stats['input_feature_count'].dropna() if 'input_feature_count' in stats else []
    title = (f'Window {window}   ·   {percentile * 100:g}% retained   ·   '
             f'{format_stat(next(iter(inputs), None), 0)} input features')
    overlap_label = 'Categorical overlap' if shared.get('feature_scope') == 'categorical' else 'Train/test overlap'
    context = '    ·    '.join(label + ' ' + format_stat(shared.get(key), 1, True)
                              for label, key in [('New items', 'new_item_fraction'),
                                                 ('New users', 'new_user_fraction'),
                                                 (overlap_label, 'train_test_feature_overlap')])
    axis.text(0, .98, title, transform=axis.transAxes, va='top', weight='bold')
    axis.text(0, .88, context, transform=axis.transAxes, va='top', fontsize=9)
    table = axis.table(cellText=rows, colLabels=['Selector', 'Kept', 'Density', 'Feat/item',
                       'Coverage'], cellLoc='right',
                       colWidths=[.36, .12, .17, .18, .17], bbox=[0, .08, 1, .71])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(.5)
        cell.set_facecolor(SURFACE if r else '#eeede9')
        if c == 0:
            cell.get_text().set_ha('left')


def plot_dataset(dataset, data, args, percentile, path, colors, directory):
    windows = sorted(data['window'].unique())
    stats = read_stats(directory, 'selection_stats.csv')
    shift = read_stats(directory, 'feature_shift.csv')
    header = dataset_header(read_stats(directory, 'dataset_stats.csv'))
    present = set(data['selection'])
    methods = [method for method in colors if method in present]
    absolute_colors = {method: colors[method] for method in methods}
    relative_colors = {method: color for method, color in absolute_colors.items() if method != 'all'}
    row_height = max(3.5, .29 * (len(methods) + 1) + 1)
    figure, axes = plt.subplots(len(windows), 4, figsize=(24, row_height * len(windows) + 1.45),
                                gridspec_kw={'width_ratios': [1, 1, 1, 1.35]},
                                squeeze=False, facecolor=SURFACE)

    absolute = data[(data['percentile'] == percentile) & (data['step'] > 0)]
    panels = [(absolute, 'step', 'Known users (k)', f'{percentile * 100:g}% features')]
    first_step = 0 if args.step == 1 else args.step
    for step in (first_step, 1):
        panels.append((data[data['step'] == step], 'percentile', 'Features retained (%)', f'k = {step}'))

    handles = {}
    for column, (subset, x, xlabel, detail) in enumerate(panels):
        by_fraction = x == 'percentile'
        values = sorted((data if by_fraction else subset)[x].unique())
        ticks = [f'{v * 100:g}' if by_fraction else f'{v:g}' for v in values]
        for axis, window in zip(axes[:, column], windows):
            panel = subset[subset['window'] == window]
            zero_baseline = by_fraction and panel.loc[panel['selection'] == 'all', args.metric].eq(0).any()
            is_relative = by_fraction and not zero_baseline
            line_colors = relative_colors if is_relative else absolute_colors
            ylabel = f'{args.metric} (% of all)' if is_relative else args.metric
            if is_relative:
                panel = relative_to_all(panel, args.metric)
            panel = panel[panel['selection'].isin(line_colors)]
            draw_lines(axis, panel, x, args.metric, line_colors)
            if is_relative:
                axis.axhline(100, **BASELINE_STYLES['all'])
                axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
            else:
                axis.ticklabel_format(axis='y', style='plain', useOffset=False)
            if by_fraction and values[0] > 0:
                axis.set_xscale('log')
                axis.minorticks_off()
            axis.set_xticks(values, ticks)
            if values:
                axis.set_xlim(left=values[0])
            title = 'all = 0' if zero_baseline else ''
            style_axis(axis, title, f'{xlabel}\n{args.model} · {detail} · Window {window}', ylabel)
            if not panel[args.metric].notna().any():
                message = 'No usable baseline' if is_relative and not panel.empty else 'No data'
                axis.text(0.5, 0.5, message, transform=axis.transAxes, ha='center')
            handles.update(zip(*reversed(axis.get_legend_handles_labels())))

    for axis, window in zip(axes[:, 3], windows):
        draw_window_stats(axis, stats, shift, window, args.model, percentile, methods)
    labels = [name for name in colors if name in handles]
    legend_columns = min(5, max(1, len(labels)))
    legend_height = 1.55 + 0.25 * (ceil(len(labels) / legend_columns) - 1)
    figure.suptitle(dataset, fontsize=15, y=1 - 0.08 / figure.get_figheight())
    figure.text(.5, 1 - .38 / figure.get_figheight(), header, ha='center', va='top', fontsize=10)
    figure.legend([handles[name] for name in labels], labels, loc='upper center', ncol=legend_columns,
                  frameon=False, bbox_to_anchor=(0.5, 1 - .94 / figure.get_figheight()))
    figure.tight_layout(rect=(0, 0, 1, 1 - legend_height / figure.get_figheight()))
    figure.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches='tight')
    plt.close(figure)
    print(f'saved {path}')


def build_plots(results, args, run_dir=None):
    if args.metric not in results.columns:
        sys.exit(f"Unknown metric {args.metric}. Available metrics: {sorted(column for column in results.columns if '@' in column)}.")
    if args.model not in set(results['model']):
        sys.exit(f"No results for model {args.model}. Available models: {sorted(set(results['model']))}.")
    results = results[(results['model'] == args.model) & (results['scope'] == args.scope)]
    frame = expand_bounds(results)
    displayed = frame[frame['selection'].isin(args.selection)] if args.selection else frame
    if displayed.empty:
        sys.exit(f'No results for model {args.model} with the requested scope and selectors.')
    at_step = displayed[displayed['step'] == args.step]
    percentiles = sorted((displayed if at_step.empty else at_step)['percentile'].unique())
    percentile = args.percentile if args.percentile is not None else percentiles[len(percentiles) // 2]
    if percentile not in set(displayed['percentile']):
        sys.exit(f'No results for feature fraction {percentile:g}. Available fractions: {percentiles}.')

    output_dir = os.path.join(args.exp_dir, 'plots')
    os.makedirs(output_dir, exist_ok=True)
    tag = args.metric.replace('@', '_at_')
    colors = selection_colors(displayed)
    frame = frame[frame['dataset'].isin(displayed['dataset']) & frame['selection'].isin([*colors, 'all'])]
    for dataset, data in frame.groupby('dataset'):
        path = os.path.join(output_dir, f'{tag}_{args.model}_{dataset}.png')
        directory = Path(run_dir) if run_dir is not None else (
            Path(args.exp_dir) / getattr(args, 'split', 'temporal') / dataset / getattr(args, 'time_split', 'all_remaining'))
        plot_dataset(dataset, data, args, percentile, path, colors, directory)


def plot_completed_run(results, namespace, directory):
    overall = results.loc[results['scope'] == 'overall'].assign(dataset=namespace.dataset)
    for model, frame in overall.groupby('model', sort=False):
        args = argparse.Namespace(exp_dir=directory, model=model, scope='overall', selection=None,
                                  metric=f'{namespace.target_metric}@{namespace.topn}',
                                  step=0, percentile=None)
        build_plots(frame, args, run_dir=directory)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Plots of a metric by feature fraction and by step for all datasets of an experiment.')
    parser.add_argument('exp_dir', type=str, help='experiment directory, results/<exp_name>')
    parser.add_argument('--split', type=str, default='temporal', choices=['temporal', 'random'])
    parser.add_argument('--time_split', type=str, default='all_remaining', choices=['all_remaining', 'next_one', 'fixed_holdout'])
    parser.add_argument('--model', type=str, default='itemknn')
    parser.add_argument('--metric', type=str, default='NDCG@10')
    parser.add_argument('--scope', type=str, default='overall', choices=['overall', 'metadata_available', 'pure_cold'])
    parser.add_argument('--step', type=int, default=0, help='step used in the second column (step 1 is shown separately)')
    parser.add_argument('--percentile', type=float, default=None, help='feature fraction used in the plot by step, the median one by default')
    parser.add_argument('--selection', nargs='+', type=str, default=None, help='selection methods to show, all by default')
    return parser.parse_args(argv)


if __name__ == '__main__':
    arguments = parse_args()
    build_plots(load_results(arguments.exp_dir, arguments.split, arguments.time_split), arguments)
