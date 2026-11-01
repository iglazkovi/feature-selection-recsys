import argparse
import os

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import pandas as pd

SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
SELECTION_ORDER = ['no', 'all', 'random', 'frequent', 'popular']
SURFACE = '#fcfcfb'
TEXT_PRIMARY = '#0b0b0b'
TEXT_SECONDARY = '#52514e'
GRID = '#e4e3df'
MIN_WINDOWS_FOR_INTERVAL = 3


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
        axis.plot(group[x], group[metric], color=color, linewidth=2, marker='o', markersize=5,
                  markeredgecolor=SURFACE, markeredgewidth=1.5, label=selection)
        if f'{metric}_ci' in group and group['n_windows'].min() >= MIN_WINDOWS_FOR_INTERVAL:
            axis.fill_between(group[x], group[metric] - group[f'{metric}_ci'], group[metric] + group[f'{metric}_ci'],
                              color=color, alpha=0.12, linewidth=0)
        if len(colors) <= 4:
            last = group.iloc[-1]
            axis.annotate(selection, (last[x], last[metric]), xytext=(6, 0), textcoords='offset points',
                          va='center', fontsize=8, color=TEXT_SECONDARY)


def finish(figure, axes, path, n_windows):
    handles, labels = axes[0].get_legend_handles_labels()
    if len(labels) > 1:
        figure.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False,
                      fontsize=9, labelcolor=TEXT_SECONDARY, bbox_to_anchor=(0.5, 1.0))
    note = (f'среднее по {n_windows} окнам, полоса — 95% интервал' if n_windows >= MIN_WINDOWS_FOR_INTERVAL
            else f'среднее по {n_windows} окнам, интервал не показан: окон меньше {MIN_WINDOWS_FOR_INTERVAL}')
    figure.text(0.01, -0.02, note, fontsize=8, color=TEXT_SECONDARY, va='top')
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches='tight')
    plt.close(figure)
    print(f'saved {path}')


def plot_by_step(summary, metric, path):
    models = sorted(summary['model'].unique())
    fractions = sorted(summary['percentile'].unique())
    colors = selection_colors(summary)
    figure, axes = plt.subplots(len(models), len(fractions), figsize=(4.5 * len(fractions), 3.4 * len(models)),
                                squeeze=False, facecolor=SURFACE)
    for row, model in enumerate(models):
        for column, fraction in enumerate(fractions):
            frame = summary[(summary['model'] == model) & (summary['percentile'] == fraction)]
            draw_lines(axes[row, column], frame, 'step', metric, colors)
            axes[row, column].set_xticks(sorted(summary['step'].unique()))
            style_axis(axes[row, column], f'{model}, доля признаков {fraction:g}', 'шаг k (известных пользователей)', metric)
    finish(figure, axes.ravel(), path, int(summary['n_windows'].min()))


def plot_by_fraction(summary, metric, step, path):
    frame = summary[summary['step'] == step]
    if frame['percentile'].nunique() < 2:
        return
    models = sorted(frame['model'].unique())
    fractions = sorted(frame['percentile'].unique())
    colors = selection_colors(summary)
    figure, axes = plt.subplots(1, len(models), figsize=(4.5 * len(models), 3.6), squeeze=False, facecolor=SURFACE)
    for axis, model in zip(axes.ravel(), models):
        draw_lines(axis, frame[frame['model'] == model], 'percentile', metric, colors)
        axis.set_xscale('log')
        axis.set_xticks(fractions, [f'{fraction:g}' for fraction in fractions])
        axis.minorticks_off()
        style_axis(axis, f'{model}, шаг {step}', 'доля признаков', metric)
    finish(figure, axes.ravel(), path, int(frame['n_windows'].min()))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Plots of a metric by step and by feature fraction.')
    parser.add_argument('result_dir', type=str, help='directory with summary.csv')
    parser.add_argument('--metric', type=str, default='NDCG@10')
    parser.add_argument('--scope', type=str, default='overall')
    parser.add_argument('--step', type=int, default=0)
    parser.add_argument('--models', nargs='+', type=str, default=None, help='models to show, all by default')
    parser.add_argument('--selection', nargs='+', type=str, default=None, help='selection methods to show, all by default')
    return parser.parse_args(argv)


if __name__ == '__main__':
    args = parse_args()
    summary = pd.read_csv(os.path.join(args.result_dir, 'summary.csv'))
    if 'scope' in summary:
        summary = summary[summary['scope'] == args.scope]
    if args.models:
        summary = summary[summary['model'].isin(args.models)]
    if args.selection:
        summary = summary[summary['selection'].isin(args.selection)]
    tag = args.metric.replace('@', '_at_')
    plot_by_step(summary, args.metric, os.path.join(args.result_dir, f'{tag}_{args.scope}_by_step.png'))
    plot_by_fraction(summary, args.metric, args.step, os.path.join(args.result_dir, f'{tag}_{args.scope}_by_fraction_step{args.step}.png'))
