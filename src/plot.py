"""Render the aggregate holdout metrics as a presentation-ready PNG."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.common import load_json


def draw(results, path, reference=None):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13})
    background, ink, grid = '#f7f9f8', '#193128', '#d8e2dd'
    colors = {'lightgbm': '#217755', 'causal_rd_rule': '#bc612e', 'majority': '#667c70'}
    labels = {'lightgbm': 'LightGBM', 'causal_rd_rule': 'Правило RD', 'majority': 'Всегда NO_TURN'}
    key_order = ('lightgbm', 'causal_rd_rule', 'majority')
    class_comparison = ('lightgbm', 'causal_rd_rule')
    if reference:
        if (results['holdout_rows'] != reference['holdout_rows']
                or results['utc_day_results'].keys() != reference['utc_day_results'].keys()):
            raise ValueError('Expected the same holdout for both charts')
        colors['reference'] = '#567b92'
        labels.update(lightgbm='LightGBM v2', reference='LightGBM v1')
        key_order = ('lightgbm', 'reference', 'causal_rd_rule')
        class_comparison = ('lightgbm', 'reference')
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.5), facecolor=background)
    fig.subplots_adjust(left=0.074, right=0.965, wspace=0.24, bottom=0.19, top=0.77)
    fig.text(0.073, 0.905, 'Обнаружение разворотов RD', color=ink, size=23, weight='bold')
    subtitle = 'Повторный тест' if reference else 'Отложенная выборка'
    fig.text(0.073, 0.852, f'{subtitle}  ·  {results["holdout_rows"]:,} минутных окон'.replace(',', ' '), color='#4e6557', size=13)
    days = list(results['utc_day_results'])
    for ax in axes:
        ax.set_facecolor(background)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.spines['bottom'].set_color(grid)
        ax.grid(axis='y', color=grid, linewidth=0.9)
        ax.set_axisbelow(True)
        ax.tick_params(axis='both', length=0, colors=ink)
    left, right = axes
    x_days = np.arange(len(days))
    def series(key):
        return (reference, 'lightgbm') if key == 'reference' else (results, key)

    for key in key_order:
        metrics, method = series(key)
        left.plot(x_days, [metrics['utc_day_results'][day][method]['macro_f1'] for day in days],
                  color=colors[key], label=labels[key], marker='o', lw=2.5, markersize=5)
    left.set_ylim(0.25, 0.70)
    left.set_xticks(x_days, [f'{day[-2:]}.10' for day in days])
    left.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7])
    left.set_title('Macro F1 по дням', loc='left', color=ink, weight='bold', pad=13)
    left.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncols=3, frameon=False, fontsize=9.5)
    events = ('TURN_DOWN', 'NO_TURN', 'TURN_UP')
    x_classes = np.arange(len(events))
    for offset, key in zip((-0.18, 0.18), class_comparison):
        metrics, method = series(key)
        scores = [metrics['events'][method]['classes'][turn]['f1'] for turn in events]
        bars = right.bar(x_classes + offset, scores, width=0.31, color=colors[key])
        right.bar_label(bars, fmt='%.2f', padding=3, size=10, color=ink)
    right.set_ylim(0, 1.08)
    right.set_xticks(x_classes, events, fontsize=10)
    right.set_title('F1 по классам', loc='left', color=ink, weight='bold', pad=13)
    fig.savefig(path, dpi=150, facecolor=background)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', type=Path, default=Path('artifacts/evaluation.json'))
    parser.add_argument('--out', type=Path, default=Path('reports/holdout.png'))
    parser.add_argument('--reference', type=Path, help='Metrics from v1 on the same windows')
    args = parser.parse_args()
    draw(load_json(args.metrics), args.out, load_json(args.reference) if args.reference else None)


if __name__ == '__main__':
    main()
