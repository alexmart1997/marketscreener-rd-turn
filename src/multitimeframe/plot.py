"""Render the per-timeframe baseline comparisons as a presentation PNG."""

import argparse
import math
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.common import load_json


TIMEFRAMES = (1, 5, 15)
TASKS = (
    ('reversal', 'Разворот RD', 'Локальный экстремум в текущем окне'),
    ('price_direction', 'Направление цены', 'Изменение цены закрытия за следующие три бара'),
)
METHODS = (
    ('model_macro_f1', 'LightGBM', '#237452'),
    ('baseline_macro_f1', 'Правило для задачи', '#ad5429'),
    ('majority_macro_f1', 'Класс большинства', '#7a8982'),
)


def number_label(value):
    return f'{value:.3f}'.replace('.', ',')


def render_panel(axis, figure, title, subtitle, metrics):
    background, ink, muted, grid = '#f7f9f7', '#18362c', '#526859', '#dfe8e0'
    positions = np.arange(len(TIMEFRAMES))
    tick_labels = []
    for minutes in TIMEFRAMES:
        count = metrics[str(minutes)]['n']
        if type(count) is not int or count < 0:
            raise ValueError(f'Invalid window count at {minutes} minutes: {count}')
        windows = f'{count:,}'.replace(',', ' ')
        tick_labels.append(f'{minutes} мин\n{windows} окон')

    for offset, (key, _, color) in zip((-0.22, 0, 0.22), METHODS):
        for position, minutes in zip(positions, TIMEFRAMES):
            row = metrics[str(minutes)]
            if not row['n']:
                continue
            value = row[key]
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'Invalid Macro F1 for {key} at {minutes} minutes: {value}')
            axis.barh(position + offset, value, height=0.167, color=color, edgecolor='none')
            axis.text(value + 0.016, position + offset, number_label(value), va='center', color=ink,
                      weight='bold' if key == 'model_macro_f1' else 'normal', fontsize=11)

    for position, minutes in zip(positions, TIMEFRAMES):
        if not metrics[str(minutes)]['n']:
            axis.text(0.02, position, 'Нет тестовых окон', va='center', fontsize=11, color=muted)
    axis.set_facecolor(background)
    axis.spines[['top', 'right', 'left']].set_visible(False)
    axis.spines['bottom'].set_color(grid)
    axis.tick_params(axis='both', length=0, pad=9, colors=ink)
    axis.set_yticks(positions, tick_labels, fontsize=10, linespacing=1.5)
    ticks = np.linspace(0, 1.0, 6)
    axis.set_xticks(ticks, [f'{x:.1f}'.replace('.', ',') for x in ticks], fontsize=9)
    axis.set(xlim=(0, 1.09), ylim=(len(TIMEFRAMES) - 0.48, -0.48))
    axis.set_xlabel('Macro F1', fontsize=10, color=muted, labelpad=10, loc='left')
    axis.grid(axis='x', color=grid, linewidth=0.9)
    axis.set_axisbelow(True)
    position = axis.get_position()
    figure.text(position.x0, position.y1 + 0.068, title, size=20, weight='bold', color=ink)
    figure.text(position.x0, position.y1 + 0.026, subtitle, size=10.5, color=muted)


def draw(payload, output):
    start, end = map(date.fromisoformat, payload['period_utc'])
    if end < start:
        raise ValueError('Expected an ordered UTC evaluation period')
    background, ink, muted = '#f7f9f7', '#18362c', '#526859'
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 11}):
        fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.7), facecolor=background)
        try:
            fig.subplots_adjust(left=0.106, right=0.983, top=0.693, bottom=0.252, wspace=0.296)
            fig.text(0.06, 0.929, 'Две модели на трёх таймфреймах', size=26, weight='bold', color=ink)
            span = f'{start:%d.%m.%Y} – {end:%d.%m.%Y}'
            fig.text(0.061, 0.872, f'Ретроспективная проверка  ·  {span} UTC', size=13, color=muted)
            for axis, (key, title, subtitle) in zip(axes, TASKS):
                render_panel(axis, fig, title, subtitle, payload['models'][key])
            legend_items = [plt.Rectangle((0, 0), 1, 1, fc=color, ec='none') for _, _, color in METHODS]
            fig.legend(legend_items, [label for _, label, _ in METHODS], loc='lower left',
                       bbox_to_anchor=(0.052, 0.091), ncols=3, frameon=False, labelcolor=ink, fontsize=11)
            fig.text(0.061, 0.063, 'Сравнивайте модель с базой внутри таймфрейма. Горизонты меток и число окон различаются.',
                     size=10.5, color=muted)
            fig.savefig(output, dpi=160, facecolor=background)
        finally:
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    draw(load_json(args.metrics), args.out)


if __name__ == '__main__':
    main()
