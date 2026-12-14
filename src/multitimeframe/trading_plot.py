"""Plot aggregate signal and historical simulation results from the trading report."""

import argparse
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter

from src.common import load_json


FRAMES = (1, 5, 15)
TASKS = (('reversal', 'Разворот RD'), ('price_direction', 'Направление цены'))
SIGNALS = (('-1', 'Вниз', '#b96227'), ('0', 'Нейтральный', '#d8e4df'), ('1', 'Вверх', '#087f73'))
BG, INK, MUTED, GRID = '#f8faf9', '#153833', '#48665f', '#dce8e3'
COST_STYLES = (('#087f73', '-'), ('#386886', '-.'), ('#b96227', '--'), ('#625486', ':'))


def _number(value, digits=1, sign=False):
    # Avoid displaying a signed zero for balances smaller than the print precision.
    rounded = round(value, digits) or 0.0
    prefix = '+' if sign and rounded else ''
    return f'{rounded:{prefix}.{digits}f}'.replace('-', '−').replace('.', ',')


def _finite(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'Expected a finite reported value, got {value!r}')
    return float(value)


def _timestamp(value):
    timestamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if timestamp.tzinfo is None:
        raise ValueError('A portfolio timestamp needs a UTC offset')
    return timestamp.astimezone(timezone.utc)


def _strategies(payload):
    keys = [(task, minutes) for task, _ in TASKS for minutes in FRAMES]
    items = {}
    for item in payload['strategies']:
        key = item['task'], item['timeframe_minutes']
        if key not in keys or item.get('id', '').startswith('agreement-'):
            continue
        if key in items:
            raise ValueError(f'Duplicate trading strategy for {key}')
        counts = [item['signal_counts'][code] for code, _, _ in SIGNALS]
        total = item['signals_scored']
        if any(type(n) is not int or n < 0 for n in [*counts, total]) or sum(counts) != total:
            raise ValueError(f'Signal counts do not match the full evaluation denominator for {key}')
        items[key] = item
    if set(items) != set(keys):
        raise ValueError('Expected the two base models for each of 1, 5 and 15 minutes')
    return [items[key] for key in keys]


def _period(payload, strategies):
    if 'period_utc' in payload:
        start, end = (date.fromisoformat(str(d)[:10]) for d in payload['period_utc'])
    else:
        curve_times = [_timestamp(point['timestamp_utc']).date() for strategy in strategies
                       for point in strategy['portfolio_curve']]
        if not curve_times:
            raise ValueError('The report needs its UTC period or timestamped curves')
        start, end = min(curve_times), max(curve_times)
    if end < start:
        raise ValueError('The UTC evaluation period must be ordered')
    return f'{start:%d.%m.%Y} – {end:%d.%m.%Y} UTC'


def _header(fig, title, subtitle):
    fig.text(0.062, 0.927, title, size=25, weight='bold', color=INK)
    fig.text(0.063, 0.877, subtitle, size=12, color=MUTED)


def _save(fig, path):
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor())


def draw_signals(strategies, period, output):
    fig, (bars, values) = plt.subplots(1, 2, figsize=(13.5, 6.6), facecolor=BG, sharey=True,
                                      gridspec_kw={'width_ratios': (1.8, 1)})
    try:
        fig.subplots_adjust(left=0.155, right=0.963, top=0.800, bottom=0.214, wspace=0.15)
        _header(fig, 'Распределение сигналов по моделям', f'Доля от всех оценённых окон  ·  {period}')
        y = (0.65, 1.65, 2.65, 4.49, 5.49, 6.49)
        basex = (0.11, 0.39, 0.64, 0.99)
        for axis in (bars, values):
            axis.set_facecolor(BG)
            axis.set_ylim(7.02, -0.55)
            axis.spines[['top', 'right', 'left']].set_visible(False)
            axis.tick_params(length=0, colors=MUTED)
            axis.tick_params(axis='y', left=False, labelleft=False)
            axis.axhline(3.18, linewidth=1.0, color=GRID, zorder=0)
        bars.set_xlim(0, 1)
        bars.set_axisbelow(True)
        bars.spines['bottom'].set_color(GRID)
        bars.set_xticks(np.linspace(0, 1, 6))
        bars.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        bars.grid(axis='x', linewidth=0.9, color=GRID, alpha=0.9)
        values.spines['bottom'].set_visible(False)
        values.set_xlim(0, 1)
        values.set_xticks([])

        for ypos, (_, title) in zip((-0.16, 3.68), TASKS):
            bars.text(-0.205, ypos, title, transform=bars.get_yaxis_transform(), weight='bold', color=INK,
                      fontsize=12.2, va='center')
        for x, label in zip(basex, ('Вниз', 'Нейтральный', 'Вверх', 'Всего окон')):
            values.text(x, -0.16, label, ha='right' if x == basex[-1] else 'center', va='center',
                        color=MUTED, weight='bold', fontsize=9)

        for ypos, item in zip(y, strategies):
            bars.text(-0.015, ypos, f'{item["timeframe_minutes"]} мин', transform=bars.get_yaxis_transform(),
                      ha='right', va='center', color=INK, fontsize=10.5)
            denominator = item['signals_scored']
            start = 0.0
            for x, (code, _, color) in zip(basex, SIGNALS):
                fraction = item['signal_counts'][code] / denominator if denominator else 0.0
                bars.barh(ypos, fraction, left=start, height=0.54, color=color, edgecolor='none', zorder=2)
                start += fraction
                values.text(x, ypos, f'{_number(fraction * 100)}%' if denominator else '—',
                            ha='center', va='center', color=INK, fontsize=10.5)
            values.text(basex[-1], ypos, f'{denominator:,}'.replace(',', '\u202f'), ha='right', va='center',
                        weight='bold', color=INK, fontsize=10.5)

        handles = [Patch(facecolor=color, edgecolor='none', label=label) for _, label, color in SIGNALS]
        fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.056, 0.095), ncols=3, frameon=False,
                   fontsize=10.5, labelcolor=INK)
        fig.text(0.063, 0.063, 'Распределение прогнозов до правил выполнения сделок.', size=10, color=MUTED)
        _save(fig, output)
    finally:
        plt.close(fig)


def _cost_values(values):
    result = {float(cost): value for cost, value in values.items()}
    if len(result) != len(values) or not result or any(not math.isfinite(cost) or cost < 0 for cost in result):
        raise ValueError('Expected unique, nonnegative trading cost scenarios')
    return result


def _portfolio(item, costs):
    timestamps, series = [], {cost: [] for cost in costs}
    for point in item['portfolio_curve']:
        values = _cost_values(point['returns_pct'])
        if values.keys() != series.keys():
            raise ValueError(f'Portfolio curve does not cover every cost scenario for {item["id"]}')
        timestamp = _timestamp(point['timestamp_utc'])
        if timestamps and timestamp <= timestamps[-1]:
            raise ValueError(f'Portfolio timestamps must be increasing for {item["id"]}')
        timestamps.append(timestamp)
        for cost, value in values.items():
            series[cost].append(_finite(value))
    return timestamps, series


def _bp_label(cost):
    return f'{cost:g}'.replace('.', ',') + ' б. п.'


def draw_equity(strategies, period, cost_reference, output):
    scenarios = [_cost_values(item['scenarios']) for item in strategies]
    costs = tuple(sorted(scenarios[0]))
    if cost_reference not in costs or any(set(row) != set(costs) for row in scenarios):
        raise ValueError('All six charts need the same cost scenarios and reference cost')
    curves = [_portfolio(item, costs) for item in strategies]
    timeline = [stamp for stamps, _ in curves for stamp in stamps]
    if not timeline:
        raise ValueError('No timestamps for the simulated equity charts')
    lower, upper = min(timeline), max(timeline)
    timeline_pad = max((upper - lower) * 0.016, timedelta(minutes=1))
    returns = [v for _, series in curves for values in series.values() for v in values]
    value_min, value_max = min(0.0, min(returns)), max(0.0, max(returns))
    value_pad = max((value_max - value_min) * 0.065, 0.05)
    styles = {cost: COST_STYLES[i % len(COST_STYLES)] for i, cost in enumerate(costs)}

    fig, axes = plt.subplots(2, 3, figsize=(14.6, 8.4), facecolor=BG, sharex=True, sharey=True)
    try:
        fig.subplots_adjust(left=0.092, right=0.969, top=0.793, bottom=0.206, wspace=0.20, hspace=0.52)
        _header(fig, 'Симуляция торговли на истории', f'Накопленный результат, % от начального капитала  ·  {period}')
        task_labels = dict(TASKS)
        for axis, item, curve, scenario in zip(axes.flat, strategies, curves, scenarios):
            timestamps, series = curve
            axis.set_facecolor(BG)
            axis.spines[['top', 'right', 'left']].set_visible(False)
            axis.spines['bottom'].set_color(GRID)
            axis.tick_params(axis='both', length=0, pad=6, colors=MUTED, labelsize=9)
            axis.set(ylim=(value_min - value_pad, value_max + value_pad),
                     xlim=(lower - timeline_pad, upper + timeline_pad))
            axis.grid(axis='y', color=GRID, linewidth=0.8)
            axis.axhline(0, color='#8da7a0', linewidth=0.9, zorder=1)
            axis.set_axisbelow(True)
            axis.set_title(f'{task_labels[item["task"]]} · {item["timeframe_minutes"]} мин', loc='left',
                           fontsize=11, color=INK, weight='bold', pad=11)

            if timestamps:
                for cost, (color, linestyle) in styles.items():
                    axis.plot(timestamps, series[cost], color=color, linestyle=linestyle,
                              linewidth=2.2 if cost == cost_reference else 1.65,
                              zorder=3 if cost == cost_reference else 2)
                final = _finite(scenario[cost_reference]['end_return_pct'])
                axis.text(1, 1.035, f'{_number(final, 2, sign=True)}%', transform=axis.transAxes, ha='right',
                          va='bottom', color=styles[cost_reference][0], fontsize=10.5, weight='bold')
            else:
                axis.text(0.5, 0.48, 'Нет точек симуляции', transform=axis.transAxes, ha='center',
                          va='center', color=MUTED, fontsize=10)

        axes[0, 0].yaxis.set_major_locator(MaxNLocator(nbins=5))
        axes[0, 0].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{_number(value, 1)}%'))
        date_locator = mdates.AutoDateLocator(tz=timezone.utc, minticks=3, maxticks=5)
        date_format = '%d.%m' if (upper - lower) >= timedelta(days=2) else '%d.%m\n%H:%M'
        axes[-1, 0].xaxis.set_major_locator(date_locator)
        axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter(date_format, tz=timezone.utc))

        handles = [Line2D([], [], color=color, linestyle=line, linewidth=2.2 if cost == cost_reference else 1.65,
                          label=f'{_bp_label(cost)}' + (' · основной сценарий' if cost == cost_reference else ''))
                   for cost, (color, line) in styles.items()]
        fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.054, 0.105), ncols=len(handles),
                   frameon=False, fontsize=10.5, labelcolor=INK)
        fig.text(0.063, 0.062,
                 'Условные издержки включают вход и выход. Число над панелью — итог основного сценария. Время в UTC.',
                 size=10, color=MUTED)
        _save(fig, output)
    finally:
        plt.close(fig)


def draw(payload, output):
    strategies = _strategies(payload)
    period = _period(payload, strategies)
    reference = _finite(payload['cost_reference_bps'])
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 11}):
        draw_signals(strategies, period, output / 'signal-distribution.png')
        draw_equity(strategies, period, reference, output / 'simulated-equity.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', type=Path, default=Path('artifacts/timeframes/trading.json'))
    parser.add_argument('--out-dir', type=Path, default=Path('reports/figures'))
    args = parser.parse_args()
    draw(load_json(args.metrics), args.out_dir)


if __name__ == '__main__':
    main()
