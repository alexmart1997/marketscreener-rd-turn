"""Retrospective research simulation with frozen signals and explicit costs."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.common import MINUTE, WINDOW, load_json, save_json, sha256
from src.data import inventory, read_csvs, utc_ms
from src.model import calibrated_probability, classify_events
from src.multitimeframe.bars import aggregate_bars, split_contiguous
from src.multitimeframe.context import context_schema
from src.multitimeframe.data import features_at
from src.multitimeframe.predict import load_head
from src.multitimeframe.trading import simulate_symbol

DAY = 1440 * MINUTE
HOUR = 60 * MINUTE
COSTS_BPS = (0, 10, 20)
POSITION_FRACTION = 0.10
TASKS = ('reversal', 'price_direction')


def iso(timestamp):
    return datetime.fromtimestamp(int(timestamp) / 1000, timezone.utc).isoformat().replace('+00:00', 'Z')


@dataclass
class Strategy:
    name: str
    task: str
    minutes: int
    horizon: int
    model_version: str
    manifest: dict | None = None
    booster: object = None

    def predict(self, x, threads):
        raw = self.booster.predict(x[:, :len(self.manifest['feature_names'])], raw_score=True, num_threads=threads)
        p = calibrated_probability(raw, self.manifest['calibration'])
        if not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1):
            raise ValueError('Invalid calibrated probability')
        return classify_events(p, self.manifest['thresholds'])


def frozen_strategies(models, config, fingerprint):
    strategies = {}
    for minutes in config['timeframes']:
        methods = []
        for task in TASKS:
            manifest, booster = load_head(models, minutes, task, context_schema(minutes))
            if (manifest['dataset_fingerprint_sha256'] != fingerprint
                    or manifest['config_sha256'] != sha256(str(config).encode())):
                raise ValueError('Model and dataset fingerprint or config do not match')
            methods.append(Strategy(f'{task}-{minutes}m', task, minutes, manifest['horizon_minutes'],
                                    manifest['model_version'], manifest, booster))
        if minutes == 15:
            methods.append(Strategy('agreement-15m', 'agreement', minutes, config['price_horizon_bars'] * minutes,
                                    'signed-agreement-rule-v1'))
        strategies[minutes] = methods
    return strategies


def online_windows(times, bars, minutes, start, stop, embargo_minutes):
    """Rebuild past-eligible timestamps without target labels or a check of future data."""
    native_times, native_bars = aggregate_bars(times, bars, minutes)
    # Match the past support at the start of the model test. At the far boundary the
    # ledger decides whether the scheduled exit can be admitted, not the feature builder.
    first = start + (WINDOW * minutes - 1 + embargo_minutes) * MINUTE
    for t, x in split_contiguous(native_times, native_bars, minutes):
        index = np.flatnonzero((t >= first) & (t + MINUTE < stop) & (np.arange(len(t)) >= WINDOW - 1))
        if len(index):
            yield t[index] + MINUTE, features_at(x, index, minutes)


def marked_sleeve(trades, times, close, checkpoints, cost_bps):
    """Account value sampled hourly from closed trades and observable minute closes."""
    if not len(trades):
        return np.ones(len(checkpoints))
    cost = cost_bps / 10_000
    realized = np.r_[1., np.cumprod(np.maximum(0., 1 + POSITION_FRACTION * (trades['gross_return'] - cost)))]
    completed = np.searchsorted(trades['exit_ms'], checkpoints, side='right')
    equity = realized[completed].copy()
    started = np.searchsorted(trades['entry_ms'], checkpoints, side='right')
    active = started > completed
    if np.any(active):
        indices = np.flatnonzero(active)
        candidate = trades[completed[indices]]
        available = np.searchsorted(times, checkpoints[indices] - MINUTE, side='right') - 1
        known = (available >= 0) & (times[np.maximum(available, 0)] >= candidate['entry_ms'])
        marks = np.where(known, close[np.maximum(available, 0)], candidate['entry_price'])
        mark_return = candidate['side'] * (marks / candidate['entry_price'] - 1)
        equity[indices] *= np.maximum(0., 1 + POSITION_FRACTION * (mark_return - cost))
    return equity


class Outcome:
    def __init__(self, strategy, checkpoints, entry_delay=1):
        self.entry_delay = entry_delay
        self.strategy = strategy
        self.checkpoints = checkpoints
        self.summed_sleeves = {bp: np.zeros(len(checkpoints)) for bp in COSTS_BPS}
        self.gross = []
        self.counts = Counter()
        self.signal_counts = Counter({str(code):0 for code in (-1,0,1)})

    def add(self, signals, t, x, in_universe, stop):
        if signals is not None:
            self.signal_counts.update({str(code): int(np.count_nonzero(signals[1] == code)) for code in (-1,0,1)})
        if not in_universe:
            if signals is not None:
                self.counts['outside_universe'] += int(np.count_nonzero(signals[1]))
            return
        if signals is None:
            for values in self.summed_sleeves.values():
                values += 1
            return
        trades, counts = simulate_symbol(*signals, t, x[:, 1], x[:, 4], self.strategy.horizon, stop,
                                         entry_delay_minutes=self.entry_delay, raw_volume=x[:, 5])
        self.counts.update(counts)
        self.counts['long_trades'] += int(np.count_nonzero(trades['side'] == 1))
        self.counts['short_trades'] += int(np.count_nonzero(trades['side'] == -1))
        if len(trades):
            self.gross.append(trades['gross_return'].copy())
        for bp, values in self.summed_sleeves.items():
            values += marked_sleeve(trades, t, x[:, 4], self.checkpoints, bp)

    def report(self, universe_size):
        strategy = self.strategy
        gross = np.concatenate(self.gross) if self.gross else np.zeros(0)
        curves = {str(bp): values / universe_size for bp, values in self.summed_sleeves.items()}
        stats = {}
        for bp in COSTS_BPS:
            curve = curves[str(bp)]
            net = gross - bp / 10_000
            peak = np.maximum.accumulate(curve)
            stats[str(bp)] = {
                'end_return_pct': float(100 * (curve[-1] - 1)),
                'mean_trade_bps': float(10_000 * net.mean()) if len(net) else None,
                'median_trade_bps': float(10_000 * np.median(net)) if len(net) else None,
                'positive_trades_pct': float(100 * (net > 0).mean()) if len(net) else None,
                'max_drawdown_hourly_pct': float(100 * np.max(1 - curve / np.maximum(peak, 1e-12))),
                'returns_wiping_sleeve': int(np.count_nonzero(POSITION_FRACTION * net <= -1)),
            }
        return {'id': strategy.name, 'task': strategy.task, 'timeframe_minutes': strategy.minutes,
                'horizon_minutes': strategy.horizon, 'entry_delay_minutes': self.entry_delay, 'model_version': strategy.model_version,
                'signal_counts': dict(self.signal_counts), 'signals_scored': sum(self.signal_counts.values()),
                'execution_counts': dict(self.counts), 'scenarios': stats,
                'portfolio_curve': [{'timestamp_utc': iso(t), 'returns_pct': {bp: float(100 * (value[i] - 1))
                                     for bp, value in curves.items()}} for i, t in enumerate(self.checkpoints)]}


def simulate(dataset, models, config, frozen_report):
    files, checksums, fingerprint = inventory(dataset)
    if fingerprint != frozen_report['dataset_fingerprint_sha256']:
        raise ValueError('Source archive differs from the evaluation report')
    first, last = frozen_report['period_utc']
    start, stop = utc_ms(first), utc_ms(last) + DAY
    checkpoints = np.arange(start, stop + HOUR, HOUR, dtype=np.int64)
    methods = frozen_strategies(models, config, fingerprint)
    aggregates = {s.name: [Outcome(s, checkpoints, delay) for delay in (1,2)]
                  for group in methods.values() for s in group}
    grouped = defaultdict(list)
    for file in files:
        grouped[file.stem].append(file)
    accepted = Counter()
    universe = 0
    for number, (_, paths) in enumerate(sorted(grouped.items())):
        times, values = read_csvs(dataset, paths, checksums, accepted)
        in_universe = bool(len(times) and times[0] < start)
        universe += int(in_universe)
        visible = (times >= start) & (times < stop)
        t, x = times[visible], values[visible]
        for minutes, heads in methods.items():
            decisions, labels = [], {s.name: [] for s in heads}
            for decision_times, features in online_windows(t, x, minutes, start, stop, config['embargo_minutes']):
                decisions.append(decision_times)
                reversal, price = (head.predict(features, config['threads_per_timeframe']) for head in heads[:2])
                labels[heads[0].name].append(reversal)
                labels[heads[1].name].append(price)
                if len(heads) == 3:
                    labels[heads[2].name].append(np.where(reversal == price, price, 0).astype(np.int8))
            decisions = np.concatenate(decisions) if decisions else None
            for head in heads:
                signals = (decisions, np.concatenate(labels[head.name])) if decisions is not None else None
                for outcome in aggregates[head.name]:
                    outcome.add(signals, t, x, in_universe, stop)
        if (number + 1) % 40 == 0:
            print(f'Scored {number + 1} / {len(grouped)} instruments (no target labels used)', flush=True)
    if not universe:
        raise ValueError('No instruments observed before the start of the evaluation')
    reports = []
    for main, sensitivity in aggregates.values():
        selected = main.report(universe)
        varied = sensitivity.report(universe)
        assert selected['signal_counts'] == varied['signal_counts']
        selected['delay_stress'] = {k: varied[k] for k in ('entry_delay_minutes','execution_counts','scenarios')}
        reports.append(selected)
    print(f'Emulated {len(reports)} strategies in {universe} fixed capital sleeves.', flush=True)
    for strategy in reports:
        counts = strategy['execution_counts']
        print(strategy['id'], counts.get('trades', 0), f"{strategy['scenarios']['10']['end_return_pct']:+.4f}% at 10 bps", flush=True)
    return {'dataset_fingerprint_sha256':fingerprint, 'period_utc':[first, last], 'universe_size':universe,
            'cost_reference_bps':10, 'cost_round_trip_bps':list(COSTS_BPS), 'portfolio_sample_minutes':60,
            'position_fraction_of_sleeve':POSITION_FRACTION,
            'method': {'signal_time':'last available native candle close UTC',
                       'execution':'same-symbol open of raw 1m candle with positive volume after fixed delay; missing or zero-volume entry cancels',
                       'entry_delay_minutes':1, 'sensitivity_delay_minutes':2,
                       'exit':'raw 1m open with positive volume at signal + horizon, or first later such open before cutoff. Terminal mark uses last close.',
                       'horizon':'3 / 15 / 45 minutes from signal time',
                       'holdings':'one position per instrument, long or symmetric hypothetical short, no overlapping trades',
                       'capital':'equal initial sleeves for pretest symbols; each position uses 10% of then-current sleeve capital; other cash stays flat',
                       'costs':'fixed hypothetical round-trip cost against entry notional, including a reserve in open marks',
                       'limits':'fills are approximations, no actual fees, spread, borrowing, funding, depth, or intraminute liquidation modeled',
                       'data_selection':'same test dates with fresh windows selected from known past-only history; not conditioned on future target labels'},
            'strategies':reports}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--models', type=Path, default=Path('artifacts/timeframes/models'))
    parser.add_argument('--config', default='configs/timeframes.json')
    parser.add_argument('--evaluation', type=Path, default=Path('reports/multitimeframe.json'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/timeframes/trading.json'))
    args=parser.parse_args()
    save_json(args.out, simulate(args.dataset, args.models, load_json(args.config), load_json(args.evaluation)))


if __name__ == '__main__':
    main()
