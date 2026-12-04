"""Verify and aggregate one frozen export; prepare both tasks at each timeframe."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.common import MINUTE, PARTITIONS, WINDOW, counts, load_json, save_json, sha256
from src.data import content_hashes, inventory, read_csvs, utc_ms
from src.features import windows
from src.labels import UNAVAILABLE, make_targets
from src.multitimeframe.bars import aggregate_bars, split_contiguous
from src.multitimeframe.context import build_context, context_schema
from src.multitimeframe.price import price_target_spec, price_targets


def support(config, minutes):
    dates = config['split_starts_utc']
    edges = [utc_ms(dates[name]) for name in (*PARTITIONS, 'end')]
    if edges != sorted(set(edges)):
        raise ValueError('Split dates must be strictly ordered')
    embargo = config['embargo_minutes'] * MINUTE
    footprint = (WINDOW * minutes - 1) * MINUTE
    horizon = max(config['label']['right'], config['price_horizon_bars']) * minutes * MINUTE
    return [(start, end, start + footprint + (embargo if i else 0),
             end - horizon - MINUTE - (embargo if i < len(PARTITIONS) - 1 else 0))
            for i, (start, end) in enumerate(zip(edges, edges[1:]))]


def features_at(block, index, minutes):
    w = windows(block)
    chunks = np.array_split(index, (len(index) + 4095) // 4096)
    return np.concatenate([build_context(w[group - (WINDOW - 1)], minutes)[1] for group in chunks])


class FrameCache:
    def __init__(self, minutes, config, output):
        self.minutes, self.config, self.output = minutes, config, output
        self.rules = support(config, minutes)
        self.sampling = config['per_timeframe'][str(minutes)]
        self.horizon = max(config['label']['right'], config['price_horizon_bars']) * minutes * MINUTE
        self.rng = np.random.default_rng(config['seed'] + minutes)
        self.tables = {name: defaultdict(list) for name in PARTITIONS}
        self.all_hashes = {name: [] for name in PARTITIONS}
        self.audit = Counter()
        self.symbols = set()

    def append_symbol(self, timestamps, values, number):
        times, bars = aggregate_bars(timestamps, values, self.minutes)
        self.audit['closed_bars'] += len(times)
        self.audit['one_minute_rows_in_closed_bars'] += len(times) * self.minutes
        for t, block in split_contiguous(times, bars, self.minutes):
            self.audit['segments'] += 1
            self.audit['warmup_bars'] += min(len(t), WINDOW - 1)
            if len(t) < WINDOW:
                continue
            event, _ = make_targets(block[:, 0], self.config['label'])
            price = price_targets(block, horizon=self.config['price_horizon_bars'])
            available = (event != UNAVAILABLE) & (price != UNAVAILABLE)
            self.audit['bars_without_both_targets'] += int((~available[WINDOW - 1:]).sum())
            eligible = np.flatnonzero(available[WINDOW - 1:]) + WINDOW - 1
            if not len(eligible):
                continue
            self.symbols.add(number)
            hashes = content_hashes(block)
            for name, (_, _, first, last) in zip(PARTITIONS, self.rules):
                indices = eligible[(t[eligible] >= first) & (t[eligible] <= last)]
                if not len(indices):
                    continue
                h = hashes[indices - WINDOW + 1]
                self.all_hashes[name].append(h)
                if name == 'train':
                    rate = np.where(event[indices] == 0, self.sampling['neutral_sample'], self.sampling['event_sample'])
                else:
                    rate = np.full(len(indices), 1.0 if name == 'test' else self.sampling['background_sample'])
                keep = self.rng.random(len(indices)) < rate if name != 'test' else np.ones(len(indices), bool)
                idx = indices[keep]
                if not len(idx):
                    continue
                table = self.tables[name]
                for key, value in {
                    'x': features_at(block, idx, self.minutes), 'event': event[idx], 'price': price[idx],
                    'timestamp': t[idx], 'window_hash': h[keep], 'sample_rate': rate[keep].astype(np.float32),
                    'symbol': np.full(len(idx), number, np.uint16),
                }.items():
                    table[key].append(value)

    def save(self, fingerprint, raw):
        self.output.mkdir(parents=True, exist_ok=True)
        partitions = {}
        earlier = np.empty(0, np.uint64)
        for name, (start, end, first, last) in zip(PARTITIONS, self.rules):
            table = {key: np.concatenate(chunks) for key, chunks in self.tables.pop(name).items()}
            if not table:
                raise ValueError(f'Empty {self.minutes}m partition: {name}')
            hashes = np.concatenate(self.all_hashes.pop(name))
            unique = np.unique(hashes)
            duplicate = np.intersect1d(earlier, unique, assume_unique=True)
            earlier = np.union1d(earlier, unique)
            if len(duplicate):
                keep = ~np.isin(table['window_hash'], duplicate)
                table = {key: values[keep] for key, values in table.items()}
            t = table['timestamp']
            key = np.lexsort((t, table['symbol']))
            duplicate_key = np.any((np.diff(t[key]) == 0) & (np.diff(table['symbol'][key]) == 0))
            if duplicate_key or t.min() < first or t.max() > last:
                raise ValueError('Duplicate key or temporal support outside the permitted split')
            np.savez(self.output / f'{name}.npz', **table)
            partitions[name] = {
                'raw_interval_ms': [start, end], 'anchor_interval_ms': [first, last], 'selected_rows': len(t),
                'full_eligible_before_sampling': len(hashes), 'turn_counts': counts(table['event']),
                'price_counts': counts(table['price']),
                'windows_removed_across_splits': int(np.isin(hashes, duplicate).sum()) if len(duplicate) else 0,
                'oldest_raw_minute_start_ms': int(t.min() - (WINDOW * self.minutes - 1) * MINUTE),
                'last_target_available_ms': int(t.max() + self.horizon + MINUTE),
            }
            print(f'{self.minutes}m / {name}: {len(t):,} rows', flush=True)
        save_json(self.output / 'manifest.json', {
            'dataset_version': self.config['dataset_version'], 'dataset_fingerprint_sha256': fingerprint,
            'config_sha256': sha256(str(self.config).encode()), 'minutes': self.minutes,
            'input_bars': WINDOW, 'input_raw_minutes': WINDOW * self.minutes, 'close_observed_after_anchor_minutes': 1,
            'event_definition_bars': self.config['label'], 'price_definition': price_target_spec(self.config['price_horizon_bars']),
            'feature_names': context_schema(self.minutes), 'raw_audit': dict(raw), 'bars_audit': dict(self.audit),
            'symbols_with_eligible_windows': len(self.symbols), 'partitions': partitions,
        })


def collect(dataset, config, path):
    files, checksums, fingerprint = inventory(dataset)
    grouped = defaultdict(list)
    for file in files:
        grouped[file.stem].append(file)
    frames = [FrameCache(minutes, config, path / str(minutes)) for minutes in config['timeframes']]
    audit = Counter()
    for number, (_, files) in enumerate(sorted(grouped.items())):
        if number % 40 == 0:
            print(f'Checking and aggregating instruments: {number}/{len(grouped)}', flush=True)
        times, values = read_csvs(dataset, files, checksums, audit)
        for frame in frames:
            frame.append_symbol(times, values, number)
    for frame in frames:
        frame.save(fingerprint, audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--config', default='configs/timeframes.json')
    parser.add_argument('--out', type=Path, default=Path('artifacts/timeframes/cache'))
    args = parser.parse_args()
    collect(args.dataset, load_json(args.config), args.out)


if __name__ == '__main__':
    main()
