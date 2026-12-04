"""Produce one reproducible offline demonstration on the approved history."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.common import EVENTS, MINUTE, WINDOW, load_json, save_json
from src.data import inventory, read_csvs, utc_ms
from src.labels import UNAVAILABLE, make_targets
from src.multitimeframe.bars import aggregate_bars, split_contiguous
from src.multitimeframe.data import support
from src.multitimeframe.predict import forecast_fixture
from src.multitimeframe.price import PRICE_CLASSES, price_targets


def realized_at(t, x, anchor, frames, config):
    labels = []
    for minutes in frames:
        times, bars = aggregate_bars(t, x, minutes)
        position = int(np.searchsorted(times, anchor))
        if position >= len(times) or times[position] != anchor:
            return None
        reversal, _ = make_targets(bars[:, 0], config['label'])
        price = price_targets(bars, horizon=config['price_horizon_bars'])
        if reversal[position] == UNAVAILABLE or price[position] == UNAVAILABLE:
            return None
        labels.extend((
            {'task': 'reversal', 'timeframe_minutes': minutes, 'realized_class': EVENTS[int(reversal[position])],
             'available_at_ms': anchor + (1 + minutes * config['label']['right']) * MINUTE},
            {'task': 'price_direction', 'timeframe_minutes': minutes, 'realized_class': PRICE_CLASSES[int(price[position])],
             'available_at_ms': anchor + (1 + minutes * config['price_horizon_bars']) * MINUTE},
        ))
    return labels


def replay(dataset, models, config):
    files, checksums, fingerprint = inventory(dataset)
    start = config['split_starts_utc']['test']
    end = config['split_starts_utc']['end']
    frames = config['timeframes']
    largest = max(frames)
    history = WINDOW * largest
    future = largest * max(config['label']['right'], config['price_horizon_bars'])
    _, _, first, last = support(config, largest)[-1]
    grouped = defaultdict(list)
    for file in files:
        if start <= file.parent.name < end:
            grouped[file.stem].append(file)
    if not grouped or utc_ms(start) >= utc_ms(end):
        raise ValueError('No raw files for the retrospective period')
    for symbol in sorted(grouped):
        times, values = read_csvs(dataset, grouped[symbol], checksums, Counter())
        for t, x in split_contiguous(times, values, 1):
            for i in range(history - 1, len(t) - future):
                anchor = int(t[i])
                close = anchor + MINUTE
                if not first <= anchor <= last or close % (largest * MINUTE):
                    continue
                realized = realized_at(t[:i + future + 1], x[:i + future + 1], anchor, frames, config)
                if realized is None:
                    continue
                known = slice(i - history + 1, i + 1)
                fixture = {'as_of_ms': close, 'timestamps': t[known].tolist(), 'features': x[known].tolist()}
                forecasts = forecast_fixture(fixture, models, frames)
                if forecasts['status'] != 'predicted':
                    raise ValueError('Expected both model heads to load at every timeframe')
                return {'status': 'predicted', 'dataset_fingerprint_sha256': fingerprint,
                        'instrument': 'учебный инструмент A', 'selection': 'First eligible synchronized snapshot in deterministic order',
                        'as_of_ms': close, 'forecasts': forecasts['forecasts'], 'realized_after_the_forecast': realized}
    raise ValueError('No eligible synchronized snapshot found')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--models', type=Path, default=Path('artifacts/timeframes/models'))
    parser.add_argument('--config', default='configs/timeframes.json')
    parser.add_argument('--out', type=Path, default=Path('artifacts/timeframes/defense-replay.json'))
    args = parser.parse_args()
    result = replay(args.dataset, args.models, load_json(args.config))
    save_json(args.out, result)
    print(f'Wrote {len(result["forecasts"])} forecasts and their separate outcome records to {args.out}')


if __name__ == '__main__':
    main()
