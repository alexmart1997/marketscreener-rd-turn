"""Validate a frozen export and build feature matrices using fixed UTC splits."""

import argparse
import io
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from src.common import COLUMNS, FEATURE_VERSION, MINUTE, PARTITIONS, WINDOW, counts, load_json, save_json, sha256
from src.features import build, schema, windows
from src.labels import UNAVAILABLE, definition, make_targets

RAW_COLUMNS = ("timestamp", "symbol", *COLUMNS, "signal_barrier")
POWERS = np.array([pow(11400714819323198485, index, 2**64) for index in range(WINDOW)], np.uint64)


def inventory(root):
    checksum_files = list((root / 'manifests').glob('*sha256sums.txt'))
    if len(checksum_files) != 1:
        raise ValueError('Expected exactly one source SHA256 inventory')
    checksums = {}
    for line in checksum_files[0].read_text().splitlines():
        if line.strip():
            checksum, name = line.split(maxsplit=1)
            if name in checksums:
                raise ValueError('Duplicate path in source checksum inventory')
            checksums[name] = checksum
    files = sorted((root / 'raw' / 'marketscreener').glob('*/*.csv'))
    if not files or set(checksums) != {path.relative_to(root).as_posix() for path in files}:
        raise ValueError('CSV inventory differs from source manifest')
    joined = ''.join(f'{checksums[name]}  {name}\n' for name in sorted(checksums))
    return files, checksums, sha256(joined.encode())


def utc_ms(value):
    return int(pd.Timestamp(value, tz='UTC').value // 1_000_000)


def split_spec(config):
    rule = config['label']
    if min(rule.values()) <= 0 or rule['state_ttl'] + rule['separation'] + max(rule['left'], rule['scale_steps']) > WINDOW - 1:
        raise ValueError('Label historical support exceeds configured purge')
    values = config['split_starts_utc']
    boundaries = [utc_ms(values[name]) for name in (*PARTITIONS, 'end')]
    if boundaries != sorted(set(boundaries)):
        raise ValueError('Split dates must be strictly ordered')
    embargo = config['embargo_minutes'] * MINUTE
    return [(start, end, start + (WINDOW - 1) * MINUTE + (embargo if i else 0),
             end - rule['right'] * MINUTE - (embargo if i < len(PARTITIONS) - 1 else 0))
            for i, (start, end) in enumerate(zip(boundaries, boundaries[1:]))]


def read_csvs(root, files, expected, audit):
    timestamps, matrices = [], []
    for path in files:
        raw = path.read_bytes()
        if sha256(raw) != expected[path.relative_to(root).as_posix()]:
            raise ValueError(f'SHA256 mismatch for {path.parent.name}/{path.name}')
        if raw.split(b'\n', 1)[0].decode('utf-8-sig').strip().split(',') != list(RAW_COLUMNS):
            raise ValueError('Unexpected CSV header')
        frame = pd.read_csv(io.BytesIO(raw), usecols=RAW_COLUMNS[:-1], dtype=str, keep_default_na=False)
        audit['files'] += 1
        audit['raw_bytes'] += len(raw)
        audit['rows'] += len(frame)
        audit['blank_input_cells'] += int((frame == '').to_numpy().sum())
        timestamps_float = pd.to_numeric(frame['timestamp'], errors='coerce').to_numpy(dtype=np.float64)
        matrix = frame[list(COLUMNS)].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float64)
        day = utc_ms(path.parent.name)
        valid_time = np.isfinite(timestamps_float) & (timestamps_float >= day) & (timestamps_float < day + 1440 * MINUTE)
        valid_time &= np.remainder(np.where(valid_time, timestamps_float, -1), MINUTE) == 0
        finite = np.isfinite(matrix).all(axis=1)
        valid_symbol = frame['symbol'].to_numpy() == path.stem
        _, open_, high, low, close, volume = matrix.T
        valid_ohlcv = ((low > 0) & (high >= np.maximum(open_, close)) & (low <= np.minimum(open_, close)) & (volume >= 0))
        audit['invalid_time_rows'] += int(np.count_nonzero(~valid_time))
        audit['wrong_symbol_rows'] += int(np.count_nonzero(~valid_symbol))
        audit['nonfinite_feature_rows'] += int(np.count_nonzero(~finite))
        audit['invalid_ohlcv_rows'] += int(np.count_nonzero(finite & ~valid_ohlcv))
        audit['out_of_order_steps'] += int(np.count_nonzero(np.diff(timestamps_float[valid_time]) < 0))
        valid = valid_time & finite & valid_ohlcv & valid_symbol
        audit['rows_rejected_quality'] += int(np.count_nonzero(~valid))
        timestamps.append(timestamps_float[valid].astype(np.int64))
        values = matrix[valid]
        values[values == 0] = 0.0  # Canonicalize signed zeros before fingerprinting windows.
        matrices.append(values)
    times = np.concatenate(timestamps)
    values = np.concatenate(matrices)
    order = times.argsort(kind='stable')
    times, values = times[order], values[order]
    repeated = np.r_[np.diff(times) == 0, False] | np.r_[False, np.diff(times) == 0] if len(times) else np.zeros(0, bool)
    audit['duplicate_timestamp_rows'] += int(repeated.sum())
    return times[~repeated], values[~repeated]


def content_hashes(values):
    row_hash = pd.util.hash_pandas_object(pd.DataFrame(values), index=False).to_numpy(dtype=np.uint64)
    return np.einsum('ij,j->i', sliding_window_view(row_hash, WINDOW), POWERS)


def feature_rows(values, indices, version=FEATURE_VERSION):
    anchored = windows(values)
    return np.concatenate([build(anchored[batch - (WINDOW - 1)], version=version)[1]
                           for batch in np.array_split(indices, (len(indices) + 4095) // 4096)])


def collect(root, config, output):
    files, checksums, fingerprint = inventory(root)
    grouped = defaultdict(list)
    for path in files:
        grouped[path.stem].append(path)
    partitions = split_spec(config)
    feature_version = config.get("feature_schema_version", FEATURE_VERSION)
    feature_schema = schema(feature_version)
    dataset_dates = sorted({p.parent.name for p in files})
    rng = np.random.default_rng(config['seed'])
    tables = {name: defaultdict(list) for name in PARTITIONS}
    all_hashes = {name: [] for name in PARTITIONS}
    audit = Counter()
    labels_by_part = {name: Counter() for name in PARTITIONS}
    sensitivity = {factor: Counter() for factor in (0.5, 0.8)}
    for number, (_, csvs) in enumerate(sorted(grouped.items())):
        if number % 40 == 0:
            print(f'Verifying and processing instruments: {number}/{len(grouped)}', flush=True)
        times, values = read_csvs(root, csvs, checksums, audit)
        time_steps = np.diff(times)
        breaks = np.flatnonzero(time_steps != MINUTE) + 1
        audit['gaps'] += len(breaks)
        audit['missing_minutes_between_observations'] += int((time_steps[breaks - 1] // MINUTE - 1).sum())
        for t, block in zip(np.split(times, breaks), np.split(values, breaks)):
            audit['segments'] += 1
            n = len(block)
            audit['rows_without_64_contiguous_points'] += min(n, WINDOW - 1)
            if n < WINDOW:
                continue
            event, state = make_targets(block[:, 0], config['label'])
            target_ok = (event != UNAVAILABLE) & (state != UNAVAILABLE)
            audit['windows_without_confirmable_targets'] += int((~target_ok[WINDOW - 1:]).sum())
            index = np.arange(WINDOW - 1, n)
            hashes = content_hashes(block)
            right = config['label']['right'] * MINUTE
            for name, (start, end, first, stop) in zip(PARTITIONS, partitions):
                in_range = index[(t[index] >= start) & (t[index] < end)]
                scoped = in_range[(t[in_range] >= first) & (t[in_range] < stop)]
                audit[f'{name}_purged_or_embargoed'] += len(in_range) - len(scoped)
                eligible = scoped[target_ok[scoped]]
                if not len(eligible):
                    continue
                h = hashes[eligible - (WINDOW - 1)]
                all_hashes[name].append(h)
                labels_by_part[name].update(counts(event[eligible]))
                if name == 'train':
                    for coefficient in sensitivity:
                        alternative, _ = make_targets(block[:, 0], {**config['label'], 'coefficient': coefficient})
                        sensitivity[coefficient].update(counts(alternative[scoped]))
                        sensitivity[coefficient]['unavailable'] += int((alternative[scoped] == UNAVAILABLE).sum())
                    rate = np.where(event[eligible] == 0, config['train_neutral_sample_fraction'], config['train_event_sample_fraction'])
                else:
                    rate = 1.0 if name == 'test' else config[f'{name}_sample_fraction']
                keep = rng.random(len(eligible)) < rate if name != 'test' else np.ones(len(eligible), bool)
                selected = eligible[keep]
                if not len(selected):
                    continue
                table = tables[name]
                table['x'].append(feature_rows(block, selected, feature_version))
                table['event'].append(event[selected])
                table['state'].append(state[selected])
                table['timestamp'].append(t[selected])
                table['available_at'].append(t[selected] + right)
                table['symbol'].append(np.full(len(selected), number, np.uint16))
                table['window_hash'].append(h[keep])
                table['sample_rate'].append(np.broadcast_to(rate, (len(eligible),))[keep].astype(np.float32))
    parts = {}
    earlier = np.empty(0, np.uint64)
    for name, (start, end, first, stop) in zip(PARTITIONS, partitions):
        if not all_hashes[name] or not tables[name]:
            raise ValueError(f'Partition {name} has no usable rows')
        table = {key: np.concatenate(chunks) for key, chunks in tables.pop(name).items()}
        full_hashes = np.concatenate(all_hashes.pop(name))
        unique = np.unique(full_hashes)
        duplicate = np.intersect1d(earlier, unique, assume_unique=True)
        if len(duplicate):
            keep = ~np.isin(table['window_hash'], duplicate)
            table = {key: val[keep] for key, val in table.items()}
        if np.intersect1d(earlier, np.unique(table['window_hash']), assume_unique=True).size:
            raise AssertionError('Window duplication across splits')
        earlier = np.union1d(earlier, unique)
        t = table['timestamp']
        if not len(t) or np.min(t) < first or np.max(t) >= stop or np.max(table['available_at']) >= end:
            raise AssertionError('Feature or label support crossed the temporal boundary')
        order = np.lexsort((t, table['symbol']))
        if np.any((np.diff(t[order]) == 0) & (np.diff(table['symbol'][order]) == 0)):
            raise AssertionError('Duplicate symbol and timestamp')
        np.savez(output / f'{name}.npz', **table)
        parts[name] = {
            'total_eligible_before_deduplication': len(full_hashes), 'model_rows': len(t),
            'event_counts': counts(table['event']), 'state_counts': counts(table['state']),
            'cross_partition_duplicate_windows_removed': int(np.isin(full_hashes, duplicate).sum()) if len(duplicate) else 0,
            'start_utc': pd.to_datetime(start, unit='ms', utc=True).isoformat(),
            'end_exclusive_utc': pd.to_datetime(end, unit='ms', utc=True).isoformat(),
            'first_allowed_anchor_ms': first, 'end_exclusive_anchor_ms': stop,
            'earliest_feature_ms': int(t.min() - (WINDOW - 1) * MINUTE),
            'latest_label_available_ms': int(table['available_at'].max()),
        }
        print(f'{name}: {len(t):,} rows for modeling', flush=True)
    expected_dates = pd.date_range(dataset_dates[0], config['split_starts_utc']['end'], inclusive='left')
    present_dates = set(dataset_dates)
    summary = {
        'dataset_version': config['dataset_version'], 'dataset_fingerprint_sha256': fingerprint,
        'fingerprint_method': 'SHA256 of canonical sorted lines of verified file SHA256 and relative path',
        'source_inventory_verified': True, 'date_first': dataset_dates[0], 'date_last': dataset_dates[-1],
        'dates_available': len(present_dates),
        'missing_dates': [date.date().isoformat() for date in expected_dates if date.date().isoformat() not in present_dates],
        'distinct_symbols': len(grouped), 'signal_barrier_policy': 'Header presence checked; values never parsed into the pipeline.',
        'audit': dict(audit), 'partitions': parts,
        'embargo_minutes': config['embargo_minutes'], 'feature_lookback_minutes': WINDOW - 1,
        'future_label_horizon_minutes': config['label']['right'], 'cross_partition_leakage_checks_passed': True,
        'config_sha256': sha256(str(config).encode()),
    }
    save_json(output / 'dataset-manifest.json', summary)
    save_json(output / 'feature-schema.json', feature_schema)
    save_json(output / 'label-definition.json', definition(config['label'], fingerprint, labels_by_part, sensitivity))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--config', default='configs/october.json')
    parser.add_argument('--out', type=Path, default=Path('artifacts/cache'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    collect(args.dataset, load_json(args.config), args.out)


if __name__ == '__main__':
    main()
