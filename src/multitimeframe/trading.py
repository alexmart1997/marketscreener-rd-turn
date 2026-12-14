"""Deterministic single-symbol ledger for an offline execution simulation."""

import math

import numpy as np

from src.common import MINUTE

TRADE_DTYPE = np.dtype([
    ('signal_close_ms', np.int64),
    ('entry_ms', np.int64),
    ('scheduled_exit_ms', np.int64),
    ('exit_ms', np.int64),
    ('side', np.int8),
    ('entry_price', np.float64),
    ('exit_price', np.float64),
    ('gross_return', np.float64),
    ('delayed_exit', np.bool_),
    ('terminal_exit', np.bool_),
])


def _minute_times(values, name):
    values = np.asarray(values)
    if values.ndim != 1 or (values.size and values.dtype.kind not in 'iu'):
        raise ValueError(f'{name} must be a vector of integer milliseconds')
    values = values.astype(np.int64, copy=False)
    if np.any(values < 0) or np.any(values % MINUTE) or np.any(values[1:] <= values[:-1]):
        raise ValueError(f'{name} must be nonnegative, sorted, unique and on the UTC minute grid')
    return values


def _prices(values, size, eligible, name):
    values = np.asarray(values)
    if values.shape != (size,) or values.dtype.kind not in 'fiu':
        raise ValueError(f'{name} must contain one numeric price per raw timestamp')
    values = values[:eligible].astype(np.float64, copy=False)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError(f'{name} must contain finite positive prices within the scoring interval')
    return values


def simulate_symbol(signal_close_ms, signal_codes, raw_timestamps, raw_open, raw_close,
                    horizon_minutes, stop_ms, *, entry_delay_minutes=1, raw_volume=None):
    """Return a chronological trade ledger and mutually exclusive signal counts.

    Signal times are decision closes and raw timestamps are minute opens. A
    nonzero signal requests the open exactly `entry_delay_minutes` later, with
    no retry if unavailable. Its exit target is the decision time plus the
    horizon. If volume is supplied, only positive-volume rows can fill orders.
    A missing exit fill waits for the first executable open before the cutoff.
    If none exists, the position stays open until the cutoff and is marked at
    the last known candle close, including a zero-volume candle.
    Fees, slippage and sizing are handled outside this single-symbol ledger.
    """
    if not isinstance(horizon_minutes, (int, np.integer)) or isinstance(horizon_minutes, bool) or horizon_minutes < 1:
        raise ValueError('horizon_minutes must be a positive integer')
    if (not isinstance(entry_delay_minutes, (int, np.integer)) or isinstance(entry_delay_minutes, bool)
            or not 0 < entry_delay_minutes < horizon_minutes):
        raise ValueError('entry_delay_minutes must be a positive integer shorter than the horizon')
    if (not isinstance(stop_ms, (int, np.integer)) or isinstance(stop_ms, bool)
            or not 0 <= stop_ms <= np.iinfo(np.int64).max or stop_ms % MINUTE):
        raise ValueError('stop_ms must be an exclusive cutoff on the UTC minute grid')
    horizon_ms, delay_ms, stop_ms = int(horizon_minutes) * MINUTE, int(entry_delay_minutes) * MINUTE, int(stop_ms)
    times = _minute_times(signal_close_ms, 'signal_close_ms')
    codes = np.asarray(signal_codes)
    if (codes.shape != times.shape or (codes.size and codes.dtype.kind not in 'iu')
            or np.any((codes != -1) & (codes != 0) & (codes != 1))):
        raise ValueError('signal_codes must contain one integer in {-1, 0, 1} per decision close')
    raw_times = _minute_times(raw_timestamps, 'raw_timestamps')
    eligible = int(np.searchsorted(raw_times, stop_ms))
    opens = _prices(raw_open, len(raw_times), eligible, 'raw_open')
    closes = _prices(raw_close, len(raw_times), eligible, 'raw_close')
    if raw_volume is not None:
        volume = np.asarray(raw_volume)
        if (volume.shape != raw_times.shape or volume.dtype.kind not in 'fiu'
                or not np.isfinite(volume).all() or np.any(volume < 0)):
            raise ValueError('raw_volume must contain one finite nonnegative volume per raw timestamp')
    raw_times = raw_times[:eligible]
    open_times = raw_times
    if raw_volume is not None:
        executable = volume[:eligible] > 0
        open_times, opens = raw_times[executable], opens[executable]

    directional = np.flatnonzero(codes)
    counts = {'signals': len(directional), 'skipped_busy': 0, 'missing_entry': 0, 'after_cutoff': 0,
              'trades': 0, 'delayed_exits': 0, 'terminal_exits': 0}
    rows = []
    next_decision = -1
    for index in directional:
        close_ms, side = int(times[index]), int(codes[index])
        entry_ms = close_ms + delay_ms
        scheduled_exit_ms = close_ms + horizon_ms
        if scheduled_exit_ms >= stop_ms:
            counts['after_cutoff'] += 1
            continue
        if close_ms < next_decision:
            counts['skipped_busy'] += 1
            continue

        entry = int(np.searchsorted(open_times, entry_ms))
        if entry == len(open_times) or open_times[entry] != entry_ms:
            counts['missing_entry'] += 1
            continue
        entry_price = float(opens[entry])

        exit_index = int(np.searchsorted(open_times, scheduled_exit_ms))
        terminal = exit_index == len(open_times)
        if terminal:
            # A terminal mark is a valuation, not an order filled at this close.
            exit_ms = int(raw_times[-1]) + MINUTE
            exit_price = float(closes[-1])
            next_decision = stop_ms
        else:
            exit_ms = int(open_times[exit_index])
            exit_price = float(opens[exit_index])
            next_decision = exit_ms
        delayed = not terminal and exit_ms > scheduled_exit_ms
        gross = side * (exit_price / entry_price - 1.0)
        if not math.isfinite(gross):
            raise ValueError('Trade return exceeds the finite float64 range')
        rows.append((close_ms, entry_ms, scheduled_exit_ms, exit_ms, side, entry_price, exit_price,
                     gross, delayed, terminal))
        counts['delayed_exits'] += int(delayed)
        counts['terminal_exits'] += int(terminal)
    counts['trades'] = len(rows)
    return np.array(rows, dtype=TRADE_DTYPE), counts
