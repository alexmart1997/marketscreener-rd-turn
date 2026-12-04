"""Build complete UTC bars from per-instrument minute candles."""

import numpy as np

from src.common import COLUMNS, MINUTE


def _step_ms(minutes):
    if (isinstance(minutes, bool) or not isinstance(minutes, (int, np.integer))
            or minutes <= 0 or 1440 % minutes):
        raise ValueError('Timeframe must be a positive whole number of minutes dividing a UTC day')
    return int(minutes) * MINUTE


def _checked_input(timestamps, values):
    times = np.asarray(timestamps)
    candles = np.asarray(values)
    if times.ndim != 1 or (times.size and times.dtype.kind not in 'iu'):
        raise ValueError('Timestamps must be a one-dimensional array of integer milliseconds')
    if candles.shape == (0,):
        candles = candles.reshape(0, len(COLUMNS))
    if candles.shape != (len(times), len(COLUMNS)) or candles.dtype.kind not in 'iuf':
        raise ValueError('Expected one numeric RD/OHLCV row per timestamp')

    times = times.astype(np.int64, copy=False)
    candles = candles.astype(np.float64, copy=False)
    if np.any(times < 0) or np.any(times % MINUTE) or np.any(times[1:] <= times[:-1]):
        raise ValueError('Timestamps must be sorted, unique and on the UTC minute grid')
    if not np.isfinite(candles).all():
        raise ValueError('Candles must contain finite values')
    _, open_, high, low, close, volume = candles.T
    if np.any((low <= 0) | (low > np.minimum(open_, close)) | (high < np.maximum(open_, close)) | (volume < 0)):
        raise ValueError('Candles must have valid OHLCV values')
    return times, candles


def aggregate_bars(timestamps, values, minutes):
    """Return complete UTC buckets and the final source candle's timestamp.

    Source timestamps are candle-open times. A returned bar becomes available
    after the final one-minute candle closes, at its timestamp plus one minute.
    Missing minutes, including partial first or latest buckets, are not filled.
    """
    step = _step_ms(minutes)
    times, candles = _checked_input(timestamps, values)
    if minutes == 1 or not len(times):
        return times, candles

    buckets = times // step
    starts = np.r_[0, np.flatnonzero(buckets[1:] != buckets[:-1]) + 1]
    counts = np.diff(np.r_[starts, len(times)])
    starts = starts[(counts == minutes) & (times[starts] % step == 0)]
    if not len(starts):
        return times[:0], candles[:0]

    # Offsets cannot cross a bucket: timestamps are unique on the minute grid
    # and exactly `minutes` observations were found in each retained bucket.
    block = candles[starts[:, None] + np.arange(minutes)]
    with np.errstate(over='ignore'):
        volume = block[:, :, 5].sum(axis=1)
    if not np.isfinite(volume).all():
        raise ValueError('Aggregated candle volume exceeds float64 range')
    aggregated = np.column_stack((block[:, -1, 0], block[:, 0, 1], block[:, :, 2].max(axis=1),
                                  block[:, :, 3].min(axis=1), block[:, -1, 4], volume))
    return times[starts + minutes - 1], aggregated


def split_contiguous(timestamps, values, minutes):
    """Yield nonempty sections where adjacent bars are exactly one timeframe apart."""
    step = _step_ms(minutes)
    times, candles = _checked_input(timestamps, values)
    if len(times):
        breaks = np.flatnonzero(np.diff(times) != step) + 1
        boundaries = np.r_[0, breaks, len(times)]
        for first, stop in zip(boundaries[:-1], boundaries[1:]):
            yield times[first:stop], candles[first:stop]
