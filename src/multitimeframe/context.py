"""Summaries of trailing groups that are complete at the current forecast anchor."""

import numpy as np

from src.common import COLUMNS, ENHANCED_FEATURE_VERSION, WINDOW
from src.features import build

CONTEXT_VERSION = 'causal-pooled-ohlcv-v1'
GROUP_SIZES = (3, 5, 15)


def build_context(batch, minutes):
    batch = np.asarray(batch, dtype=np.float64)
    names, base = build(batch, version=ENHANCED_FEATURE_VERSION)
    if minutes != 1:
        names = [name.replace('three_minutes_ago', 'three_bars_ago') for name in names]
    features = {}
    for size in GROUP_SIZES:
        # These groups are anchored to the last base bar of each example. Calendar
        # aligned resampling of the native timeframe happens earlier in bars.py.
        groups = WINDOW // size
        grouped = batch[:, -groups * size:].reshape(len(batch), groups, size, len(COLUMNS))
        rd = grouped[:, :, -1, 0]
        open_ = grouped[:, :, 0, 1]
        high = grouped[:, :, :, 2].max(axis=2)
        low = grouped[:, :, :, 3].min(axis=2)
        close = grouped[:, :, -1, 4]
        volume = np.log1p(grouped[:, :, :, 5].sum(axis=2))
        rd_steps = np.diff(rd, axis=1)
        close_steps = np.diff(np.log(close), axis=1)
        body = np.log(close / open_)
        candle_range = np.log(high / low)
        rd_scale = np.maximum(1e-10, np.abs(rd_steps).mean(axis=1))
        close_scale = np.maximum(1e-10, np.abs(close_steps).mean(axis=1))
        range_scale = np.maximum(1e-10, candle_range[:, :-1].mean(axis=1))
        data = {
            'rd_last_step': rd_steps[:, -1] / rd_scale,
            'rd_acceleration': (rd_steps[:, -1] - rd_steps[:, -2]) / rd_scale,
            'rd_last_vs_prior_range': (rd[:, -1] - rd[:, :-1].mean(axis=1)) / rd_scale,
            'rd_up_steps': (rd_steps > 0).mean(axis=1),
            'rd_last_vs_window_trend': np.sign(rd_steps[:, -1] * rd_steps.sum(axis=1)),
            'close_last_step': close_steps[:, -1] / close_scale,
            'close_step_change': (close_steps[:, -1] - close_steps[:, -2]) / close_scale,
            'close_std': close_steps.std(axis=1),
            'close_body_surprise': (body[:, -1] - body[:, :-1].mean(axis=1)) / close_scale,
            'range_surprise': candle_range[:, -1] / range_scale,
            'close_position': (close[:, -1] - low[:, -1]) / np.maximum(1e-10, high[:, -1] - low[:, -1]),
            'terminal_log_volume_diff': volume[:, -1] - volume[:, :-1].mean(axis=1),
            'rd_close_direction_agreement': (np.sign(rd_steps) == np.sign(close_steps)).mean(axis=1),
        }
        features.update({f'pooled_{size}_bars_{key}': value for key, value in data.items()})
    extra = np.column_stack(list(features.values())).astype(np.float32)
    if not np.isfinite(extra).all():
        raise ValueError('Nonfinite pooled feature')
    return [*names, *features], np.column_stack((base, extra))


def context_schema(minutes):
    return build_context(np.ones((1, WINDOW, len(COLUMNS))), minutes)[0]
