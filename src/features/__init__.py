"""Causal feature builder shared by history and the online runner."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src.common import COLUMNS, ENHANCED_FEATURE_VERSION, FEATURE_VERSION, WINDOW
from src.features.kinetics import recent_dynamics

EPSILON = 1e-10
SCALES = (3, 8, 21, 63)
LAGS = (1, 2, 3, 5, 8, 13, 21, 32, 63)


def windows(values):
    return sliding_window_view(values, WINDOW, axis=0).swapaxes(1, 2)


def build(batch, version=FEATURE_VERSION):
    if version not in (FEATURE_VERSION, ENHANCED_FEATURE_VERSION):
        raise ValueError(f"Unsupported feature schema: {version}")
    batch = np.asarray(batch, dtype=np.float64)
    if batch.ndim != 3 or batch.shape[1:] != (WINDOW, len(COLUMNS)) or not np.isfinite(batch).all():
        raise ValueError("Expected finite (n, 64, 6) input")
    rd, open_, high, low, close, volume = batch.transpose(2, 0, 1)
    if np.any(close <= 0) or np.any(open_ <= 0) or np.any(low <= 0) or np.any(high <= 0) or np.any(volume < 0):
        raise ValueError("Nonpositive OHLC or negative volume")
    rd_step = np.diff(rd, axis=1)
    close_step = np.diff(np.log(close), axis=1)
    log_volume = np.log1p(volume)
    rd_scale = np.maximum(np.abs(rd_step[:, -21:]).mean(axis=1), EPSILON)
    target_scale = np.maximum(np.abs(rd_step[:, -16:]).mean(axis=1), EPSILON)
    preceding = rd[:, -4:-1]
    before_last_step = rd_step[:, -9:-1]
    candle_range = np.maximum(high[:, -1] - low[:, -1], EPSILON)
    feature = {
        "rd_level": rd[:, -1],
        "rd_step_per_volatility": rd_step[:, -1] / rd_scale,
        "rd_acceleration": (rd_step[:, -1] - rd_step[:, -2]) / rd_scale,
        "rd_incoming_slope": (rd[:, -2] - rd[:, -5]) / rd_scale,
        "rd_step_vs_preceding_mean": (rd_step[:, -1] - rd_step[:, -5:-1].mean(axis=1)) / rd_scale,
        "rd_step_vs_previous_extreme": (rd[:, -1] - (rd[:, -4:-1].max(axis=1) + rd[:, -4:-1].min(axis=1)) / 2) / rd_scale,
        "rd_distance_above_local_floor": (rd[:, -1] - preceding.min(axis=1)) / target_scale,
        "rd_distance_below_local_ceiling": (preceding.max(axis=1) - rd[:, -1]) / target_scale,
        "rd_last_step_over_scale_16": rd_step[:, -1] / target_scale,
        "rd_impulse_vs_previous_steps": rd_step[:, -1] / np.maximum(np.abs(before_last_step).mean(axis=1), EPSILON),
        "rd_fast_slow_variation_ratio": np.abs(rd_step[:, -3:]).mean(axis=1) / rd_scale,
        "rd_retreat_from_previous_8_hi": (rd[:, -1] - rd[:, -9:-1].max(axis=1)) / rd_scale,
        "rd_rebound_from_previous_8_lo": (rd[:, -1] - rd[:, -9:-1].min(axis=1)) / rd_scale,
        "close_step_signed_rd_agreement": np.sign(close_step[:, -1] * rd_step[:, -1]),
        "bar_body_return": np.log(close[:, -1] / open_[:, -1]),
        "bar_range_return": np.log(high[:, -1] / low[:, -1]),
        "bar_upper_wick_share": (high[:, -1] - np.maximum(close[:, -1], open_[:, -1])) / candle_range,
        "bar_lower_wick_share": (np.minimum(close[:, -1], open_[:, -1]) - low[:, -1]) / candle_range,
        "bar_open_gap": np.log(open_[:, -1] / close[:, -2]),
    }
    for lag in LAGS:
        feature[f"rd_change_{lag}"] = (rd[:, -1] - rd[:, -lag-1]) / rd_scale
        feature[f"close_log_return_{lag}"] = np.log(close[:, -1] / close[:, -lag-1])
    for length in SCALES:
        tail = rd[:, -length:]
        tail_step = rd_step[:, -length:]
        tail_volume = log_volume[:, -length:]
        hi = tail.max(axis=1)
        lo = tail.min(axis=1)
        feature[f"rd_range_position_{length}"] = (tail[:, -1] - lo) / np.maximum(hi - lo, EPSILON)
        feature[f"rd_zscore_{length}"] = (tail[:, -1] - tail.mean(axis=1)) / np.maximum(tail.std(axis=1), EPSILON)
        feature[f"rd_variation_{length}"] = np.abs(tail_step).mean(axis=1)
        feature[f"rd_positive_step_share_{length}"] = (tail_step > 0).mean(axis=1)
        feature[f"rd_efficiency_{length}"] = tail_step.sum(axis=1) / np.maximum(np.abs(tail_step).sum(axis=1), EPSILON)
        feature[f"close_volatility_{length}"] = close_step[:, -length:].std(axis=1)
        feature[f"close_donchian_position_{length}"] = (close[:, -1] - low[:, -length:].min(axis=1)) / np.maximum(high[:, -length:].max(axis=1) - low[:, -length:].min(axis=1), EPSILON)
        feature[f"volume_log_surprise_{length}"] = tail_volume[:, -1] - tail_volume.mean(axis=1)
        feature[f"volume_log_zscore_{length}"] = feature[f"volume_log_surprise_{length}"] / np.maximum(tail_volume.std(axis=1), EPSILON)
    if version == ENHANCED_FEATURE_VERSION:
        feature.update(recent_dynamics(rd, close_step, open_, high, low, close, rd_step, rd_scale, log_volume))
    matrix = np.column_stack(list(feature.values())).astype(np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite derived feature")
    return list(feature), matrix


def schema(version=FEATURE_VERSION):
    names, _ = build(np.ones((1, WINDOW, len(COLUMNS))), version=version)
    return {
        "feature_schema_version": version,
        "feature_columns": list(COLUMNS),
        "window_length": WINDOW,
        "window_order": "oldest_to_newest",
        "feature_names": names,
        "normalization_spec": "Per-window causal RD scale, z-scores, returns and log1p volume. No fitted scaler.",
        "matrix_dtype": "float32",
    }
