"""Price direction targets and price-only baselines for contiguous OHLCV bars."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src.common import COLUMNS

PRICE_CLASSES = {-1: 'PRICE_DOWN', 0: 'PRICE_FLAT', 1: 'PRICE_UP'}
UNAVAILABLE = 9
RETURN_HISTORY = 16
BAND_MULTIPLIER = 0.65
BAND_FLOOR = 0.0001
CLOSE_COLUMN = COLUMNS.index('close')


def _horizon(horizon):
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError('Expected a positive integer price horizon in bars')
    return int(horizon)


def _log_close(bars):
    bars = np.asarray(bars, dtype=np.float64)
    if bars.ndim != 2 or bars.shape[1] != len(COLUMNS):
        raise ValueError(f'Expected a matrix of {len(COLUMNS)} canonical bar columns')
    close = bars[:, CLOSE_COLUMN]
    if not np.isfinite(close).all() or np.any(close <= 0):
        raise ValueError('Bar close must be finite and strictly positive')
    return np.log(close)


def _neutral_band(log_close, horizon):
    band = np.full(len(log_close), np.nan, dtype=np.float64)
    if len(log_close) > RETURN_HISTORY:
        recent_changes = sliding_window_view(np.abs(np.diff(log_close)), RETURN_HISTORY)
        step_scale = np.median(recent_changes, axis=1)
        band[RETURN_HISTORY:] = np.maximum(BAND_FLOOR, BAND_MULTIPLIER * np.sqrt(horizon) * step_scale)
    return band


def price_neutral_band(bars, *, horizon=3):
    """Return the neutral decision band known at each anchor; NaN means insufficient past bars."""
    return _neutral_band(_log_close(bars), _horizon(horizon))


def price_targets(bars, *, horizon=3):
    """Label the future close return of one contiguous per-symbol sequence of bars.

    Apply this function separately after splitting at time gaps. The signed
    log return from t to t+h must clear the neutral band to be directional.
    Band estimates use only realized returns through the close of anchor t.
    """
    horizon = _horizon(horizon)
    log_close = _log_close(bars)
    targets = np.full(len(log_close), UNAVAILABLE, dtype=np.int8)
    if len(log_close) <= RETURN_HISTORY + horizon:
        return targets
    stop = len(log_close) - horizon
    realized = log_close[RETURN_HISTORY + horizon:] - log_close[RETURN_HISTORY:stop]
    band = _neutral_band(log_close, horizon)[RETURN_HISTORY:stop]
    targets[RETURN_HISTORY:stop] = np.where(realized > band, 1, np.where(realized < -band, -1, 0))
    return targets


def price_target_spec(horizon=3):
    """Machine-readable marginal label definition for an experiment or model card."""
    return {
        'version': 'forward-close-log-return-v1',
        'horizon_bars': _horizon(horizon),
        'class_mapping': {str(key): value for key, value in PRICE_CLASSES.items()},
        'return': 'log(close[t+h]) - log(close[t])',
        'trailing_return_history_bars': RETURN_HISTORY,
        'neutral_band_multiplier': BAND_MULTIPLIER,
        'neutral_band_floor_log_return': BAND_FLOOR,
        'neutral_band': 'max(floor, multiplier * sqrt(h) * median(abs(last 16 one-bar log returns through t)))',
        'classification': 'Strictly above band is PRICE_UP, strictly below minus band is PRICE_DOWN, otherwise PRICE_FLAT.',
        'unavailable': 'Insufficient trailing history, missing future bars, or a discontinuous segment. Never bridge gaps.',
    }


def price_baselines(x, names, *, horizon=3):
    """Price-only prior three-bar momentum and its signed mean-reversion variant.

    Both abstain for changes within 0.65 times historical volatility scaled
    by sqrt(horizon) or one basis point, whichever is larger. Volatility is
    the already-causal 21-bar standard deviation from the common features.
    """
    horizon = _horizon(horizon)
    feature_names = list(names)
    matrix = np.asarray(x)
    change = matrix[:, feature_names.index('close_log_return_3')]
    scale = matrix[:, feature_names.index('close_volatility_21')]
    if not np.isfinite(change).all() or not np.isfinite(scale).all() or np.any(scale < 0):
        raise ValueError('Invalid features for the price baselines')
    band = np.maximum(BAND_FLOOR, BAND_MULTIPLIER * np.sqrt(horizon) * scale)
    momentum = np.where(change > band, 1, np.where(change < -band, -1, 0)).astype(np.int8)
    return {'close_momentum': momentum, 'close_mean_reversion': -momentum}
