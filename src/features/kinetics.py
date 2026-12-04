"""Version 2 features for the RD path and contemporaneous market dynamics."""

import numpy as np

EPSILON = 1e-10


def past_support(center, past, threshold):
    below = (center < past.min(axis=1)) & (past.max(axis=1) - center >= threshold)
    above = (center > past.max(axis=1)) & (center - past.min(axis=1) >= threshold)
    return below.astype(np.int8) - above.astype(np.int8)


def trailing_shape(signal, length, scale):
    """Fit a line through the preceding levels and compare the latest point to it."""
    history = signal[:, -length - 1:-1]
    offsets = np.arange(length) - (length - 1) / 2
    mean = history.mean(axis=1)
    slope = np.sum((history - mean[:, None]) * offsets, axis=1) / np.dot(offsets, offsets)
    expected = mean + slope * (length + 1) / 2
    return slope / scale, (signal[:, -1] - expected) / scale


def recent_dynamics(rd, close_step, open_, high, low, close, rd_step, rd_scale, log_volume):
    signed = np.sign(rd_step)
    price_scale = np.maximum(close_step[:, -22:-1].std(axis=1), EPSILON)
    rd_left_threshold = np.maximum(EPSILON, 0.65 * np.abs(rd_step[:, -16:]).mean(axis=1))
    eligible_side = past_support(rd[:, -1], rd[:, -4:-1], rd_left_threshold)

    # This candidate's last confirmation bar is the current bar. Its raw sign is
    # available now, even though the target for the current bar still has a future leg.
    prior_center = rd[:, -4]
    prior_threshold = np.maximum(EPSILON, 0.65 * np.abs(rd_step[:, -19:-3]).mean(axis=1))
    prior_left = past_support(prior_center, rd[:, -7:-4], prior_threshold)
    prior_right = past_support(prior_center, rd[:, -3:], prior_threshold)
    prior_confirmed = np.where(prior_left == prior_right, prior_left, 0)

    body = (np.log(close) - np.log(open_)) / price_scale[:, None]
    ranges = (np.log(high) - np.log(low)) / price_scale[:, None]
    result = {
        'known_rd_candidate_side': eligible_side,
        'known_raw_candidate_three_minutes_ago': prior_confirmed,
        'rd_latest_run': np.cumprod(signed[:, -12:][:, ::-1] == signed[:, -1:], axis=1).sum(axis=1) * signed[:, -1],
        'rd_distinct_steps_8': np.count_nonzero(rd_step[:, -8:], axis=1),
        'rd_lagged_step_volatility': np.abs(rd_step[:, -17:-1]).mean(axis=1) / rd_scale,
        'rd_latest_step_rank': (rd_step[:, -22:-1] < rd_step[:, -1:]).mean(axis=1),
        'close_latest_step_rank': (close_step[:, -22:-1] < close_step[:, -1:]).mean(axis=1),
        'close_latest_range_share': ranges[:, -1] / np.maximum(ranges[:, -22:-1].mean(axis=1), EPSILON),
        'close_body_to_range': body[:, -1] / np.maximum(ranges[:, -1], EPSILON),
        'volume_latest_rank': (log_volume[:, -22:-1] < log_volume[:, -1:]).mean(axis=1),
    }
    for lag in (0, 1, 2, 3, 4, 6, 8):
        result[f'rd_single_step_lag_{lag}'] = rd_step[:, -1 - lag] / rd_scale
        result[f'close_single_step_lag_{lag}'] = close_step[:, -1 - lag] / price_scale
    for lag in (1, 2, 3):
        result[f'close_body_lag_{lag}'] = body[:, -1 - lag]
        result[f'close_range_lag_{lag}'] = ranges[:, -1 - lag]
        result[f'volume_log_delta_lag_{lag}'] = log_volume[:, -1] - log_volume[:, -1 - lag]
    log_close = np.log(close)
    for length in (5, 13, 29):
        result[f'rd_prior_slope_{length}'], result[f'rd_trend_innovation_{length}'] = trailing_shape(rd, length, rd_scale)
        result[f'close_prior_slope_{length}'], result[f'close_trend_innovation_{length}'] = trailing_shape(log_close, length, price_scale)
    for length in (8, 21, 45):
        r = rd_step[:, -length - 1:-1] / rd_scale[:, None]
        p = close_step[:, -length - 1:-1] / price_scale[:, None]
        dr, dp = r - r.mean(axis=1, keepdims=True), p - p.mean(axis=1, keepdims=True)
        cross = (dr * dp).mean(axis=1)
        beta = cross / np.maximum(np.square(dp).mean(axis=1), EPSILON)
        result[f'rd_close_step_correlation_{length}'] = cross / np.maximum(dr.std(axis=1) * dp.std(axis=1), EPSILON)
        result[f'rd_close_step_residual_{length}'] = (rd_step[:, -1] / rd_scale - r.mean(axis=1)
                                                     - beta * (close_step[:, -1] / price_scale - p.mean(axis=1)))
        result[f'rd_step_direction_flip_share_{length}'] = (signed[:, -length:] * signed[:, -length - 1:-1] < 0).mean(axis=1)
    return result
