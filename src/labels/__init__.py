"""Deterministic targets on a single contiguous minute segment."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

UNAVAILABLE = 9


def make_targets(rd, rule):
    left = rule["left"]
    right = rule["right"]
    scale_steps = rule["scale_steps"]
    separation = rule["separation"]
    ttl = rule["state_ttl"]
    start = max(left, scale_steps)
    rows = len(rd)
    event = np.full(rows, UNAVAILABLE, np.int8)
    state = event.copy()
    if rows <= start + right + ttl + separation:
        return event, state

    index = np.arange(start, rows - right)
    past = sliding_window_view(rd, left)[index - left]
    future = sliding_window_view(rd, right)[index + 1]
    center = rd[index]
    past_scale = np.mean(np.abs(sliding_window_view(np.diff(rd), scale_steps)[index - scale_steps]), axis=1)
    threshold = np.maximum(1e-10, rule["coefficient"] * past_scale)
    rise_after_dip = np.minimum(past.max(axis=1), future.max(axis=1)) - center >= threshold
    fall_after_peak = center - np.maximum(past.min(axis=1), future.min(axis=1)) >= threshold
    neighbor_min = np.minimum(past.min(axis=1), future.min(axis=1))
    neighbor_max = np.maximum(past.max(axis=1), future.max(axis=1))
    raw = np.zeros(rows, np.int8)
    raw[index[(center < neighbor_min) & rise_after_dip]] = 1
    raw[index[(center > neighbor_max) & fall_after_peak]] = -1
    ambiguous = ((center == neighbor_min) & rise_after_dip) | ((center == neighbor_max) & fall_after_peak)
    # A candidate must be isolated from earlier candidates by at least `separation` bars.
    latest_candidate = np.maximum.accumulate(np.where(raw != 0, np.arange(rows), -rows))
    isolated = index - latest_candidate[index - 1] >= separation
    event[index] = np.where(ambiguous, UNAVAILABLE, np.where(isolated, raw[index], 0))

    last_turn = np.maximum.accumulate(np.where(np.isin(event, [-1, 1]), np.arange(rows), -rows))
    state_index = index[index >= start + separation + ttl]
    if len(state_index):
        last = last_turn[state_index]
        stable = np.where(state_index - last < ttl, event[np.maximum(last, 0)], 0)
        state[state_index] = np.where(event[state_index] == UNAVAILABLE, UNAVAILABLE, stable)
    return event, state


def definition(rule, fingerprint, label_counts, sensitivity):
    return {
        "label_schema_version": "rd-local-extrema-v1",
        "dataset_fingerprint_sha256": fingerprint,
        "event_mapping": {"-1": "TURN_DOWN", "0": "NO_TURN", "1": "TURN_UP"},
        "state_mapping": {"-1": "SELL_HOLD", "0": "NEUTRAL", "1": "BUY_HOLD"},
        "parameters": rule,
        "event_rule": "Strict RD extremum versus 3 prior and 3 subsequent points. Smaller two-sided excursion must pass the coefficient times trailing mean absolute RD step. A candidate too close to an earlier candidate is NO_TURN.",
        "state_rule": "Direction of the latest qualifying event through t, expiring to NEUTRAL after state_ttl minutes. Offline compatibility target only.",
        "exclusions": "Invalid rows and gaps break segments. Incomplete history or future and significant tied extrema are excluded. Both targets must be available.",
        "event_timestamp": "Minute t at the extremum, or at the eligible NO_TURN sample.",
        "label_available_timestamp": "t plus right minutes when the future leg is observable.",
        "detection_delay": "For a matched online event, prediction timestamp minus event timestamp. Offline confirmation latency is separately fixed at right minutes.",
        "synthetic_examples": [
            {"past_rd": [3, 2, 1], "current_rd": 0, "future_rd": [1, 2, 3], "event": "TURN_UP"},
            {"past_rd": [0, 1, 2], "current_rd": 3, "future_rd": [2, 1, 0], "event": "TURN_DOWN"},
            {"past_rd": [0, 1, 2], "current_rd": 3, "future_rd": [4, 5, 6], "event": "NO_TURN"}
        ],
        "eligible_counts_by_partition": label_counts,
        "train_label_sensitivity": sensitivity,
    }
