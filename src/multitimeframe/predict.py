"""Run separate offline forecasts on closed 1-, 5-, or 15-minute candles."""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np

from src.common import EVENTS, MINUTE, WINDOW, load_json, save_json, sha256
from src.model import calibrated_probability, classify_events
from src.multitimeframe.bars import aggregate_bars, split_contiguous
from src.multitimeframe.context import build_context, context_schema
from src.multitimeframe.price import PRICE_CLASSES

TIMEFRAMES = (1, 5, 15)
TASKS = {'reversal': EVENTS, 'price_direction': PRICE_CLASSES}
DEFAULT_MODELS = Path('artifacts/timeframes/models')
MAX_TIMESTAMP = np.iinfo(np.int64).max


def _visible_history(fixture):
    if not isinstance(fixture, dict):
        raise ValueError('A fixture must be an object with timestamps, features and as_of_ms')
    as_of = fixture.get('as_of_ms')
    timestamps, features = fixture.get('timestamps'), fixture.get('features')
    if type(as_of) is not int or not 0 <= as_of <= MAX_TIMESTAMP:
        raise ValueError('as_of_ms must be a nonnegative integer UTC timestamp')
    if not isinstance(timestamps, list) or not isinstance(features, list) or len(timestamps) != len(features):
        raise ValueError('Expected one feature row per timestamp')
    if any(type(t) is not int or not 0 <= t <= MAX_TIMESTAMP or t % MINUTE for t in timestamps):
        raise ValueError('Raw timestamps must be integer UTC milliseconds on the minute grid')
    times = np.asarray(timestamps, dtype=np.int64)
    if np.any(times[1:] <= times[:-1]):
        raise ValueError('Raw timestamps must be sorted and unique')
    # The last minute's OHLC data are known only at its close. Do not parse any
    # subsequent feature row, even when a replay fixture includes more history.
    visible = int(np.searchsorted(times, as_of - MINUTE, side='right'))
    times, bars = aggregate_bars(times[:visible], features[:visible], 1)
    return as_of, times, bars


def _finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def load_head(model_root, minutes, task, expected_names=None):
    """Load a single validated native model and return its manifest and booster."""
    if isinstance(minutes, bool) or minutes not in TIMEFRAMES or task not in TASKS:
        raise ValueError('Unknown forecast head or timeframe')
    expected_names = context_schema(minutes) if expected_names is None else list(expected_names)
    directory = Path(model_root) / str(minutes) / task
    manifest = load_json(directory / 'manifest.json')
    if not isinstance(manifest, dict):
        raise ValueError('Model manifest must be an object')
    feature_names = manifest.get('feature_names')
    horizon = manifest.get('horizon_bars')
    class_mapping = {str(key): value for key, value in TASKS[task].items()}
    if (manifest.get('task') != task or type(manifest.get('timeframe_minutes')) is not int
            or manifest['timeframe_minutes'] != minutes or type(horizon) is not int or horizon < 1
            or manifest.get('input_bars', WINDOW) != WINDOW
            or manifest.get('horizon_minutes', horizon * minutes) != horizon * minutes
            or not isinstance(feature_names, list) or not feature_names
            or feature_names != expected_names[:len(feature_names)]
            or manifest.get('class_mapping') != class_mapping
            or not isinstance(manifest.get('model_version'), str) or not manifest['model_version'].strip()):
        raise ValueError('Model manifest does not match the requested head or feature schema')

    calibration = manifest.get('calibration')
    if not isinstance(calibration, dict):
        raise ValueError('Model manifest is missing probability calibration')
    temperature = calibration.get('inverse_temperature')
    intercepts = calibration.get('intercepts')
    if (not _finite_number(temperature) or temperature <= 0 or not isinstance(intercepts, list)
            or len(intercepts) != 3 or not all(_finite_number(i) for i in intercepts)):
        raise ValueError('Invalid model calibration')
    thresholds = manifest.get('thresholds')
    if not isinstance(thresholds, dict) or not all(_finite_number(thresholds.get(side)) and 0 <= thresholds[side] <= 1
                                                   for side in ('down', 'up')):
        raise ValueError('Invalid model thresholds')

    model_bytes = (directory / 'model.txt').read_bytes()
    if sha256(model_bytes) != manifest.get('model_sha256'):
        raise ValueError('Model checksum mismatch')
    model = lgb.Booster(model_str=model_bytes.decode('utf-8'))
    if model.feature_name() != feature_names or model.num_model_per_iteration() != 3:
        raise ValueError('Model features or class count do not match the manifest')
    return manifest, model


def _head_forecast(record, matrix, manifest, model):
    raw = model.predict(matrix[:, :len(manifest['feature_names'])], raw_score=True, num_threads=1)
    if raw.shape != (1, 3) or not np.isfinite(raw).all():
        raise ValueError('Expected three finite model scores')
    with np.errstate(over='ignore', invalid='ignore'):
        probability = calibrated_probability(raw, manifest['calibration'])
    if not np.isfinite(probability).all() or not np.allclose(probability.sum(axis=1), 1.0):
        raise ValueError('Invalid model probabilities')
    code = int(classify_events(probability, manifest['thresholds'])[0])
    classes = manifest['class_mapping']
    horizon = manifest['horizon_bars'] * record['timeframe_minutes']
    return {
        **record,
        'status': 'predicted',
        'model_version': manifest['model_version'],
        'horizon_bars': manifest['horizon_bars'],
        'horizon_minutes': horizon,
        'outcome_at_ms': record['bar_close_ms'] + horizon * MINUTE,
        'prediction': classes[str(code)],
        'prediction_code': code,
        'probabilities': {classes[str(i)]: float(p) for i, p in zip((-1, 0, 1), probability[0])},
    }


def _timeframe_forecasts(root, timestamps, bars, as_of, minutes):
    times, native = aggregate_bars(timestamps, bars, minutes)
    latest = times, native
    for section in split_contiguous(times, native, minutes):
        latest = section
    last_times, last_bars = latest
    if len(last_bars) < WINDOW:
        reason = 'insufficient_contiguous_bars' if len(times) else 'no_completed_bar'
        return [{'task': task, 'timeframe_minutes': minutes, 'status': 'no_prediction', 'reason': reason,
                 'contiguous_bars': len(last_bars), 'required_bars': WINDOW} for task in TASKS]

    bar_close = int(last_times[-1]) + MINUTE
    step = minutes * MINUTE
    expected_close = as_of // step * step
    if bar_close != expected_close:
        return [{'task': task, 'timeframe_minutes': minutes, 'status': 'no_prediction',
                 'reason': 'stale_or_missing_latest_bar', 'bar_close_ms': bar_close,
                 'expected_bar_close_ms': expected_close} for task in TASKS]
    names, matrix = build_context(last_bars[None, -WINDOW:], minutes)
    results = []
    for task in TASKS:
        record = {'task': task, 'timeframe_minutes': minutes, 'bar_close_ms': bar_close}
        try:
            manifest, model = load_head(root, minutes, task, names)
        except (OSError, ValueError, TypeError, OverflowError, lgb.basic.LightGBMError) as error:
            results.append({**record, 'status': 'no_prediction', 'reason': 'model_load_failed',
                            'error_type': type(error).__name__})
            continue
        try:
            results.append(_head_forecast(record, matrix, manifest, model))
        except (ValueError, TypeError, OverflowError, lgb.basic.LightGBMError) as error:
            results.append({**record, 'status': 'no_prediction', 'reason': 'prediction_failed',
                            'error_type': type(error).__name__})
    return results


def forecast_fixture(fixture, model_root=DEFAULT_MODELS, timeframes=TIMEFRAMES):
    """Forecast each requested head independently from the eligible minute history."""
    as_of, timestamps, bars = _visible_history(fixture)
    records = []
    root = Path(model_root)
    for minutes in timeframes:
        if isinstance(minutes, bool) or minutes not in TIMEFRAMES:
            raise ValueError('Unsupported forecast timeframe')
        records.extend(_timeframe_forecasts(root, timestamps, bars, as_of, minutes))
    predicted = sum(record['status'] == 'predicted' for record in records)
    status = 'no_prediction' if predicted == 0 else ('predicted' if predicted == len(records) else 'partial')
    return {'status': status, 'as_of_ms': as_of, 'forecasts': records}


def demo_fixture():
    """Provide a deterministic synthetic sequence long enough for all three timeframes."""
    i = np.arange(1110)
    close = 100 * np.exp(0.00002 * i + 0.02 * np.sin(i / 38) + 0.004 * np.sin(i / 5))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * 1.0005
    low = np.minimum(open_, close) * 0.9995
    rd = 0.5 * np.sin(i / 33) + 0.1 * np.sin(i / 6)
    volume = 100 + 20 * np.sin(i / 7) + 15 * np.cos(i / 13)
    start = int(datetime(2026, 10, 24, tzinfo=timezone.utc).timestamp() * 1000)
    return {'timestamps': (start + i * MINUTE).tolist(),
            'features': np.column_stack((rd, open_, high, low, close, volume)).tolist(),
            'as_of_ms': start + len(i) * MINUTE}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--fixture', type=Path, help='JSON with raw 1m timestamps, features and as_of_ms')
    mode.add_argument('--demo', action='store_true', help='Use deterministic synthetic candles')
    parser.add_argument('--timeframe', choices=('all', '1', '5', '15'), default='all')
    parser.add_argument('--models', type=Path, default=DEFAULT_MODELS)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    try:
        fixture = demo_fixture() if args.demo else load_json(args.fixture)
        frames = TIMEFRAMES if args.timeframe == 'all' else (int(args.timeframe),)
        response = forecast_fixture(fixture, args.models, frames)
        code = int(any(row.get('reason') in ('model_load_failed', 'prediction_failed')
                       for row in response['forecasts']))
    except (OSError, ValueError, TypeError, OverflowError, RecursionError) as error:
        response = {'status': 'invalid_input', 'reason': 'invalid_fixture', 'error_type': type(error).__name__,
                    'forecasts': []}
        code = 1
    if args.out:
        try:
            save_json(args.out, response)
        except OSError as error:
            response = {'status': 'no_prediction', 'reason': 'output_write_failed', 'error_type': type(error).__name__,
                        'forecasts': []}
            code = 1
    print(json.dumps(response, ensure_ascii=False, indent=2, allow_nan=False))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
