"""Run one local fixture or authenticated DS API fetch with dry-run output."""

import argparse
import base64
import json
import math
import os
import re
import sqlite3
import ssl
import sys
import time
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np
from dotenv import load_dotenv

from src.adapter import MAX_TIMESTAMP, DryRunAdapter, validate_config as validate_decision_config
from src.common import COLUMNS, CONTRACT, EVENTS, MINUTE, STATES, WINDOW, load_json, save_json
from src.features import build
from src.model import Bundle

DS_URL = 'https://ms.2eng.ru/api/ml/ds/feature-windows?contractVersion=model-window-64x6-v1&lookbackSteps=64&readyOnly=true'
NON_READY_REASONS = {'not_enough_points', 'missing_joined_rows', 'stale_data'}
SYMBOL = re.compile(r'[A-Za-z0-9_.:/-]{1,64}')


class DSFetchError(RuntimeError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch_live():
    load_dotenv('.env', interpolate=False)
    user, password = os.environ.get('MS_DS_USER'), os.environ.get('MS_DS_PASSWORD')
    if not user or not password:
        raise DSFetchError('missing_ds_credentials')
    encoded = base64.b64encode(f'{user}:{password}'.encode()).decode()
    request = Request(DS_URL, headers={'Authorization': f'Basic {encoded}', 'Accept': 'application/json'})
    opener = build_opener(NoRedirect())
    for attempt in range(3):
        try:
            with opener.open(request, timeout=12) as response:
                raw = response.read(8_000_001)
                if len(raw) > 8_000_000:
                    raise DSFetchError('response_too_large')
                try:
                    return json.loads(raw)
                except (ValueError, UnicodeError, RecursionError):
                    raise DSFetchError('invalid_api_json') from None
        except HTTPError as error:
            if error.code < 500 or attempt == 2:
                raise DSFetchError(f'ds_http_{error.code}') from None
        except (OSError, HTTPException) as error:
            cause = error.reason if isinstance(error, URLError) else error
            if isinstance(cause, ssl.SSLCertVerificationError):
                raise DSFetchError('ds_tls_verification_failed') from None
            if attempt == 2:
                raise DSFetchError('ds_connection_failed') from None
        time.sleep(2 ** (attempt + 1))


def iso_ms(value):
    if not isinstance(value, str):
        raise ValueError('missing_generated_at')
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('generated_at_requires_timezone')
    return int(parsed.timestamp() * 1000)


def valid_timestamp(value):
    return type(value) is int and 0 <= value <= MAX_TIMESTAMP and value % MINUTE == 0


def validate_runtime_config(config):
    if not isinstance(config, dict):
        raise ValueError('Runtime config must be an object')
    for name in ('max_online_lag_seconds', 'max_future_skew_seconds'):
        value = config.get(name)
        if type(value) not in (int, float) or not 0 <= value <= sys.float_info.max / 1000:
            raise ValueError(f'Invalid {name}')
    validate_decision_config(config.get('decision'))


def validate_item(item, generated, current, config):
    if not isinstance(item, dict):
        return 'invalid_input', 'item_not_object', None
    reason = item.get('reason')
    if isinstance(reason, str) and reason in NON_READY_REASONS:
        return 'no_prediction', reason, None
    if item.get('state') == 'WARMUP':
        return 'no_prediction', 'warmup', None
    if item.get('state') != 'READY' or item.get('reason') is not None:
        return 'invalid_input', 'invalid_window_state', None
    symbol = item.get('symbol')
    start, end = item.get('windowStartTimestamp'), item.get('windowEndTimestamp')
    if not isinstance(symbol, str) or SYMBOL.fullmatch(symbol) is None:
        return 'invalid_input', 'invalid_symbol', None
    if not valid_timestamp(start) or not valid_timestamp(end) or end < start:
        return 'invalid_input', 'invalid_timestamps', None
    counts = (item.get('pointsCollected'), item.get('expectedPoints'))
    if any(type(count) is not int or count != WINDOW for count in counts):
        return 'invalid_input', 'wrong_point_count', None
    if end - start != (WINDOW - 1) * MINUTE:
        return 'no_prediction', 'gap_detected', None
    if max(generated - end, current - end, current - generated) > config['max_online_lag_seconds'] * 1000:
        return 'no_prediction', 'stale_data', None
    if max(end - generated, generated - current, end - current) > config['max_future_skew_seconds'] * 1000:
        return 'invalid_input', 'future_timestamp', None
    matrix = item.get('features')
    if not isinstance(matrix, list) or len(matrix) != WINDOW:
        return 'invalid_input', 'wrong_matrix_shape', None
    for row in matrix:
        if not isinstance(row, list) or len(row) != len(COLUMNS):
            return 'invalid_input', 'wrong_matrix_shape', None
        if any(type(value) not in (int, float) or not -1e100 < value < 1e100 or not math.isfinite(value) for value in row):
            return 'invalid_input', 'nonfinite_or_nonnumeric', None
        _, o, h, l, c, v = row
        if l <= 0 or v < 0 or h < max(o, c) or l > min(o, c):
            return 'invalid_input', 'invalid_ohlcv', None
    return 'ready', None, np.asarray(matrix, dtype=np.float64)


def checked_prediction(result):
    event, event_p, state, state_p = map(np.asarray, result)
    for code in (event, state):
        if code.shape != (1,) or not np.issubdtype(code.dtype, np.integer) or int(code[0]) not in EVENTS:
            raise ValueError('Invalid model class')
    for prob in (event_p, state_p):
        if (prob.shape != (1, len(EVENTS)) or prob.dtype.kind not in 'fiu' or not np.isfinite(prob).all()
                or np.any((prob < 0) | (prob > 1)) or not math.isclose(float(prob.sum()), 1.0, rel_tol=0.0, abs_tol=1e-6)):
            raise ValueError('Invalid model probabilities')
    return int(event[0]), event_p[0].tolist(), int(state[0]), state_p[0].tolist()


def error_result(reason, status='no_prediction', error=None):
    result = {'status': status, 'reason': reason, 'payload': None}
    if error is not None:
        result['error_type'] = type(error).__name__
    return [result]


def run_envelope(envelope, bundle, adapter, config, current):
    if (not isinstance(envelope, dict) or envelope.get('contractVersion') != CONTRACT
            or envelope.get('timeframe') != '1m' or type(envelope.get('lookbackSteps')) is not int
            or envelope['lookbackSteps'] != WINDOW
            or envelope.get('featureColumns') != list(COLUMNS) or not isinstance(envelope.get('items'), list)):
        return error_result('envelope_contract_mismatch', 'invalid_input')
    try:
        generated = iso_ms(envelope.get('generatedAt'))
    except (ValueError, OverflowError, OSError):
        return error_result('invalid_generated_at', 'invalid_input')
    if not envelope['items']:
        return error_result('empty_window_list')
    results = []
    candidates, latest = [], {}
    for item in envelope['items']:
        status, reason, matrix = validate_item(item, generated, current, config)
        symbol = item.get('symbol') if isinstance(item, dict) else None
        timestamp = item.get('windowEndTimestamp') if isinstance(item, dict) else None
        record = {'symbol': symbol if isinstance(symbol, str) and SYMBOL.fullmatch(symbol) else None,
                  'windowEndTimestamp': timestamp if valid_timestamp(timestamp) else None, 'status': status,
                  'reason': reason, 'payload': None, 'model_version': bundle.manifest['model_version'],
                  'feature_schema_version': bundle.manifest['feature_schema_version']}
        results.append(record)
        if matrix is None:
            continue
        candidates.append((record, matrix))
        previous = latest.get(symbol)
        if previous is None or timestamp > previous[0]:
            latest[symbol] = (timestamp, matrix, False)
        elif timestamp == previous[0] and not np.array_equal(matrix, previous[1]):
            latest[symbol] = (timestamp, previous[1], True)

    processed = set()
    for record, matrix in candidates:
        symbol, timestamp = record['symbol'], record['windowEndTimestamp']
        latest_timestamp, _, conflict = latest[symbol]
        if timestamp < latest_timestamp:
            record.update(status='no_prediction', reason='superseded_window')
            continue
        if conflict:
            record.update(status='invalid_input', reason='conflicting_duplicate_window')
            continue
        if symbol in processed:
            record.update(status='no_prediction', reason='duplicate')
            continue
        processed.add(symbol)
        try:
            _, x = build(matrix[None], version=bundle.manifest['feature_schema_version'])
            event, event_p, state, state_p = checked_prediction(bundle.predict(x))
        except Exception as error:
            record.update(status='invalid_input', reason='model_or_feature_error', error_type=type(error).__name__)
            continue
        try:
            reason, payload = adapter.apply(symbol, timestamp, event, state_p, float(matrix[-1, 4]))
        except sqlite3.Error as error:
            record.update(status='no_prediction', reason='adapter_storage_error', error_type=type(error).__name__)
            continue
        if reason == 'adapter_invalid_input':
            record.update(status='invalid_input', reason=reason)
            continue
        if reason in {'duplicate', 'out_of_order'}:
            record.update(status='no_prediction', reason=reason)
            continue
        record.update(status='predicted', reason=reason, payload=payload, predicted_turn_event=EVENTS[event],
                      event_code=event, event_probabilities=dict(zip(('-1', '0', '1'), event_p)),
                      predicted_turn_state=STATES[state], state_code=state,
                      state_probabilities=dict(zip(('-1', '0', '1'), state_p)))
    return results


def run_cli(args):
    try:
        config = load_json(args.config)
        validate_runtime_config(config)
    except (ValueError, OSError, RecursionError) as error:
        return error_result('invalid_runtime_config', 'invalid_input', error), 1
    try:
        replay_clock = iso_ms(args.now) if args.now else None
    except (ValueError, OverflowError, OSError) as error:
        return error_result('invalid_reference_clock', 'invalid_input', error), 1
    try:
        bundle = Bundle(args.bundle)
    except Exception as error:
        return error_result('bundle_load_failed', 'invalid_input', error), 1
    try:
        envelope = fetch_live() if args.online else load_json(args.fixture)
    except DSFetchError as error:
        return error_result(str(error)), 1
    except (ValueError, OSError, RecursionError) as error:
        return error_result('unreadable_fixture', 'invalid_input', error), 1
    clock = replay_clock if replay_clock is not None else int(datetime.now(timezone.utc).timestamp() * 1000)
    try:
        adapter = DryRunAdapter(args.state_db, config['decision'])
    except (OSError, sqlite3.Error) as error:
        return error_result('adapter_storage_error', error=error), 1
    try:
        return run_envelope(envelope, bundle, adapter, config, clock), 0
    finally:
        adapter.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--fixture', type=Path)
    mode.add_argument('--online', action='store_true')
    parser.add_argument('--now', help='Override the reference clock for fixture replay only')
    parser.add_argument('--bundle', type=Path, default=Path('artifacts/model'))
    parser.add_argument('--config', default='configs/october.json')
    parser.add_argument('--state-db', default='artifacts/shadow.sqlite3')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    if args.online and args.now:
        parser.error('--now is only for fixtures')
    results, code = run_cli(args)
    if args.out:
        try:
            save_json(args.out, results)
        except OSError as error:
            results, code = error_result('output_write_failed', error=error), 1
    print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
