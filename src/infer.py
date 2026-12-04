"""Run one local fixture or authenticated DS API fetch with dry-run output."""

import argparse
import base64
import json
import math
import os
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np
from dotenv import load_dotenv

from src.adapter import DryRunAdapter
from src.common import COLUMNS, CONTRACT, EVENTS, MINUTE, STATES, WINDOW, load_json, save_json
from src.features import build
from src.model import Bundle

DS_URL = 'https://ms.2eng.ru/api/ml/ds/feature-windows?contractVersion=model-window-64x6-v1&lookbackSteps=64&readyOnly=true'
NON_READY_REASONS = {'not_enough_points', 'missing_joined_rows', 'stale_data'}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch_live():
    load_dotenv('.env', interpolate=False)
    user, password = os.environ.get('MS_DS_USER'), os.environ.get('MS_DS_PASSWORD')
    if not user or not password:
        raise RuntimeError('missing_ds_credentials')
    encoded = base64.b64encode(f'{user}:{password}'.encode()).decode()
    request = Request(DS_URL, headers={'Authorization': f'Basic {encoded}', 'Accept': 'application/json'})
    opener = build_opener(NoRedirect())
    for attempt in range(3):
        try:
            with opener.open(request, timeout=12) as response:
                raw = response.read(8_000_001)
                if len(raw) > 8_000_000:
                    raise RuntimeError('response_too_large')
                try:
                    return json.loads(raw)
                except (ValueError, UnicodeError):
                    raise RuntimeError('invalid_api_json') from None
        except HTTPError as error:
            if error.code < 500 or attempt == 2:
                raise RuntimeError(f'ds_http_{error.code}') from None
        except (URLError, TimeoutError):
            if attempt == 2:
                raise RuntimeError('ds_connection_failed') from None
        time.sleep(2 ** (attempt + 1))


def iso_ms(value):
    if not isinstance(value, str):
        raise ValueError('missing_generated_at')
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('generated_at_requires_timezone')
    return int(parsed.timestamp() * 1000)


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
    if not isinstance(symbol, str) or re.fullmatch(r'[A-Za-z0-9_.:/-]{1,64}', symbol) is None:
        return 'invalid_input', 'invalid_symbol', None
    if type(start) is not int or type(end) is not int or start < 0 or start % MINUTE or end % MINUTE:
        return 'invalid_input', 'invalid_timestamps', None
    if item.get('pointsCollected') != WINDOW or item.get('expectedPoints') != WINDOW:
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


def run_envelope(envelope, bundle, adapter, config, current):
    if (not isinstance(envelope, dict) or envelope.get('contractVersion') != CONTRACT
            or envelope.get('timeframe') != '1m' or envelope.get('lookbackSteps') != WINDOW
            or envelope.get('featureColumns') != list(COLUMNS) or not isinstance(envelope.get('items'), list)):
        return [{'status': 'invalid_input', 'reason': 'envelope_contract_mismatch', 'payload': None}]
    try:
        generated = iso_ms(envelope.get('generatedAt'))
    except (ValueError, OverflowError):
        return [{'status': 'invalid_input', 'reason': 'invalid_generated_at', 'payload': None}]
    if not envelope['items']:
        return [{'status': 'no_prediction', 'reason': 'empty_window_list', 'payload': None}]
    results = []
    for item in envelope['items']:
        status, reason, matrix = validate_item(item, generated, current, config)
        symbol = item.get('symbol') if isinstance(item, dict) else None
        timestamp = item.get('windowEndTimestamp') if isinstance(item, dict) else None
        record = {'symbol': symbol if isinstance(symbol, str) and len(symbol) <= 64 else None,
                  'windowEndTimestamp': timestamp if type(timestamp) is int else None, 'status': status,
                  'reason': reason, 'payload': None, 'model_version': bundle.manifest['model_version'],
                  'feature_schema_version': bundle.manifest['feature_schema_version']}
        results.append(record)
        if matrix is None:
            continue
        try:
            _, x = build(matrix[None])
            event, event_p, state, state_p = bundle.predict(x)
        except Exception as error:
            record.update(status='invalid_input', reason='model_or_feature_error', error_type=type(error).__name__)
            continue
        code = int(event[0])
        try:
            reason, payload = adapter.apply(symbol, timestamp, code, state_p[0].tolist(), float(matrix[-1, 4]))
        except sqlite3.Error:
            record.update(status='no_prediction', reason='adapter_storage_error')
            continue
        if reason in {'duplicate', 'out_of_order'}:
            record.update(status='no_prediction', reason=reason)
            continue
        record.update(status='predicted', reason=reason, payload=payload, predicted_turn_event=EVENTS[code],
                      event_code=code, event_probabilities=dict(zip(('-1', '0', '1'), event_p[0].tolist())),
                      predicted_turn_state=STATES[int(state[0])], state_code=int(state[0]),
                      state_probabilities=dict(zip(('-1', '0', '1'), state_p[0].tolist())))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--fixture', type=Path)
    mode.add_argument('--online', action='store_true')
    parser.add_argument('--now', help='Override the reference clock for fixture replay only')
    parser.add_argument('--bundle', type=Path, default=Path('artifacts/model'))
    parser.add_argument('--config', default='configs/october.json')
    parser.add_argument('--state-db', default='artifacts/shadow.sqlite3')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.online and args.now:
        parser.error('--now is only for fixtures')
    config = load_json(args.config)
    source_failed = False
    try:
        envelope = fetch_live() if args.online else load_json(args.fixture)
    except RuntimeError as error:
        results = [{'status': 'no_prediction', 'reason': str(error), 'payload': None}]
        source_failed = True
    except (ValueError, OSError):
        results = [{'status': 'invalid_input', 'reason': 'unreadable_fixture', 'payload': None}]
        source_failed = True
    if not source_failed:
        clock = iso_ms(args.now) if args.now else int(datetime.now(timezone.utc).timestamp() * 1000)
        bundle = Bundle(args.bundle)
        adapter = DryRunAdapter(args.state_db, config['decision'])
        try:
            results = run_envelope(envelope, bundle, adapter, config, clock)
        finally:
            adapter.close()
    if args.out:
        save_json(args.out, results)
    print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))
    return int(source_failed)


if __name__ == '__main__':
    raise SystemExit(main())
