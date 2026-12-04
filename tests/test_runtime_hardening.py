import copy
import io
import json
import os
import sqlite3
import ssl
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

import numpy as np

from src.adapter import DryRunAdapter
from src.common import FEATURE_VERSION, MINUTE, load_json
from src.infer import fetch_live, iso_ms, main, run_envelope

CONFIG = load_json('configs/october.json')
CLOCK = iso_ms('2026-06-02T01:03:30Z')
UP = (0.04, 0.06, 0.90)
DOWN = (0.90, 0.06, 0.04)


class StubBundle:
    manifest = {'model_version': 'test', 'feature_schema_version': FEATURE_VERSION}

    def __init__(self):
        self.calls = 0
        self.result = (np.array([1]), np.array([UP]), np.array([1]), np.array([UP]))

    def predict(self, x):
        self.calls += 1
        return self.result


class RuntimeInputTests(unittest.TestCase):
    def setUp(self):
        self.ready = load_json('fixtures/online-ready.json')
        self.symbol = self.ready['items'][0]['symbol']
        self.bundle = StubBundle()
        self.adapter = DryRunAdapter(':memory:', CONFIG['decision'])
        self.addCleanup(self.adapter.close)

    def run_envelope(self, envelope, clock=CLOCK):
        return run_envelope(envelope, self.bundle, self.adapter, CONFIG, clock)

    def test_latest_valid_item_per_symbol(self):
        older = self.ready['items'][0]
        latest = {**older, 'windowStartTimestamp': older['windowStartTimestamp'] + MINUTE,
                  'windowEndTimestamp': older['windowEndTimestamp'] + MINUTE}
        invalid = {**latest, 'windowStartTimestamp': latest['windowStartTimestamp'] + MINUTE,
                   'windowEndTimestamp': latest['windowEndTimestamp'] + MINUTE, 'features': []}
        envelope = {**self.ready, 'generatedAt': '2026-06-02T01:05:25Z',
                    'items': [older, latest, invalid, copy.deepcopy(latest)]}
        results = self.run_envelope(envelope, CLOCK + 2 * MINUTE)
        self.assertEqual([r['reason'] for r in results],
                         ['superseded_window', 'confirmation_pending', 'wrong_matrix_shape', 'duplicate'])
        self.assertEqual(self.bundle.calls, 1)
        self.assertTrue(all(r['payload'] is None for r in results))

    def test_conflicting_windows_skip_the_symbol(self):
        conflicted = copy.deepcopy(self.ready['items'][0])
        conflicted['features'][-1][0] += 2
        envelope = {**self.ready, 'items': [self.ready['items'][0], conflicted]}
        results = self.run_envelope(envelope)
        self.assertTrue(all(r['reason'] == 'conflicting_duplicate_window' and r['payload'] is None for r in results))
        self.assertEqual(self.bundle.calls, 0)
        self.assertEqual(self.run_envelope(self.ready)[0]['status'], 'predicted')

    def test_model_output_validation_precedes_state_update(self):
        good = self.bundle.result
        malformed = ((np.array([2]), *good[1:]), (np.array([0.7]), *good[1:]), (good[0], good[1], good[2], [[0.1]]),
                     (good[0], good[1], good[2], [[0.04, 0.06, float('nan')]]),
                     (good[0], good[1], good[2], [[-0.2, 0.1, 1.1]]))
        for self.bundle.result in malformed:
            record = self.run_envelope(self.ready)[0]
            self.assertEqual((record['status'], record['reason'], record['payload']),
                             ('invalid_input', 'model_or_feature_error', None))
        self.bundle.result = good
        record = self.run_envelope(self.ready)[0]
        self.assertEqual((record['status'], record['reason']), ('predicted', 'confirmation_pending'))

    def test_integer_counts_and_timestamp_range(self):
        invalid = copy.deepcopy(self.ready)
        invalid['lookbackSteps'] = 64.0
        self.assertEqual(self.run_envelope(invalid)[0]['reason'], 'envelope_contract_mismatch')
        invalid = copy.deepcopy(self.ready)
        invalid['items'][0]['pointsCollected'] = 64.0
        self.assertEqual(self.run_envelope(invalid)[0]['reason'], 'wrong_point_count')
        invalid['items'][0]['windowEndTimestamp'] = 2**63
        record = self.run_envelope(invalid)[0]
        self.assertEqual(record['reason'], 'invalid_timestamps')
        self.assertIsNone(record['windowEndTimestamp'])


class AdapterHardeningTests(unittest.TestCase):
    def test_state_confirmation_allows_a_no_turn_precursor_but_requires_a_matching_event(self):
        adapter = DryRunAdapter(':memory:', {**CONFIG['decision'], 'confirmation_basis': 'state'})
        self.addCleanup(adapter.close)
        t = CLOCK // MINUTE * MINUTE
        self.assertEqual(adapter.apply('DEMO', t, 0, UP, 100), ('no_turn', None))
        self.assertEqual(adapter.apply('DEMO', t + 2 * MINUTE, 1, UP, 101), ('confirmation_pending', None))
        self.assertEqual(adapter.apply('DEMO', t + 3 * MINUTE, -1, UP, 101), ('state_confidence_below_minimum', None))
        reason, bought = adapter.apply('DEMO', t + 4 * MINUTE, 1, UP, 102)
        self.assertEqual((reason, bought['signal'], bought['price']), ('dry_run_transition', 'BUY', 102))
        self.assertEqual(adapter.apply('DEMO', t + 5 * MINUTE, 0, UP, 102), ('no_turn', None))
        self.assertEqual(adapter.apply('DEMO', t + 6 * MINUTE, 1, UP, 103), ('same_direction', None))
        self.assertEqual(adapter.apply('OTHER', t, 0, DOWN, 100), ('no_turn', None))
        reason, sold = adapter.apply('OTHER', t + MINUTE, -1, DOWN, 99)
        self.assertEqual((reason, sold['signal']), ('dry_run_transition', 'SELL'))

    def test_old_sqlite_migrates_and_retains_dedup_without_inheriting_the_other_streak(self):
        t = CLOCK // MINUTE * MINUTE
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'state.db'
            with sqlite3.connect(path) as old:
                old.execute('CREATE TABLE decision_v1 (symbol TEXT PRIMARY KEY, timestamp INTEGER NOT NULL, '
                            'position INTEGER NOT NULL, pending INTEGER NOT NULL, count INTEGER NOT NULL, '
                            'last_transition INTEGER NOT NULL, down REAL NOT NULL, up REAL NOT NULL)')
                old.execute('INSERT INTO decision_v1 VALUES (?, ?, 0, 1, 1, -1, 0.04, 0.9)', ('DEMO', t))
            old.close()
            adapter = DryRunAdapter(path, {**CONFIG['decision'], 'confirmation_basis': 'state'})
            try:
                self.assertEqual(adapter.apply('DEMO', t, 1, UP, 100), ('duplicate', None))
                self.assertEqual(adapter.apply('DEMO', t + MINUTE, 1, UP, 100), ('confirmation_pending', None))
                self.assertEqual(adapter.apply('DEMO', t + 2 * MINUTE, 1, UP, 100)[0], 'dry_run_transition')
            finally:
                adapter.close()

    def test_invalid_input_and_failed_transaction_leave_the_window_retryable(self):
        t = CLOCK // MINUTE * MINUTE
        adapter = DryRunAdapter(':memory:', {**CONFIG['decision'], 'confirmation_windows': 1})
        self.addCleanup(adapter.close)
        self.assertEqual(adapter.apply('DEMO', t, 1, [0.0, float('nan'), 1.0], 100), ('adapter_invalid_input', None))
        self.assertEqual(adapter.apply('DEMO', t, 1, UP, float('inf')), ('adapter_invalid_input', None))
        adapter.db.execute("CREATE TRIGGER fail_once BEFORE INSERT ON decision_v1 BEGIN SELECT RAISE(ABORT,'test'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            adapter.apply('DEMO', t, 1, UP, 100)
        adapter.db.execute('DROP TRIGGER fail_once')
        self.assertEqual(adapter.apply('DEMO', t, np.int8(1), np.array(UP), 100)[0], 'dry_run_transition')

    def test_concurrent_connections_emit_one_transition(self):
        t = CLOCK // MINUTE * MINUTE
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'state.db'

            def submit(_):
                adapter = DryRunAdapter(path, {**CONFIG['decision'], 'confirmation_windows': 1})
                try:
                    return adapter.apply('DEMO', t, 1, UP, 100)[0]
                finally:
                    adapter.close()

            with ThreadPoolExecutor(max_workers=4) as pool:
                outcomes = list(pool.map(submit, range(4)))
        self.assertCountEqual(outcomes, ['dry_run_transition', 'duplicate', 'duplicate', 'duplicate'])


class CliFailureTests(unittest.TestCase):
    def invoke(self, args):
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(args)
        return code, json.loads(output.getvalue())[0]

    def test_cli_fails_closed_before_fetch_when_bundle_is_missing_or_corrupt(self):
        with tempfile.TemporaryDirectory() as directory, patch('src.infer.fetch_live') as fetch:
            path = Path(directory)
            args = ['--online', '--bundle', str(path)]
            for corrupt in (False, True):
                if corrupt:
                    (path / 'model-manifest.json').write_text('{', encoding='utf-8')
                code, result = self.invoke(args)
                self.assertEqual((code, result['reason'], result['payload']), (1, 'bundle_load_failed', None))
            fetch.assert_not_called()

    def test_invalid_config_and_storage_failure_are_structured(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            path.write_text('[]', encoding='utf-8')
            code, result = self.invoke(['--fixture', 'fixtures/online-ready.json', '--config', str(path)])
            self.assertEqual((code, result['reason']), (1, 'invalid_runtime_config'))
            with patch('src.infer.Bundle', return_value=StubBundle()):
                code, result = self.invoke(['--fixture', 'fixtures/online-ready.json', '--state-db', str(path / 'state.db')])
            self.assertEqual((code, result['reason'], result['payload']), (1, 'adapter_storage_error', None))

    def test_network_client_retries_interrupted_body_but_not_tls_verification(self):
        with patch.dict(os.environ, {'MS_DS_USER': 'test', 'MS_DS_PASSWORD': 'test'}), patch('src.infer.load_dotenv'), \
                patch('src.infer.build_opener') as opener, patch('src.infer.time.sleep') as wait:
            read = opener.return_value.open.return_value.__enter__.return_value.read
            read.side_effect = IncompleteRead(b'')
            with self.assertRaisesRegex(RuntimeError, 'ds_connection_failed'):
                fetch_live()
            self.assertEqual(read.call_count, 3)
            self.assertEqual(wait.call_count, 2)
            opener.reset_mock()
            wait.reset_mock()
            opener.return_value.open.side_effect = URLError(ssl.SSLCertVerificationError('untrusted'))
            with self.assertRaisesRegex(RuntimeError, 'ds_tls_verification_failed'):
                fetch_live()
            self.assertEqual(opener.return_value.open.call_count, 1)
            wait.assert_not_called()
