import copy
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import numpy as np

from src.adapter import DryRunAdapter
from src.common import MINUTE, WINDOW, load_json
from src.data import content_hashes, split_spec
from src.features import build, schema, windows
from src.infer import fetch_live, iso_ms, run_envelope
from src.labels import make_targets
from src.model import Bundle

CONFIG = load_json('configs/october.json')
NOW = iso_ms('2026-06-02T01:03:30Z')


class StubBundle:
    manifest = {'model_version': 'test', 'feature_schema_version': 'causal-rd-ohlcv-v1'}

    def __init__(self):
        self.calls = 0

    def predict(self, x):
        self.calls += 1
        return np.array([0]), np.array([[0.1, 0.8, 0.1]]), np.array([0]), np.array([[0.1, 0.8, 0.1]])


class FeatureTests(unittest.TestCase):
    def test_batch_and_online_equal_and_future_independent(self):
        row = np.array(load_json('fixtures/online-ready.json')['items'][0]['features'])
        series = np.vstack([row, row[:4]])
        names, offline = build(windows(series))
        self.assertEqual(names, schema()['feature_names'])
        _, online = build(row[None])
        np.testing.assert_array_equal(online[0], offline[0])
        series[WINDOW:, 0] *= -4
        _, changed = build(windows(series))
        np.testing.assert_array_equal(online[0], changed[0])
        self.assertNotIn('signal_barrier', names)
        self.assertNotIn('rating', names)

    def test_label_can_depend_on_future_but_features_cannot(self):
        rd = np.linspace(10, 0, 64)
        good = np.r_[rd, 0.2, 0.4, 0.6, 0.8]
        bad = np.r_[rd, -0.2, -0.4, -0.6, -0.8]
        first, _ = make_targets(good, CONFIG['label'])
        second, _ = make_targets(bad, CONFIG['label'])
        self.assertEqual(first[63], 1)
        self.assertEqual(second[63], 0)
        good_inputs = np.ones((len(good), 6))
        bad_inputs = good_inputs.copy()
        good_inputs[:, 0], bad_inputs[:, 0] = good, bad
        np.testing.assert_array_equal(build(windows(good_inputs))[1][0], build(windows(bad_inputs))[1][0])

    def test_window_hash_and_temporal_support(self):
        item = load_json('fixtures/online-ready.json')['items'][0]
        w = np.asarray(item['features'], float)
        first = content_hashes(w)
        np.testing.assert_array_equal(first, content_hashes(w.copy()))
        w[-1, 0] += 0.1
        self.assertNotEqual(first[0], content_hashes(w)[0])
        splits = split_spec(CONFIG)
        for i, (start, end, first, stop) in enumerate(splits):
            self.assertGreaterEqual(first - (WINDOW - 1) * MINUTE, start)
            self.assertLessEqual(stop + CONFIG['label']['right'] * MINUTE, end)
            if i:
                self.assertEqual(first - (WINDOW - 1) * MINUTE - start, CONFIG['embargo_minutes'] * MINUTE)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.adapter = DryRunAdapter(':memory:', CONFIG['decision'])
        self.bundle = StubBundle()
        self.ready = load_json('fixtures/online-ready.json')

    def tearDown(self):
        self.adapter.close()

    def run_case(self, envelope, clock=NOW):
        return run_envelope(envelope, self.bundle, self.adapter, CONFIG, clock)[0]

    def test_validation_and_fail_closed(self):
        examples = [('online-warmup.json', 'not_enough_points'), ('online-invalid.json', 'wrong_matrix_shape')]
        for name, reason in examples:
            result = self.run_case(load_json(Path('fixtures') / name))
            self.assertEqual(result['reason'], reason)
            self.assertIsNone(result['payload'])
        gap = copy.deepcopy(self.ready)
        gap['items'][0]['windowStartTimestamp'] -= MINUTE
        self.assertEqual(self.run_case(gap)['reason'], 'gap_detected')
        self.assertEqual(self.run_case(self.ready, NOW + 4 * MINUTE)['reason'], 'stale_data')
        bad = copy.deepcopy(self.ready)
        bad['items'][0]['features'][-1][0] = float('nan')
        self.assertEqual(self.run_case(bad)['reason'], 'nonfinite_or_nonnumeric')
        bad['items'][0]['features'][-1][0] = '1'
        self.assertEqual(self.run_case(bad)['reason'], 'nonfinite_or_nonnumeric')
        bad['featureColumns'][0] = 'rating'
        self.assertEqual(self.run_case(bad)['reason'], 'envelope_contract_mismatch')
        self.assertEqual(self.bundle.calls, 0)
        with patch.object(self.bundle, 'predict', side_effect=RuntimeError('test model failure')):
            error = self.run_case(self.ready)
            self.assertEqual(error['reason'], 'model_or_feature_error')
            self.assertIsNone(error['payload'])

    def test_no_turn_and_duplicate(self):
        result = self.run_case(self.ready)
        self.assertEqual(result['predicted_turn_event'], 'NO_TURN')
        self.assertEqual(result['predicted_turn_state'], 'NEUTRAL')
        self.assertIsNone(result['payload'])
        again = self.run_case(self.ready)
        self.assertEqual(again['reason'], 'duplicate')
        self.assertIsNone(again['payload'])

    def test_transitions_and_persistent_idempotency(self):
        t = iso_ms('2026-06-02T01:03:00Z')
        up, down = [0.04, 0.06, 0.90], [0.90, 0.06, 0.04]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'state.db'
            adapter = DryRunAdapter(path, CONFIG['decision'])
            self.assertEqual(adapter.apply('DEMO', t, 1, up, 102), ('confirmation_pending', None))
            reason, bought = adapter.apply('DEMO', t + MINUTE, 1, up, 103)
            self.assertEqual(reason, 'dry_run_transition')
            self.assertEqual(bought['signal'], 'BUY')
            self.assertEqual(bought['price'], 103)
            self.assertAlmostEqual(bought['rating'], 0.90)
            self.assertEqual(adapter.apply('DEMO', t + 2 * MINUTE, 0, down, 99), ('no_turn', None))
            self.assertEqual(adapter.apply('DEMO', t + 3 * MINUTE, -1, down, 98), ('confirmation_pending', None))
            self.assertEqual(adapter.apply('DEMO', t + 4 * MINUTE, -1, down, 98), ('cooldown', None))
            adapter.close()
            adapter = DryRunAdapter(path, CONFIG['decision'])
            self.assertEqual(adapter.apply('DEMO', t + 4 * MINUTE, -1, down, 98), ('duplicate', None))
            self.assertEqual(adapter.apply('DEMO', t + 3 * MINUTE, -1, down, 98), ('out_of_order', None))
            self.assertEqual(adapter.apply('DEMO', t + 5 * MINUTE, -1, down, 99), ('cooldown', None))
            _, sold = adapter.apply('DEMO', t + 6 * MINUTE, -1, down, 100)
            self.assertEqual(sold['signal'], 'SELL')
            self.assertEqual(sold['timestamp'], t + 6 * MINUTE)
            adapter.close()

    def test_live_client_retries_only_transient_errors(self):
        with patch.dict(os.environ, {'MS_DS_USER': 'dummy', 'MS_DS_PASSWORD': 'dummy'}), patch('src.infer.load_dotenv'), \
                patch('src.infer.build_opener') as opener, patch('src.infer.time.sleep') as wait:
            opener.return_value.open.side_effect = TimeoutError
            with self.assertRaisesRegex(RuntimeError, 'ds_connection_failed'):
                fetch_live()
            self.assertEqual(opener.return_value.open.call_count, 3)
            self.assertEqual(wait.call_count, 2)
            opener.return_value.open.reset_mock()
            opener.return_value.open.side_effect = HTTPError('https://example.invalid', 403, 'test', None, None)
            with self.assertRaisesRegex(RuntimeError, 'ds_http_403'):
                fetch_live()
            self.assertEqual(opener.return_value.open.call_count, 1)

    def test_native_bundle_if_available(self):
        path = Path(os.environ.get('MARKETSCREENER_TEST_BUNDLE', 'artifacts/model'))
        if not (path / 'model-manifest.json').exists():
            self.skipTest('Local trained artifact required for the integration smoke test')
        self.bundle = Bundle(path)
        result = self.run_case(self.ready)
        self.assertEqual(result['status'], 'predicted')
        self.assertAlmostEqual(sum(result['event_probabilities'].values()), 1.0)
        self.assertAlmostEqual(sum(result['state_probabilities'].values()), 1.0)
        self.assertIsNone(result['payload'])

    def test_native_bundle_emits_both_dry_run_directions(self):
        path = Path(os.environ.get('MARKETSCREENER_TEST_BUNDLE', 'artifacts/model'))
        if not (path / 'model-manifest.json').exists():
            self.skipTest('Local trained artifact required for the integration replay')
        self.bundle = Bundle(path)
        if self.bundle.manifest['dataset_version'] != CONFIG['dataset_version']:
            self.skipTest('Expected probabilities depend on the published October bundle')
        first, second = load_json('fixtures/online-transitions.json')
        initial = run_envelope(first, self.bundle, self.adapter, CONFIG, NOW)
        self.assertEqual([r['reason'] for r in initial], ['confirmation_pending', 'confirmation_pending'])
        published = run_envelope(second, self.bundle, self.adapter, CONFIG, NOW + MINUTE)
        self.assertEqual([r['predicted_turn_event'] for r in published], ['TURN_DOWN', 'TURN_UP'])
        self.assertEqual([r['payload']['signal'] for r in published], ['SELL', 'BUY'])
        for r, item, preceding in zip(published, second['items'], initial):
            self.assertEqual(r['payload']['price'], item['features'][-1][4])
            self.assertEqual(r['payload']['timestamp'], item['windowEndTimestamp'])
            alpha = CONFIG['decision']['smoothing_alpha']
            effective = [alpha * r['state_probabilities'][k] + (1 - alpha) * preceding['state_probabilities'][k]
                         for k in ('-1', '1')]
            self.assertAlmostEqual(r['payload']['rating'], max(effective))
        duplicate = run_envelope(second, self.bundle, self.adapter, CONFIG, NOW + MINUTE)
        self.assertTrue(all(r['reason'] == 'duplicate' and r['payload'] is None for r in duplicate))
