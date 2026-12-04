import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import numpy as np

from src.common import MINUTE, load_json, save_json, sha256
from src.multitimeframe.context import context_schema
from src.multitimeframe.predict import TASKS, TIMEFRAMES, demo_fixture, forecast_fixture, load_head, main


def prefix(fixture, length):
    timestamps = fixture['timestamps'][:length]
    return {'timestamps': timestamps, 'features': fixture['features'][:length],
            'as_of_ms': timestamps[-1] + MINUTE}


class MultiTimeframePredictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.fixture = demo_fixture()

        # Tiny synthetic native artifact with a prefix of the current feature schema.
        names = context_schema(1)[:6]
        x = np.random.default_rng(424).normal(size=(45, len(names)))
        target = np.tile((0, 1, 2), 15)
        model = lgb.train({'objective': 'multiclass', 'num_class': 3, 'num_threads': 1, 'verbosity': -1,
                           'min_data_in_leaf': 1, 'min_data_in_bin': 1},
                          lgb.Dataset(x, label=target, feature_name=names), num_boost_round=2)
        cls.model_bytes = model.model_to_string().encode('utf-8')
        for minutes in TIMEFRAMES:
            for task, mapping in TASKS.items():
                path = cls.root / str(minutes) / task
                manifest = {'task': task, 'timeframe_minutes': minutes, 'horizon_bars': 3, 'feature_names': names,
                            'class_mapping': {str(k): v for k, v in mapping.items()},
                            'model_sha256': sha256(cls.model_bytes), 'model_version': f'test-{minutes}-{task}',
                            'calibration': {'inverse_temperature': 1.0, 'intercepts': [0.0, 0.0, 0.0]},
                            'thresholds': {'down': 0.32, 'up': 0.32}}
                save_json(path / 'manifest.json', manifest)
                (path / 'model.txt').write_bytes(cls.model_bytes)

    def test_demo_forecasts_both_heads_for_all_three_timeframes(self):
        response = forecast_fixture(self.fixture, self.root)
        self.assertEqual(response['status'], 'predicted')
        rows = response['forecasts']
        self.assertEqual([(r['timeframe_minutes'], r['task']) for r in rows],
                         [(minutes, task) for minutes in TIMEFRAMES for task in TASKS])
        for row in rows:
            self.assertEqual(row['bar_close_ms'], response['as_of_ms'])
            self.assertEqual(row['outcome_at_ms'] - row['bar_close_ms'], 3 * row['timeframe_minutes'] * MINUTE)
            self.assertEqual(set(row['probabilities']), set(TASKS[row['task']].values()))
            self.assertAlmostEqual(sum(row['probabilities'].values()), 1.0)
            self.assertEqual(row['prediction'], TASKS[row['task']][row['prediction_code']])

    def test_sixty_four_minutes_only_satisfy_single_minute_head(self):
        fixture = prefix(self.fixture, 64)
        response = forecast_fixture(fixture, self.root)
        self.assertEqual(response['status'], 'partial')
        for row in response['forecasts']:
            if row['timeframe_minutes'] == 1:
                self.assertEqual(row['status'], 'predicted')
            else:
                self.assertEqual(row['reason'], 'insufficient_contiguous_bars')
                self.assertEqual(row['contiguous_bars'], 64 // row['timeframe_minutes'])
                self.assertEqual(row['required_bars'], 64)

        fixture['as_of_ms'] -= 1
        with patch('src.multitimeframe.predict.load_head') as load:
            before_close = forecast_fixture(fixture, self.root)
        load.assert_not_called()
        self.assertEqual(before_close['status'], 'no_prediction')

    def test_ignores_all_unavailable_features_and_uses_latest_complete_buckets(self):
        visible = prefix(self.fixture, 989)
        extended = {'timestamps': self.fixture['timestamps'], 'as_of_ms': visible['as_of_ms'],
                    'features': visible['features'] + [{'unavailable': True}] * (1110 - 989)}
        expected = forecast_fixture(visible, self.root)
        self.assertEqual(forecast_fixture(extended, self.root), expected)
        for row in expected['forecasts']:
            expected_age = (989 % row['timeframe_minutes']) * MINUTE
            self.assertEqual(expected['as_of_ms'] - row['bar_close_ms'], expected_age)

    def test_gap_restarts_model_history(self):
        fixture = prefix(self.fixture, 100)
        del fixture['timestamps'][89]
        del fixture['features'][89]
        response = forecast_fixture(fixture, self.root, (1,))
        self.assertEqual(response['status'], 'no_prediction')
        self.assertEqual([row['contiguous_bars'] for row in response['forecasts']], [10, 10])

    def test_requires_the_latest_closed_bucket_and_accepts_a_partial_current_bucket(self):
        partial = prefix(self.fixture, 969)
        expected_close = partial['as_of_ms'] - 9 * MINUTE
        for as_of in (expected_close, partial['as_of_ms'], expected_close + 15 * MINUTE - 1):
            response = forecast_fixture({**partial, 'as_of_ms': as_of}, self.root, (15,))
            self.assertEqual(response['status'], 'predicted')
            self.assertTrue(all(row['bar_close_ms'] == expected_close for row in response['forecasts']))

        for as_of in (expected_close + 15 * MINUTE, expected_close + 180 * MINUTE):
            with patch('src.multitimeframe.predict.load_head') as load:
                response = forecast_fixture({**partial, 'as_of_ms': as_of}, self.root, (15,))
            load.assert_not_called()
            self.assertEqual(response['status'], 'no_prediction')
            for row in response['forecasts']:
                self.assertEqual(row['reason'], 'stale_or_missing_latest_bar')
                self.assertEqual(row['bar_close_ms'], expected_close)
                self.assertEqual(row['expected_bar_close_ms'], as_of)

    def test_rejects_bad_manifest_schema_and_model_checksum(self):
        original = load_json(self.root / '1' / 'reversal' / 'manifest.json')
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path = root / '1' / 'reversal'
            save_json(path / 'manifest.json', {**original, 'feature_names': ['wrong']})
            (path / 'model.txt').write_bytes(self.model_bytes)
            with self.assertRaisesRegex(ValueError, 'feature schema'):
                load_head(root, 1, 'reversal')
            save_json(path / 'manifest.json', original)
            (path / 'model.txt').write_bytes(self.model_bytes + b'changed')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                load_head(root, 1, 'reversal')
            response = forecast_fixture(self.fixture, root, (1,))
            self.assertEqual(response['status'], 'no_prediction')
            self.assertTrue(all(row['reason'] == 'model_load_failed' for row in response['forecasts']))

    def test_cli_writes_structured_result_and_handles_malformed_fixture(self):
        with tempfile.TemporaryDirectory() as name:
            fixture_path, output_path = Path(name) / 'fixture.json', Path(name) / 'out.json'
            fixture = prefix(self.fixture, 64)
            save_json(fixture_path, fixture)
            args = ['--fixture', str(fixture_path), '--timeframe', '1', '--models', str(self.root), '--out', str(output_path)]
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(args), 0)
            self.assertEqual(json.loads(stdout.getvalue()), load_json(output_path))
            fixture['timestamps'][1] = fixture['timestamps'][0]
            save_json(fixture_path, fixture)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(args), 1)
            response = load_json(output_path)
            self.assertEqual(response['reason'], 'invalid_fixture')
            self.assertEqual(response['forecasts'], [])


if __name__ == '__main__':
    unittest.main()
