import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.adapter import DryRunAdapter
from src.common import ENHANCED_FEATURE_VERSION, FEATURE_VERSION, load_json
from src.compare_development import tune_on_first_day
from src.metrics import macro_f1
from src.infer import iso_ms, run_envelope
from src.model import Bundle, classify_events
from src.evaluate import evaluate
from src.features import build, windows
from src.labels import make_targets


class VersionedFeatureTests(unittest.TestCase):
    def test_schema_v2_preserves_v1_and_anchor_is_causal(self):
        first = np.array(load_json('fixtures/online-ready.json')['items'][0]['features'])
        series = np.vstack([first, first[:3]])
        v1_names, v1 = build(first[None], version=FEATURE_VERSION)
        v2_names, v2 = build(first[None], version=ENHANCED_FEATURE_VERSION)
        self.assertEqual(v2_names[:len(v1_names)], v1_names)
        self.assertGreater(len(set(v2_names)), len(v1_names))
        np.testing.assert_array_equal(v1[0], v2[0, :len(v1_names)])
        series[-3:, 0] *= -5
        _, offline = build(windows(series), version=ENHANCED_FEATURE_VERSION)
        np.testing.assert_array_equal(v2[0], offline[0])

    def test_prior_candidate_is_fully_observed_at_the_anchor(self):
        rd = np.r_[np.linspace(6, 3, 58), 2, 1, 0, 1, 2, 3, 2, 1, 0, -1]
        x = np.ones((64, 6))
        x[:, 0] = rd[:64]
        names, features = build(x[None], version=ENHANCED_FEATURE_VERSION)
        self.assertEqual(features[0, names.index('known_raw_candidate_three_minutes_ago')], 1)
        self.assertEqual(features[0, names.index('known_rd_candidate_side')], -1)
        labels, _ = make_targets(rd, load_json('configs/october-v2.json')['label'])
        self.assertEqual(labels[60], 1)
        self.assertEqual(labels[63], 0)

    def test_evaluate_rejects_wrong_label_horizon_before_loading_rows(self):
        fixed = {'dataset_fingerprint_sha256': 'source', 'config_sha256': 'frozen'}
        with patch('src.evaluate.Bundle', return_value=SimpleNamespace(manifest=fixed)), \
                patch('src.evaluate.load_json', return_value=fixed), patch('src.evaluate.read_partition') as read:
            with self.assertRaisesRegex(ValueError, 'Evaluation config differs'):
                evaluate(Path('cache'), Path('bundle'), Path('result'), {'label': {'right': 10}})
            read.assert_not_called()

    def test_vectorized_threshold_search_matches_explicit_confusions(self):
        probabilities = np.array([[0.3, 0.6, 0.1], [0.2, 0.7, 0.1], [0.15, 0.6, 0.25],
                                  [0.1, 0.7, 0.2], [0.12, 0.66, 0.22]])
        target = np.array([-1, 0, 1, 0, 0])
        grid = np.array([0.14, 0.24, 0.34])
        with patch('src.compare_development.THRESHOLDS', grid):
            threshold = tune_on_first_day(target, probabilities, np.ones(len(target), bool))
        ranked = [(macro_f1(target, classify_events(probabilities, {'down': a, 'up': b})), a, b)
                  for a in grid for b in grid]
        self.assertEqual(threshold, {'down': max(ranked)[1], 'up': max(ranked)[2]})

    def test_v2_artifact_emits_both_directions_with_a_no_turn_precursor(self):
        path = Path(os.environ.get('MARKETSCREENER_TEST_BUNDLE_V2', 'artifacts/model-v2'))
        if not (path / 'model-manifest.json').exists():
            self.skipTest('The local October v2 artifact is required for synthetic replay')
        bundle = Bundle(path)
        self.assertEqual(bundle.manifest['feature_schema_version'], ENHANCED_FEATURE_VERSION)
        config = load_json('configs/october-v2.json')
        adapter = DryRunAdapter(':memory:', config['decision'])
        self.addCleanup(adapter.close)
        fixture = load_json('fixtures/online-transitions-v2.json')
        first, second = [run_envelope(envelope, bundle, adapter, config, iso_ms(envelope['generatedAt']))
                         for envelope in fixture]
        self.assertTrue(all(row['predicted_turn_event'] == 'NO_TURN' and row['payload'] is None for row in first))
        self.assertEqual([row['predicted_turn_event'] for row in second], ['TURN_DOWN', 'TURN_UP'])
        self.assertEqual([row['payload']['signal'] for row in second], ['SELL', 'BUY'])
        for prior, row, item in zip(first, second, fixture[1]['items']):
            alpha = config['decision']['smoothing_alpha']
            rating = max(alpha * row['state_probabilities'][code] + (1 - alpha) * prior['state_probabilities'][code]
                         for code in ('-1', '1'))
            self.assertAlmostEqual(row['payload']['rating'], rating)
            self.assertEqual(row['payload']['price'], item['features'][-1][4])
        repeat = run_envelope(fixture[1], bundle, adapter, config, iso_ms(fixture[1]['generatedAt']))
        self.assertTrue(all(row['reason'] == 'duplicate' and row['payload'] is None for row in repeat))
