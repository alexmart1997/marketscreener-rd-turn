import unittest

import numpy as np

from src.common import COLUMNS
from src.multitimeframe.price import PRICE_CLASSES, price_baselines, price_neutral_band, price_target_spec, price_targets


def constant_bars(size, close=100.0):
    bars = np.ones((size, len(COLUMNS)), dtype=float)
    for name in ('open', 'high', 'low', 'close'):
        bars[:, COLUMNS.index(name)] = close
    return bars


class PriceDirectionTests(unittest.TestCase):
    def test_all_three_directions_and_boundary_unavailability(self):
        close_column = COLUMNS.index('close')
        flat = constant_bars(32)
        upper, lower, near_flat = flat.copy(), flat.copy(), flat.copy()
        upper[23, close_column] *= np.exp(0.001)
        lower[23, close_column] *= np.exp(-0.001)
        near_flat[23, close_column] *= np.exp(0.00005)
        self.assertEqual(price_targets(upper)[20], 1)
        self.assertEqual(price_targets(lower)[20], -1)
        self.assertEqual(price_targets(near_flat)[20], 0)
        labels = price_targets(flat)
        self.assertEqual(labels.dtype, np.int8)
        np.testing.assert_array_equal(labels[:16], np.full(16, 9))
        np.testing.assert_array_equal(labels[16:-3], np.zeros(13))
        np.testing.assert_array_equal(labels[-3:], np.full(3, 9))
        self.assertTrue(np.all(price_targets(flat[:19]) == 9))

    def test_band_depends_only_on_data_through_anchor(self):
        bars = constant_bars(40)
        log_returns = np.array([0.004, -0.001, 0.002, -0.003] * 10)
        bars[:, COLUMNS.index('close')] = 100 * np.exp(np.cumsum(log_returns))
        anchor = 24
        actual = price_neutral_band(bars, horizon=3)
        expected = 0.65 * np.sqrt(3) * np.median(np.abs(log_returns[anchor - 15:anchor + 1]))
        self.assertAlmostEqual(actual[anchor], expected, places=13)
        future_shock = bars.copy()
        future_shock[anchor + 1:, COLUMNS.index('close')] *= 4
        np.testing.assert_array_equal(actual[:anchor + 1], price_neutral_band(future_shock)[:anchor + 1])

    def test_price_level_scale_invariance_and_horizon(self):
        bars = constant_bars(30)
        bars[21, COLUMNS.index('close')] *= 0.99
        bars[23, COLUMNS.index('close')] *= 1.01
        self.assertEqual(price_targets(bars, horizon=1)[20], -1)
        self.assertEqual(price_targets(bars, horizon=3)[20], 1)
        multiplied = bars.copy()
        multiplied[:, COLUMNS.index('close')] *= 1000
        np.testing.assert_array_equal(price_targets(bars), price_targets(multiplied))
        self.assertEqual(list(PRICE_CLASSES), [-1, 0, 1])
        self.assertEqual(price_target_spec(3)['horizon_bars'], 3)

    def test_baselines_have_an_abstention_band(self):
        names = ['close_volatility_21', 'close_log_return_3']
        result = price_baselines(np.array([[0.0005, 0.001], [0.005, -0.001], [0.0005, -0.001]]), names)
        np.testing.assert_array_equal(result['close_momentum'], [1, 0, -1])
        np.testing.assert_array_equal(result['close_mean_reversion'], [-1, 0, 1])

    def test_nonfinite_and_invalid_input_is_rejected(self):
        bars = constant_bars(20)
        with self.assertRaises(ValueError):
            price_targets(bars[:, :-1])
        for horizon in (False, -1, 0, 1.5):
            with self.assertRaises(ValueError):
                price_targets(bars, horizon=horizon)
        for bad_close in (-1, 0, np.nan, np.inf):
            malformed = bars.copy()
            malformed[0, COLUMNS.index('close')] = bad_close
            with self.assertRaises(ValueError):
                price_targets(malformed)
