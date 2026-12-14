import unittest

import numpy as np

from src.common import MINUTE
from src.multitimeframe.simulate import marked_sleeve, online_windows
from src.multitimeframe.trading import simulate_symbol


class PortfolioSimulationTests(unittest.TestCase):
    def test_live_eligible_windows_use_only_the_past(self):
        times = np.arange(84, dtype=np.int64) * MINUTE
        values = np.ones((len(times), 6))
        full = list(online_windows(times, values, 1, 0, 84 * MINUTE, 8))
        truncated = list(online_windows(times[:76], values[:76], 1, 0, 84 * MINUTE, 8))
        np.testing.assert_array_equal(full[0][0][:5], truncated[0][0])
        np.testing.assert_array_equal(full[0][1][:5], truncated[0][1])
        self.assertEqual(full[0][0][0], 72 * MINUTE)
        self.assertEqual(full[0][0][-1], 83 * MINUTE)

    def test_marks_use_last_closed_minute_and_roundtrip_cost_once(self):
        times = np.arange(8, dtype=np.int64) * MINUTE
        opens = np.array([100,100,100,100,100,120,120,120], dtype=float)
        closes = np.array([100,20,100,105,110,120,120,120], dtype=float)
        trades, _ = simulate_symbol(np.array([2 * MINUTE]), np.array([1]), times, opens, closes, 3, 8 * MINUTE)
        checkpoints = np.arange(2,7,dtype=np.int64)*MINUTE
        np.testing.assert_allclose(marked_sleeve(trades,times,closes,checkpoints,10), [1,.9999,1.0049,1.0199,1.0199])
