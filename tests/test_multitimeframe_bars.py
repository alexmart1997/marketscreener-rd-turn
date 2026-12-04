import unittest

import numpy as np

from src.common import MINUTE
from src.multitimeframe.bars import aggregate_bars, split_contiguous


def minute_bars(minutes):
    minutes = np.asarray(minutes, dtype=np.int64)
    price = 100 + minutes
    values = np.column_stack((minutes - 3, price, price + 3, price - 1, price + 1, minutes + 1))
    return minutes * MINUTE, values


class AggregateBarsTests(unittest.TestCase):
    def test_5m_preserves_ohlcv_semantics(self):
        timestamps, values = minute_bars(range(10))
        anchors, bars = aggregate_bars(timestamps, values, 5)
        np.testing.assert_array_equal(anchors, [4 * MINUTE, 9 * MINUTE])
        np.testing.assert_array_equal(bars, [[1, 100, 107, 99, 105, 15], [6, 105, 112, 104, 110, 40]])
        self.assertEqual(anchors.dtype, np.dtype(np.int64))
        self.assertEqual(bars.dtype, np.dtype(np.float64))

    def test_incomplete_buckets_and_gaps_are_removed(self):
        timestamps, values = minute_bars([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20])
        anchors, bars = aggregate_bars(timestamps, values, 5)
        np.testing.assert_array_equal(anchors, np.array([9, 19]) * MINUTE)
        sections = list(split_contiguous(anchors, bars, 5))
        self.assertEqual(len(sections), 2)
        np.testing.assert_array_equal(sections[0][0], [9 * MINUTE])
        np.testing.assert_array_equal(sections[1][0], [19 * MINUTE])

    def test_prefix_at_utc_midnight_uses_no_future_candles(self):
        timestamps, values = minute_bars(range(1425, 1470))
        prefix_t, prefix_bars = aggregate_bars(timestamps[:29], values[:29], 15)
        full_t, full_bars = aggregate_bars(timestamps, values, 15)
        np.testing.assert_array_equal(full_t, np.array([1439, 1454, 1469]) * MINUTE)
        np.testing.assert_array_equal(prefix_t, full_t[:1])
        np.testing.assert_array_equal(prefix_bars, full_bars[:1])
        ready_t, ready_bars = aggregate_bars(timestamps[:30], values[:30], 15)
        np.testing.assert_array_equal(ready_t, full_t[:2])
        np.testing.assert_array_equal(ready_bars, full_bars[:2])

    def test_one_minute_preserves_values_and_validates_grid_and_order(self):
        timestamps, values = minute_bars([0, 1, 3])
        anchors, bars = aggregate_bars(timestamps, values, 1)
        np.testing.assert_array_equal(anchors, timestamps)
        np.testing.assert_array_equal(bars, values)
        for bad in (timestamps + 1, timestamps[::-1], np.array([0, 0, MINUTE]), timestamps.astype(float)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                aggregate_bars(bad, values, 1)

    def test_malformed_candles_and_timeframe_are_rejected(self):
        timestamps, values = minute_bars([0, 1])
        invalid = values.astype(float)
        invalid[0, 2] = np.nan
        with self.assertRaises(ValueError):
            aggregate_bars(timestamps, invalid, 5)
        invalid[0, 2] = -1
        with self.assertRaises(ValueError):
            aggregate_bars(timestamps, invalid, 5)
        with self.assertRaises(ValueError):
            aggregate_bars(timestamps, values, True)

    def test_empty_or_short_history(self):
        timestamps, values = minute_bars([1, 2, 3])
        for times, candles in ((timestamps[:0], values[:0]), (timestamps, values)):
            anchors, bars = aggregate_bars(times, candles, 5)
            self.assertEqual(anchors.shape, (0,))
            self.assertEqual(bars.shape, (0, 6))
            self.assertEqual(list(split_contiguous(anchors, bars, 5)), [])
