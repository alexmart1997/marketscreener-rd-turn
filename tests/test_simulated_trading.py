import unittest

import numpy as np

from src.common import MINUTE
from src.multitimeframe.trading import TRADE_DTYPE, simulate_symbol


def play(signals, codes, raw, opens, closes=None, *, horizon=3, stop=20, delay=1, volume=None):
    return simulate_symbol(np.asarray(signals) * MINUTE, codes, np.asarray(raw) * MINUTE,
                           opens, opens if closes is None else closes, horizon, stop * MINUTE,
                           entry_delay_minutes=delay, raw_volume=volume)


class SimulatedTradingTests(unittest.TestCase):
    def test_fill_is_strictly_later_and_exits_use_open_on_target(self):
        trades, counts = play([2, 5, 6, 8], [1, -1, 1, 0], list(range(10)),
                              [1, 1, 90, 100, 999, 110, 200, 999, 190, 1], [500] * 10)
        np.testing.assert_array_equal(trades['signal_close_ms'], [2 * MINUTE, 5 * MINUTE])
        np.testing.assert_array_equal(trades['entry_ms'], [3 * MINUTE, 6 * MINUTE])
        np.testing.assert_array_equal(trades['exit_ms'], [5 * MINUTE, 8 * MINUTE])
        np.testing.assert_array_equal(trades['side'], [1, -1])
        np.testing.assert_allclose(trades['gross_return'], [0.10, 0.05])
        self.assertEqual(counts, {'signals': 3, 'skipped_busy': 1, 'missing_entry': 0,
                                  'after_cutoff': 0, 'trades': 2, 'delayed_exits': 0, 'terminal_exits': 0})

    def test_no_fill_when_entry_minute_is_absent(self):
        trades, counts = play([2, 4], [1, -1], [2, 4, 5, 7], [99, 99, 100, 90])
        self.assertEqual(counts['missing_entry'], 1)
        self.assertEqual(counts['skipped_busy'], 0)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]['entry_ms'], 5 * MINUTE)
        self.assertAlmostEqual(trades[0]['gross_return'], 0.10)

    def test_missing_exit_delays_fill_to_first_observed_open(self):
        trades, counts = play([2, 5, 7], [1, -1, 1], [3, 4, 7, 8, 10], [100, 99, 110, 120, 132])
        self.assertEqual(counts['skipped_busy'], 1)
        self.assertEqual(counts['delayed_exits'], 1)
        self.assertEqual(counts['terminal_exits'], 0)
        self.assertEqual(trades[0]['scheduled_exit_ms'], 5 * MINUTE)
        self.assertEqual(trades[0]['exit_ms'], 7 * MINUTE)
        self.assertTrue(trades[0]['delayed_exit'])
        self.assertEqual(trades[1]['signal_close_ms'], 7 * MINUTE)
        self.assertEqual(trades[1]['exit_ms'], 10 * MINUTE)
        np.testing.assert_allclose(trades['gross_return'], [0.10, 0.10])

    def test_terminal_mark_retains_position_and_never_reads_beyond_cutoff(self):
        trades, counts = play([2, 6, 8], [1, -1, 1], [3, 5, 10],
                              [100, 105, float('nan')], [101, 115, float('nan')], horizon=4, stop=10)
        self.assertEqual(len(trades), 1)
        self.assertEqual(counts['terminal_exits'], 1)
        self.assertEqual(counts['after_cutoff'], 2)
        self.assertFalse(trades[0]['delayed_exit'])
        self.assertTrue(trades[0]['terminal_exit'])
        self.assertEqual(trades[0]['exit_ms'], 6 * MINUTE)
        self.assertAlmostEqual(trades[0]['gross_return'], 0.15)
        _, counts = play([1, 4], [1, -1], [2, 3, 10], [100, 110, 99], horizon=3, stop=10)
        self.assertEqual(counts['terminal_exits'], 1)
        self.assertEqual(counts['skipped_busy'], 1)

    def test_exclusive_cutoff_rejects_even_a_perfect_fill_at_stop(self):
        trades, counts = play([2, 3, 6], [1, 1, -1], [3, 4, 5, 6], [100, 200, 300, 400], horizon=3, stop=6)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]['exit_ms'], 5 * MINUTE)
        self.assertEqual(counts['after_cutoff'], 2)

    def test_entry_only_is_marked_at_that_candle_close(self):
        trades, counts = play([2], [1], [3], [100], [110], horizon=3, stop=10)
        self.assertTrue(trades[0]['terminal_exit'])
        self.assertEqual(trades[0]['exit_ms'], 4 * MINUTE)
        self.assertAlmostEqual(trades[0]['gross_return'], 0.10)
        self.assertEqual(counts['terminal_exits'], 1)

    def test_zero_volume_cancels_entry_and_delays_exit(self):
        trades, counts = play([1, 3], [1, -1], [2, 4, 6, 7, 8], [999, 100, 10, 20, 90], volume=[0, 5, 0, 0, 3])
        self.assertEqual(counts['missing_entry'], 1)
        self.assertEqual(counts['delayed_exits'], 1)
        self.assertEqual(counts['terminal_exits'], 0)
        self.assertEqual(trades[0]['entry_ms'], 4 * MINUTE)
        self.assertEqual(trades[0]['scheduled_exit_ms'], 6 * MINUTE)
        self.assertEqual(trades[0]['exit_ms'], 8 * MINUTE)
        self.assertAlmostEqual(trades[0]['gross_return'], 0.10)

    def test_terminal_uses_last_close_even_if_zero_volume(self):
        trades, counts = play([2], [1], [3, 5, 9, 10], [100, 105, 108, 200], [101, 106, 112, 220],
                              volume=[1, 0, 0, 1], stop=10)
        self.assertEqual(counts['terminal_exits'], 1)
        self.assertEqual(counts['delayed_exits'], 0)
        self.assertEqual(trades[0]['exit_ms'], 10 * MINUTE)
        self.assertAlmostEqual(trades[0]['gross_return'], 0.12)

    def test_two_minute_delay_keeps_the_exit_anchored_to_the_decision(self):
        trades, counts = play([2], [1], [3, 4, 5], [200, 100, 110], delay=2, volume=[1, 1, 1])
        self.assertEqual(counts['trades'], 1)
        self.assertEqual(trades[0]['entry_ms'], 4 * MINUTE)
        self.assertEqual(trades[0]['exit_ms'], 5 * MINUTE)
        self.assertAlmostEqual(trades[0]['gross_return'], 0.10)

    def test_invalid_volume_and_entry_delay_are_rejected(self):
        for volume in ([0, 1], [-1], [float('inf')], [float('nan')], [True]):
            with self.subTest(volume=volume), self.assertRaisesRegex(ValueError, 'raw_volume'):
                play([2], [1], [3], [100], volume=volume)
        for delay in (0, -1, 3, 4, True, 1.0):
            with self.subTest(delay=delay), self.assertRaisesRegex(ValueError, 'entry_delay_minutes'):
                play([2], [1], [3], [100], delay=delay)
        with self.assertRaisesRegex(ValueError, 'entry_delay_minutes'):
            play([2], [1], [3], [100], horizon=1)

    def test_flat_and_empty_have_stable_empty_schema(self):
        for signals, codes, raw in (([], [], []), ([1], [0], [2])):
            trades, counts = play(signals, codes, raw, [100] * len(raw))
            self.assertEqual(trades.dtype, TRADE_DTYPE)
            self.assertEqual(trades.shape, (0,))
            self.assertTrue(all(value == 0 for value in counts.values()))
        _, counts = play([1], [1], [], [])
        self.assertEqual(counts['missing_entry'], 1)

    def test_invalid_inputs_are_rejected_instead_of_silently_sorted_or_cast(self):
        for signal_times, codes, raw_times, opens, closes in (
            ([2, 1], [1, -1], [3, 4], [100, 110], [100, 110]),
            ([1, 1], [1, -1], [3, 4], [100, 110], [100, 110]),
            ([1], [True], [3], [100], [100]),
            ([1], [1.0], [3], [100], [100]),
            ([1], [2], [3], [100], [100]),
            ([1], [1], [3, 3], [100, 110], [100, 110]),
            ([1], [1], [3], [0], [100]),
            ([1], [1], [3], [100], [float('inf')]),
            ([1], [1], [3], [100], []),
        ):
            with self.subTest(signals=signal_times, codes=codes, raw=raw_times, opens=opens, closes=closes):
                with self.assertRaises(ValueError):
                    play(signal_times, codes, raw_times, opens, closes)
        with self.assertRaises(ValueError):
            simulate_symbol([1], [1], [], [], [], 3, 5 * MINUTE)
        with self.assertRaises(ValueError):
            simulate_symbol([], [], [], [], [], 3, 1)
        with self.assertRaises(ValueError):
            play([], [], [], [], horizon=0)
