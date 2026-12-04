import unittest

import numpy as np

from src.common import MINUTE, WINDOW, load_json
from src.features import windows
from src.multitimeframe.context import build_context
from src.multitimeframe.data import support


class PooledContextTests(unittest.TestCase):
    def test_online_single_and_offline_batch_match_without_future_rows(self):
        w = np.asarray(load_json('fixtures/online-ready.json')['items'][0]['features'])
        names, single = build_context(w[None], 1)
        future = w[:3].copy()
        future[:, 0] = [3, 6, -12]
        batched_names, batched = build_context(windows(np.vstack((w, future))), 1)
        self.assertEqual(names, batched_names)
        self.assertEqual(len(names), 166)
        np.testing.assert_array_equal(single[0], batched[0])

    def test_support_covers_all_raw_minutes_and_the_future_close(self):
        config = load_json('configs/timeframes.json')
        for minutes in (1, 5, 15):
            for i, (start, stop, first, last) in enumerate(support(config, minutes)):
                embargo = config['embargo_minutes'] * MINUTE
                self.assertEqual(first - (WINDOW * minutes - 1) * MINUTE, start + (embargo if i else 0))
                self.assertEqual(last + (3 * minutes + 1) * MINUTE, stop - (embargo if i < 4 else 0))
