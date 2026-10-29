import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.extract_backtest_lob import load_merged_events
from src.paper_data import (
    BOOK_METRICS, TrackedDepth, book_metrics, compact_regular_features, hour_bins,
    interval_flows, query_event_states, regular_grid,
)
from src.variables import compute_variables
from test_event_sampling import event_files
from test_variables import hand_book


class PaperDataTests(unittest.TestCase):
    def test_indexed_depth_matches_sorted_mapping_and_cache_invalidation(self):
        from scripts.extract_backtest_lob import _book_levels
        from collections import defaultdict
        rng = np.random.default_rng(18)
        for bid in (False, True):
            indexed = TrackedDepth(bid=bid)
            reference = defaultdict(int)
            previous = []
            for _ in range(700):
                price = int(rng.integers(900000, 900060))
                version = indexed.top_version
                if price in reference and rng.uniform() < .25:
                    del reference[price]
                    del indexed[price]
                else:
                    quantity = int(rng.integers(1, 10000))
                    reference[price] = quantity
                    indexed[price] = quantity
                levels = indexed.levels()
                self.assertEqual(levels, _book_levels({3 if bid else 1: reference}, 3 if bid else 1))
                if previous != levels:
                    self.assertGreater(indexed.top_version, version)
                previous = levels

    def test_scalar_book_matches_existing_variables(self):
        raw = hand_book()
        bids = [(raw[f"bid_price_{i}"], raw[f"bid_qty_{i}"]) for i in range(1, 21)]
        asks = [(raw[f"ask_price_{i}"], raw[f"ask_qty_{i}"]) for i in range(1, 21)]
        actual = dict(zip(BOOK_METRICS, book_metrics(bids, asks)))
        expected = compute_variables(pd.DataFrame([raw])).iloc[0]
        for name in BOOK_METRICS:
            if name in expected:
                self.assertAlmostEqual(actual[name], expected[name], places=12)
        self.assertAlmostEqual(actual["book_spread"], np.mean([a[0] for a in asks]) - np.mean([b[0] for b in bids]))
        incomplete = book_metrics(bids[:-1], asks)
        self.assertTrue(np.isfinite(incomplete[0]))
        self.assertTrue(np.isnan(incomplete[1:]).all())

    def test_asof_uses_all_tied_events_and_order_only_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            op, tp = event_files(Path(directory))
            events, _, _ = load_merged_events(op, tp)
            queries = np.array([34_201_999, 34_202_000, 34_202_001, 34_203_000])
            states, _, _ = query_event_states(events, queries)
        # Only two levels in this fixture: best quote remains available, slopes do not.
        np.testing.assert_allclose(states[:, 0], [100, 99.5, 99.5, 99.25])
        self.assertTrue(np.isnan(states[:, 1:]).all())

    def test_100ms_grid_and_half_open_volume(self):
        starts, ends, codes = regular_grid(100)
        self.assertEqual(len(starts), 142200)
        self.assertEqual(starts[72000], 46_800_000)
        t = np.array([starts[0], ends[0], ends[0], ends[1]])
        q, x, n = interval_flows(t, np.array([5, 10, 20, 30]), np.array([1, 1, -1, 1]), starts[:3], ends[:3])
        np.testing.assert_equal(q, [5, 30, 30])
        np.testing.assert_equal(x, [5, -10, 30])
        np.testing.assert_equal(n, [1, 2, 1])
        np.testing.assert_equal(hour_bins([34_200_000, 37_800_000, 41_400_000, 46_800_000, 50_220_000, 53_820_000]), [0, 1, -1, 2, 3, -1])

    def test_regular_returns_do_not_bridge_bad_quotes_or_lunch(self):
        states = np.ones((5, len(BOOK_METRICS)))
        states[:, 1] = [100, np.nan, 102, 200, 201]
        frame = compact_regular_features("X", "2026-08-17", np.zeros(5), np.arange(1, 6) * 100,
                                        np.array([0, 0, 0, 1, 1]), states, np.ones(5), np.zeros(5), np.ones(5))
        self.assertTrue(frame["return"].iloc[:4].isna().all())
        self.assertAlmostEqual(frame["return"].iloc[4], np.log(201 / 200))


if __name__ == "__main__":
    unittest.main()
