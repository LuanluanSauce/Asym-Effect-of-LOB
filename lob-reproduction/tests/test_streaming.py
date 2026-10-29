"""Numerical equivalence, sample boundaries and causal feature validation."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.chunking import iter_symbol_days
from src.design_matrix import build_equation_matrix
from src.streaming_estimation import StreamingOLS, system_blocks
from src.variables import SLOPE_VARIABLES, compute_variables
from test_variables import hand_book


class StreamingTests(unittest.TestCase):
    def test_bartlett_rolling_gram_matches_short_runs_and_zero_bandwidth(self):
        rng = np.random.default_rng(123)
        X = pd.DataFrame(rng.normal(size=(18, 2)), columns=["a", "b"])
        Y = pd.DataFrame({"y": rng.normal(size=18)})
        runs = np.array([0] + [1] * 2 + [2] * 7 + [3] * 8)
        for bandwidth in (0, 2, 9):
            model = StreamingOLS(bandwidth)
            model.update_ols(X, Y)
            model.solve()
            model.update_hac(X, Y, runs)
            a = np.column_stack([np.ones(len(X)), X])
            score = (a / model.scales) * (Y.to_numpy() - a @ model.beta)
            expected = score.T @ score
            for lag in range(1, min(bandwidth, len(X) - 1) + 1):
                keep = runs[lag:] == runs[:-lag]
                cross = score[lag:][keep].T @ score[:-lag][keep]
                expected += (1 - lag / (bandwidth + 1)) * (cross + cross.T)
            np.testing.assert_allclose(model.meat[0], expected, rtol=1e-13, atol=1e-13)

    def test_qr_coefficients_and_segmented_hac_match_direct_reference(self):
        rng = np.random.default_rng(42)
        n = 180
        X = pd.DataFrame({
            "tiny_return": rng.normal(0, 1e-5, n),
            "large_log_level": rng.normal(-16, 0.2, n),
            "direction": rng.choice([-1, 1], n),
        })
        A = np.column_stack([np.ones(n), X])
        Y = pd.DataFrame(A @ np.array([[0.01, 1.0], [2.0, -5.0], [0.002, 0.2], [0.001, 0.3]]) + rng.normal(0, 1e-3, (n, 2)), columns=["r", "z"])
        model = StreamingOLS(bandwidth=3)
        for start, end in ((0, 80), (80, n)):
            model.update_ols(X.iloc[start:end], Y.iloc[start:end])
        model.solve()
        runs = np.r_[np.zeros(35), np.ones(45), np.full(100, 2)]
        for start, end in ((0, 80), (80, n)):
            model.update_hac(X.iloc[start:end], Y.iloc[start:end], runs[start:end])
        results = model.results("X")
        beta = np.linalg.lstsq(A, Y.to_numpy(), rcond=None)[0]
        pinv_x = np.linalg.pinv(A)
        bread = pinv_x @ pinv_x.T
        for j, target in enumerate(Y.columns):
            np.testing.assert_allclose(results[target].params, beta[:, j], rtol=1e-7, atol=1e-8)
            scores = A * (Y.to_numpy()[:, j] - A @ beta[:, j])[:, None]
            meat = scores.T @ scores
            for lag in range(1, 4):
                keep = runs[lag:] == runs[:-lag]
                cross = scores[lag:][keep].T @ scores[:-lag][keep]
                meat += (1 - lag / 4) * (cross + cross.T)
            expected = bread @ meat @ bread * n / (n - A.shape[1])
            np.testing.assert_allclose(results[target].covariance, expected, rtol=2e-6, atol=1e-10)

    def test_shared_system_equals_equation_builder_and_does_not_bridge_invalid(self):
        rng = np.random.default_rng(3)
        n = 40
        frame = pd.DataFrame({
            "symbol": "X", "date": "2026-08-17", "trade_seq": np.arange(1, n + 1),
            "timestamp": pd.date_range("2026-08-17 09:30:00", periods=n, freq="ms"),
            "trade_direction": rng.choice([-1, 1], n), "return": rng.normal(0, 1e-4, n),
            "session": ["morning"] * 20 + ["afternoon"] * 20, "book_valid": True,
        })
        for name in SLOPE_VARIABLES:
            frame[name] = rng.normal(-15, 1, n)
        frame.loc[12, ["return", *SLOPE_VARIABLES]] = np.nan
        frame.loc[12, "book_valid"] = False
        for kind, X, Y, runs in system_blocks(frame):
            self.assertNotIn(12, X.index)
            self.assertFalse(set(range(13, 18)) & set(X.index))
            for target in Y.columns:
                expected_x, expected_y = build_equation_matrix(frame, target)
                np.testing.assert_allclose(X.to_numpy(), expected_x.to_numpy())
                np.testing.assert_allclose(Y[target], expected_y)
            self.assertGreater(len(np.unique(runs)), 1)

    def test_same_direction_features_are_causal_and_reset_each_session(self):
        rows = [hand_book(i) for i in range(1, 6)]
        frame = pd.DataFrame(rows)
        frame["trade_direction"] = [1, 1, -1, -1, -1]
        frame["session"] = ["morning"] * 4 + ["afternoon"]
        data = compute_variables(frame)
        self.assertEqual(data.same_direction_run_length.tolist(), [1, 2, 1, 2, 1])
        self.assertEqual(data.same_direction_elapsed_ms.tolist(), [0, 1, 0, 1, 0])
        self.assertEqual(len(data), 5)

    def test_reader_combines_split_row_groups_within_a_day(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source.parquet"
            frame = pd.DataFrame({"symbol": ["X"] * 6, "date": ["20260817"] * 4 + ["20260818"] * 2, "value": range(6)})
            pq.write_table(pa.Table.from_pandas(frame), path, row_group_size=2)
            chunks = list(iter_symbol_days(path))
            self.assertEqual([len(x[2]) for x in chunks], [4, 2])
            self.assertEqual(chunks[0][2].value.tolist(), [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
