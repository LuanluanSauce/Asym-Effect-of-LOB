import contextlib
import hashlib
import io
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.hourly_estimation import (
    BETA_NAMES, SPECIFICATIONS, convexity_effect_bins, estimate_hourly_day, quantile_groups, table6_clustered,
)
from src.plot_data import histogram_quantile, panel_summary
from src.streaming_estimation import system_blocks
from src.streaming_pipeline import run_chunked_pipeline
from src.variables import SLOPE_VARIABLES


def random_features(date="2026-08-17", n=180):
    rng = np.random.default_rng(77)
    data = pd.DataFrame({"symbol": "X", "date": date, "timestamp": pd.date_range(date + " 09:30", periods=n, freq="s"),
                         "session": "morning", "trade_seq": np.arange(1, n + 1),
                         "trade_direction": rng.choice([-1, 1], n), "book_valid": True, "invalid_reason": "",
                         "log_midquote": rng.normal(4, 1e-4, n),
                         "convexity_ask": rng.uniform(0, 1, n), "convexity_bid": rng.uniform(0, 1, n)})
    data["midquote"] = np.exp(data.log_midquote)
    data["return"] = data.log_midquote.diff()
    for slope in SLOPE_VARIABLES:
        data[slope] = rng.normal(-15, .4, n)
    return data


class PaperAnalysisTests(unittest.TestCase):
    def test_appendix_volume_effects_use_slope_target_and_exclude_lag_zero(self):
        data = random_features()
        rows = estimate_hourly_day(data, "time_100ms")
        row = next(r for r in rows if r["hour_bin"] == 0 and r["specification"] == SPECIFICATIONS[1])
        _, X, Y, _ = next(system_blocks(data))
        a = np.column_stack([np.ones(len(X)), X])
        scales = np.sqrt((a*a).mean(axis=0))
        coefficients = np.linalg.lstsq(a/scales, Y, rcond=None)[0] / scales[:, None]
        names = ["const", *X.columns]
        for slope in SLOPE_VARIABLES:
            j = list(Y.columns).index(slope)
            values = [coefficients[names.index(f"trade_direction_lag{k}"), j] for k in range(1, 6)]
            self.assertAlmostEqual(row[slope + "::volume_immediate"], values[0], places=10)
            self.assertAlmostEqual(row[slope + "::volume_cumulative"], sum(values), places=10)

    def test_hourly_specs_match_independent_scaled_batch_ols(self):
        data = random_features()
        later = random_features()
        later["timestamp"] += pd.Timedelta(hours=1)
        later["trade_seq"] += len(data)
        later["log_midquote"] += 1  # must not enter the next hour's first return
        rows = estimate_hourly_day(pd.concat([data, later], ignore_index=True), "tick")
        fitted = [r for r in rows if r["status"] == "ok"]
        self.assertEqual(len(fitted), 4)
        _, X, Y, _ = next(system_blocks(data))
        for row in fitted:
            self.assertEqual(row["nobs"], 174)
            specx = X.drop(columns="trade_direction_lag0") if row["specification"] == SPECIFICATIONS[0] else X
            a = np.column_stack([np.ones(len(specx)), specx])
            scales = np.sqrt((a*a).mean(axis=0))
            expected = np.linalg.lstsq(a / scales, Y["return"], rcond=None)[0] / scales
            names = ["const", *specx.columns]
            for name, slope in zip(BETA_NAMES, SLOPE_VARIABLES):
                self.assertAlmostEqual(row[name], expected[names.index(slope + "_lag1")], places=10)
            self.assertAlmostEqual(row["delta_bid"], row["beta_bid_high"] - row["beta_bid_low"])

    def test_insufficient_and_rank_deficient_cells_are_not_zeros(self):
        short = estimate_hourly_day(random_features(n=50), "tick")
        self.assertTrue(all(r["status"] == "insufficient_observations" for r in short))
        flat = random_features()
        flat["log_midquote"] = 4.0
        rows = estimate_hourly_day(flat, "tick")
        self.assertEqual(rows[0]["status"], "rank_deficient")
        self.assertNotIn("beta_ask_low", rows[0])

    def test_quantile_ties_and_cluster_bootstrap(self):
        groups, cuts = quantile_groups([100] * 50 + [200] * 50)
        self.assertEqual(len(np.unique(groups[:50])), 1)
        self.assertLess(len(np.unique(cuts)), 9)
        empty, cuts_empty = quantile_groups([np.nan, np.nan])
        np.testing.assert_equal(empty, [0, 0])
        self.assertTrue(np.isnan(cuts_empty).all())
        panel = pd.DataFrame({"date": np.repeat(["a", "b", "c", "d"], 4), "status": "ok",
                              "convexity_ask": 1.0, "delta_ask": 2.0})
        summary, _ = convexity_effect_bins(panel, "ask", repetitions=100)
        first = summary.iloc[0]
        self.assertEqual(first["mean"], 2)
        self.assertEqual(first["ci_low"], 2)
        self.assertEqual(first["ci_high"], 2)
        self.assertEqual(first["dates"], 4)
        self.assertEqual(summary.n.sum(), len(panel))

    def test_panel_percentiles_and_exact_histogram_quantiles(self):
        frame = pd.DataFrame({"hour_bin": [0, 0, 0], "value": [1, 3, 20]})
        result = panel_summary(frame, ["value"], ["hour_bin"]).iloc[0]
        self.assertEqual(result["median"], 3)
        self.assertEqual(result["mean"], 8)
        v = np.array([0, 0, 1, 2, 10, 10, 10])
        for q in [.05, .25, .5, .95]:
            self.assertAlmostEqual(histogram_quantile(Counter(v.tolist()), q), np.quantile(v, q))

    def test_feature_manifest_pipeline_does_not_rewrite_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            features = root / "features"
            features.mkdir()
            entries, hashes = [], {}
            for date in ["2026-08-17", "2026-08-18"]:
                frame = random_features(date)
                path = features / (date + ".parquet")
                frame.to_parquet(path, index=False)
                hashes[path] = hashlib.sha256(path.read_bytes()).hexdigest()
                entries.append({"symbol": "X", "date": date, "path": str(path.relative_to(root)), "rows": len(frame)})
            pd.DataFrame(entries).to_csv(features / "manifest.csv", index=False)
            config = {"data": {"kind": "feature_chunks", "input_path": "features/manifest.csv"},
                      "pipeline": {"processed_directory": "features", "output_directory": "outputs"},
                      "model": {"var_lags": 5, "newey_west_bandwidth": 2}, "forecast": {"enabled": False}}
            with contextlib.redirect_stdout(io.StringIO()):
                summary = run_chunked_pipeline(config, root)
            self.assertEqual(summary["snapshot_rows"], 360)
            self.assertTrue((root / "outputs/tables/table5_h3.csv").exists())
            for path, digest in hashes.items():
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)

    def test_table6_dummy_regression_is_signed_high_minus_low(self):
        panel = pd.DataFrame({"date": np.repeat(np.arange(10).astype(str), 4), "hour_bin": np.tile(np.arange(4), 10), "status": "ok"})
        panel["delta_ask"] = .1 + .2 * panel.hour_bin.eq(0) - .3 * panel.hour_bin.eq(3)
        panel["delta_bid"] = -panel.delta_ask
        table = table6_clustered(panel)
        np.testing.assert_allclose(table.loc[table.side.eq("ask"), "coefficient"], [.1, .2, -.3], atol=1e-12)
        np.testing.assert_allclose(table.loc[table.side.eq("bid"), "coefficient"], [-.1, -.2, .3], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
