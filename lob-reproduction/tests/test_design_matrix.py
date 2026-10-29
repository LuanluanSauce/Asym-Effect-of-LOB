import unittest

import pandas as pd

from src.design_matrix import build_equation_matrix, build_forecast_matrix
from src.variables import SLOPE_VARIABLES


def variable_rows(n=8):
    rows = []
    for i in range(1, n + 1):
        row = {
            "symbol": "X",
            "date": "2026-01-05",
            "timestamp": pd.Timestamp("2026-01-05") + pd.Timedelta(milliseconds=i),
            "trade_seq": i,
            "return": float(i),
            "trade_direction": 1 if i % 2 else -1,
        }
        row.update({name: 10.0 * j + i for j, name in enumerate(SLOPE_VARIABLES)})
        rows.append(row)
    return pd.DataFrame(rows)


class DesignMatrixTests(unittest.TestCase):
    def test_equation_contemporaneous_direction_rules(self):
        data = variable_rows()
        return_x, _ = build_equation_matrix(data, "return", lags=2)
        trade_x, _ = build_equation_matrix(data, "trade_direction", lags=2)
        slope_x, _ = build_equation_matrix(data, SLOPE_VARIABLES[0], lags=2)
        self.assertIn("trade_direction_lag0", return_x.columns)
        self.assertIn("trade_direction_lag0", slope_x.columns)
        self.assertNotIn("trade_direction_lag0", trade_x.columns)

    def test_forecast_row_uses_only_information_through_t(self):
        X, y, meta = build_forecast_matrix(variable_rows(), lags=2)
        self.assertEqual(meta.loc[0, "trade_seq"], 2)
        self.assertEqual(X.loc[0, "return_lag1"], 2.0)  # r_t
        self.assertEqual(X.loc[0, "return_lag2"], 1.0)  # r_(t-1)
        self.assertEqual(y.loc[0], 3.0)                  # target r_(t+1)
        self.assertNotIn("trade_direction_lag0", X.columns)

    def test_lags_do_not_cross_day_boundaries(self):
        first = variable_rows(4)
        second = variable_rows(4)
        second["date"] = "2026-01-06"
        second["timestamp"] += pd.Timedelta(days=1)
        X, _ = build_equation_matrix(pd.concat([first, second]), "return", lags=2)
        self.assertEqual(len(X), 4)  # two usable rows per day

    def test_lags_do_not_cross_session_boundaries(self):
        data = variable_rows(8)
        data["session"] = ["morning"] * 4 + ["afternoon"] * 4
        X, _ = build_equation_matrix(data, "return", lags=2)
        self.assertEqual(len(X), 4)  # two usable rows per session


if __name__ == "__main__":
    unittest.main()
