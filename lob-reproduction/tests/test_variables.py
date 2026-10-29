import unittest
import numpy as np
import pandas as pd
from src.variables import compute_variables


def hand_book(seq: int = 1) -> dict:
    row = {
        "symbol": "TEST",
        "date": "2026-01-05",
        "timestamp": pd.Timestamp("2026-01-05 09:00:00") + pd.Timedelta(milliseconds=seq),
        "trade_seq": seq,
        "trade_direction": 1,
    }
    for level in range(1, 21):
        row[f"ask_price_{level}"] = 100.01 + 0.01 * (level - 1)
        row[f"bid_price_{level}"] = 99.99 - 0.01 * (level - 1)
        row[f"ask_qty_{level}"] = 10.0
        row[f"bid_qty_{level}"] = 10.0
    return row


class VariableTests(unittest.TestCase):
    def test_hand_calculated_slopes_and_convexity(self):
        result = compute_variables(pd.DataFrame([hand_book(1), hand_book(2)]))
        row = result.iloc[0]
        self.assertAlmostEqual(row["slope_ask_1_5"], 0.04 / 40.0)
        self.assertAlmostEqual(row["slope_ask_5_20"], 0.15 / 150.0)
        self.assertAlmostEqual(row["slope_bid_1_5"], -0.04 / 40.0)
        self.assertAlmostEqual(row["convexity_ask"], 0.0, places=12)
        self.assertAlmostEqual(row["log_slope_ask_1_5"], np.log(0.001))
        self.assertTrue(row["book_valid"])

    def test_invalid_quantity_is_audited_not_filled(self):
        bad = hand_book()
        bad["ask_qty_3"] = 0
        result = compute_variables(pd.DataFrame([bad]))
        self.assertFalse(result.loc[0, "book_valid"])
        self.assertIn("invalid_ask_quantity", result.loc[0, "invalid_reason"])
        self.assertTrue(np.isnan(result.loc[0, "slope_ask_1_5"]))

    def test_returns_do_not_cross_days(self):
        rows = [hand_book(1), hand_book(2)]
        rows[1]["date"] = "2026-01-06"
        rows[1]["timestamp"] = pd.Timestamp("2026-01-06 09:00:00")
        result = compute_variables(pd.DataFrame(rows))
        self.assertTrue(result["return"].isna().all())

    def test_returns_do_not_cross_sessions(self):
        rows = [hand_book(1), hand_book(2)]
        frame = pd.DataFrame(rows)
        frame["session"] = ["morning", "afternoon"]
        result = compute_variables(frame)
        self.assertTrue(result["return"].isna().all())


if __name__ == "__main__":
    unittest.main()
