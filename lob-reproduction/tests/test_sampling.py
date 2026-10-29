import unittest

import pandas as pd

from src.sampling import calendar_bar_diagnostics, transaction_diagnostics


class SamplingTests(unittest.TestCase):
    def test_calendar_returns_do_not_cross_sessions(self):
        frame = pd.DataFrame(
            {
                "symbol": ["X"] * 4,
                "date": ["2026-09-30"] * 4,
                "session": ["morning", "morning", "afternoon", "afternoon"],
                "timestamp": pd.to_datetime(
                    [
                        "2026-09-30 11:29:59.0",
                        "2026-09-30 11:29:59.5",
                        "2026-09-30 13:00:00.0",
                        "2026-09-30 13:00:00.5",
                    ]
                ),
                "log_midquote": [1.0, 1.1, 2.0, 2.1],
                "return": [float("nan"), 0.1, float("nan"), 0.1],
            }
        )
        result = calendar_bar_diagnostics(frame, "500ms")
        self.assertEqual(result.loc[0, "return_observations"], 2)
        self.assertEqual(result.loc[0, "zero_returns"], 0)

    def test_transaction_diagnostics(self):
        frame = pd.DataFrame(
            {
                "symbol": ["X"] * 3,
                "date": ["2026-09-30"] * 3,
                "session": ["morning"] * 3,
                "timestamp": pd.to_datetime(
                    ["2026-09-30 09:30:00", "2026-09-30 09:30:01", "2026-09-30 09:30:02"]
                ),
                "return": [float("nan"), 0.0, 0.1],
            }
        )
        result = transaction_diagnostics(frame)
        self.assertEqual(result.loc[0, "return_observations"], 2)
        self.assertEqual(result.loc[0, "zero_return_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
