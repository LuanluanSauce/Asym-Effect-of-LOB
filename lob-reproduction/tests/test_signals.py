import unittest

import pandas as pd

from src.signals import returns_to_signals


class SignalTests(unittest.TestCase):
    def test_strict_threshold_and_zero_means_no_signal(self):
        values = pd.Series([-0.2, -0.1, 0.0, 0.1, 0.2])
        actual = returns_to_signals(values, threshold=0.1)
        self.assertEqual(actual.tolist(), [-1, 0, 0, 0, 1])

    def test_negative_threshold_rejected(self):
        with self.assertRaises(ValueError):
            returns_to_signals(pd.Series([0.0]), threshold=-0.1)


if __name__ == "__main__":
    unittest.main()
