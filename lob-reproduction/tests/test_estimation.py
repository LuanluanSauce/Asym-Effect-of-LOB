import unittest

import numpy as np
import pandas as pd

from src.estimation import fit_ols_hac


class EstimationTests(unittest.TestCase):
    def test_ols_recovers_exact_linear_coefficients(self):
        x = np.arange(1.0, 101.0)
        X = pd.DataFrame({"x": x, "x2": x**2})
        y = pd.Series(2.0 + 3.0 * x - 0.5 * x**2)
        result = fit_ols_hac(X, y, bandwidth=3)
        self.assertAlmostEqual(result.params["const"], 2.0, places=7)
        self.assertAlmostEqual(result.params["x"], 3.0, places=7)
        self.assertAlmostEqual(result.params["x2"], -0.5, places=7)


if __name__ == "__main__":
    unittest.main()
