"""Stock-specific OLS estimation with Newey-West (HAC) covariance."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import stats
from .design_matrix import build_equation_matrix


@dataclass
class OLSResult:
    equation: str
    symbol: str
    params: pd.Series
    covariance: pd.DataFrame
    standard_errors: pd.Series
    t_values: pd.Series
    p_values: pd.Series
    fitted_values: pd.Series
    residuals: pd.Series
    nobs: int
    r_squared: float
    hac_bandwidth: int

    def predict(self, X: pd.DataFrame) -> pd.Series:
        missing = [c for c in self.params.index if c != "const" and c not in X]
        if missing:
            raise ValueError(f"Prediction matrix is missing features: {missing}")
        values = np.column_stack(
            [np.ones(len(X)), X[[c for c in self.params.index if c != "const"]]]
        )
        return pd.Series(values @ self.params.to_numpy(), index=X.index, name="prediction")

    def coefficient_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "coefficient": self.params,
                "std_error_hac": self.standard_errors,
                "t_value": self.t_values,
                "p_value": self.p_values,
            }
        )


def _newey_west_covariance(X: np.ndarray, residuals: np.ndarray, bandwidth: int) -> np.ndarray:
    """Bartlett-kernel HAC sandwich covariance (Newey-West, 1987)."""
    nobs, nvars = X.shape
    xu = X * residuals[:, None]
    meat = xu.T @ xu
    for lag in range(1, min(bandwidth, nobs - 1) + 1):
        weight = 1.0 - lag / (bandwidth + 1.0)
        cross = xu[lag:].T @ xu[:-lag]
        meat += weight * (cross + cross.T)
    bread = np.linalg.pinv(X.T @ X)
    covariance = bread @ meat @ bread
    # HC1-style finite-sample correction; asymptotically one.
    if nobs > nvars:
        covariance *= nobs / (nobs - nvars)
    return covariance


def fit_ols_hac(
    X: pd.DataFrame,
    y: pd.Series,
    bandwidth: int = 5,
    equation: str = "return",
    symbol: str = "",
) -> OLSResult:
    if bandwidth < 0:
        raise ValueError("HAC bandwidth must be nonnegative")
    if len(X) != len(y) or len(X) == 0:
        raise ValueError("X and y must have the same positive number of rows")
    if not np.isfinite(X.to_numpy(dtype=float)).all() or not np.isfinite(
        y.to_numpy(dtype=float)
    ).all():
        raise ValueError("OLS inputs must be finite")
    names = ["const", *X.columns]
    x_values = np.column_stack([np.ones(len(X)), X.to_numpy(dtype=float)])
    y_values = y.to_numpy(dtype=float)
    if len(X) <= x_values.shape[1]:
        raise ValueError(
            f"Insufficient observations: {len(X)} rows for {x_values.shape[1]} parameters"
        )
    beta = np.linalg.pinv(x_values) @ y_values
    fitted = x_values @ beta
    residuals = y_values - fitted
    covariance = _newey_west_covariance(x_values, residuals, bandwidth)
    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    t_values = np.divide(
        beta,
        standard_errors,
        out=np.full_like(beta, np.nan),
        where=standard_errors > 0,
    )
    p_values = 2.0 * stats.norm.sf(np.abs(t_values))
    centered = y_values - y_values.mean()
    denominator = centered @ centered
    r_squared = np.nan if denominator == 0 else 1.0 - (residuals @ residuals) / denominator
    return OLSResult(
        equation=equation,
        symbol=str(symbol),
        params=pd.Series(beta, index=names, name="coefficient"),
        covariance=pd.DataFrame(covariance, index=names, columns=names),
        standard_errors=pd.Series(standard_errors, index=names),
        t_values=pd.Series(t_values, index=names),
        p_values=pd.Series(p_values, index=names),
        fitted_values=pd.Series(fitted, index=y.index),
        residuals=pd.Series(residuals, index=y.index),
        nobs=len(X),
        r_squared=float(r_squared),
        hac_bandwidth=bandwidth,
    )


def estimate_by_stock(
    variables: pd.DataFrame,
    equation: str,
    var_lags: int = 5,
    hac_bandwidth: int = 5,
) -> dict[str, OLSResult]:
    """Estimate one paper equation separately for every stock."""
    results: dict[str, OLSResult] = {}
    for symbol, stock in variables.groupby("symbol", sort=False):
        X, y = build_equation_matrix(stock, equation, var_lags)
        results[str(symbol)] = fit_ols_hac(
            X, y, hac_bandwidth, equation=equation, symbol=str(symbol)
        )
    return results


def save_coefficient_tables(results: dict[str, OLSResult], directory: str) -> None:
    from pathlib import Path

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    for symbol, result in results.items():
        table = result.coefficient_table().reset_index(names="term")
        table.insert(0, "symbol", symbol)
        table.to_csv(target / f"{symbol}_{result.equation}.csv", index=False)
