"""Effects and Wald tests H1-H3 from the paper's return equation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .estimation import OLSResult
from .variables import SLOPE_VARIABLES


SIDE_PAIRS = {
    "ask": ("log_slope_ask_1_5", "log_slope_ask_5_20"),
    "bid": ("log_abs_slope_bid_1_5", "log_abs_slope_bid_5_20"),
}


def _restriction(result: OLSResult, rows: list[dict[str, float]]) -> dict[str, float]:
    names = list(result.params.index)
    R = np.zeros((len(rows), len(names)))
    for row_number, terms in enumerate(rows):
        for term, value in terms.items():
            if term not in names:
                raise ValueError(f"Coefficient absent from model: {term}")
            R[row_number, names.index(term)] = value
    estimate = R @ result.params.to_numpy()
    variance = R @ result.covariance.to_numpy() @ R.T
    statistic = float(estimate.T @ np.linalg.pinv(variance) @ estimate)
    degrees = int(np.linalg.matrix_rank(R))
    output = {
        "statistic": statistic,
        "df": degrees,
        "p_value": float(stats.chi2.sf(statistic, degrees)),
        "f_statistic": statistic / degrees,
        "df_denominator": result.nobs - len(names),
        "p_value_f": float(stats.f.sf(statistic / degrees, degrees, result.nobs - len(names))),
    }
    output["restriction_estimate"] = float(estimate[0]) if len(estimate) == 1 else np.nan
    return output


def _linear_effect(
    result: OLSResult, terms: dict[str, float]
) -> tuple[float, float, float]:
    names = list(result.params.index)
    weights = np.zeros(len(names))
    for term, value in terms.items():
        weights[names.index(term)] = value
    estimate = float(weights @ result.params.to_numpy())
    variance = float(weights @ result.covariance.to_numpy() @ weights)
    standard_error = float(np.sqrt(max(variance, 0.0)))
    z_value = np.nan if standard_error == 0 else estimate / standard_error
    p_value = float(2.0 * stats.norm.sf(abs(z_value)))
    return estimate, standard_error, p_value


def effect_table(result: OLSResult, lags: int = 5) -> pd.DataFrame:
    """Immediate (lag 1) and raw cumulative (sum of lags) effects."""
    rows = []
    for variable in SLOPE_VARIABLES:
        immediate, immediate_se, immediate_p = _linear_effect(
            result, {f"{variable}_lag1": 1.0}
        )
        cumulative, cumulative_se, cumulative_p = _linear_effect(
            result,
            {f"{variable}_lag{lag}": 1.0 for lag in range(1, lags + 1)},
        )
        rows.append(
            {
                "symbol": result.symbol,
                "slope": variable,
                "immediate_effect": immediate,
                "immediate_std_error": immediate_se,
                "immediate_p_value": immediate_p,
                "cumulative_effect": cumulative,
                "cumulative_std_error": cumulative_se,
                "cumulative_p_value": cumulative_p,
                "immediate_minus_cumulative": immediate - cumulative,
            }
        )
    return pd.DataFrame(rows)


def test_hypotheses(result: OLSResult, lags: int = 5) -> pd.DataFrame:
    """Run H1 (one restriction), H2 (five joint restrictions), and H3.

    H3's restriction beta_1 = sum(beta_1..beta_5) is algebraically
    equivalent to sum(beta_2..beta_5) = 0.
    """
    output = []
    for side, (low, high) in SIDE_PAIRS.items():
        h1 = _restriction(
            result, [{f"{low}_lag1": 1.0, f"{high}_lag1": -1.0}]
        )
        output.append({"symbol": result.symbol, "hypothesis": "H1", "side": side,
                       "slope": "low_vs_high", **h1})
        h2_rows = [
            {f"{low}_lag{lag}": 1.0, f"{high}_lag{lag}": -1.0}
            for lag in range(1, lags + 1)
        ]
        h2 = _restriction(result, h2_rows)
        output.append({"symbol": result.symbol, "hypothesis": "H2", "side": side,
                       "slope": "low_vs_high", **h2})
        for label, variable in (("low", low), ("high", high)):
            # beta_1 - sum(beta_1..beta_L) = -sum(beta_2..beta_L).
            # The sign therefore matches the paper's "immediate minus cumulative" table.
            h3_terms = {f"{variable}_lag{lag}": -1.0 for lag in range(2, lags + 1)}
            h3 = _restriction(result, [h3_terms])
            output.append({"symbol": result.symbol, "hypothesis": "H3", "side": side,
                           "slope": label, **h3})
    return pd.DataFrame(output)


def bonferroni_min_p(p_values: pd.Series) -> float:
    clean = p_values.dropna()
    return np.nan if clean.empty else float(min(1.0, clean.min() * len(clean)))


def summarize_effects(effects: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Paper Table 2-style cross-stock summaries for both effect definitions."""
    rows = []
    for slope, group in effects.groupby("slope", sort=False):
        for kind in ("immediate", "cumulative"):
            values = group[f"{kind}_effect"]
            p_values = group[f"{kind}_p_value"]
            significant = p_values < alpha
            rows.append(
                {
                    "slope": slope,
                    "effect": kind,
                    "stocks": len(group),
                    "mean": values.mean(),
                    "median": values.median(),
                    "std": values.std(ddof=1),
                    "positive": int((values > 0).sum()),
                    "negative": int((values < 0).sum()),
                    "significantly_positive": int(((values > 0) & significant).sum()),
                    "significantly_negative": int(((values < 0) & significant).sum()),
                    "bonferroni_min_p": bonferroni_min_p(p_values),
                }
            )
    return pd.DataFrame(rows)


def summarize_hypothesis_tests(
    tests: pd.DataFrame, alpha: float = 0.05
) -> pd.DataFrame:
    """Cross-stock rejection and test-statistic summaries for H1-H3."""
    rows = []
    keys = ["hypothesis", "side", "slope"]
    for labels, group in tests.groupby(keys, sort=False, dropna=False):
        estimates = group["restriction_estimate"].dropna()
        rows.append(
            {
                **dict(zip(keys, labels)),
                "stocks": len(group),
                "mean_statistic": group["statistic"].mean(),
                "median_statistic": group["statistic"].median(),
                "std_statistic": group["statistic"].std(ddof=1),
                "rejected_at_5pct": int((group["p_value"] < alpha).sum()),
                "rejection_rate": float((group["p_value"] < alpha).mean()),
                "positive_restriction": int((estimates > 0).sum()),
                "negative_restriction": int((estimates < 0).sum()),
                "bonferroni_min_p": bonferroni_min_p(group["p_value"]),
            }
        )
    return pd.DataFrame(rows)
