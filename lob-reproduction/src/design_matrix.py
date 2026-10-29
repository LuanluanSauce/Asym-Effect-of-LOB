"""Time-safe equation (5) and one-step-ahead forecast matrices."""

from __future__ import annotations
from dataclasses import dataclass
import pandas as pd
from .variables import SLOPE_VARIABLES

GROUP_COLUMNS = ["symbol", "date"]
ORDER_COLUMNS = ["symbol", "date", "timestamp", "trade_seq"]
STATE_VARIABLES = ["return", "trade_direction", *SLOPE_VARIABLES]

@dataclass(frozen=True)
class EquationSpec:
    target: str
    feature_lags: dict[str, tuple[int, ...]]

def equation_spec(equation: str, lags: int = 5) -> EquationSpec:
    lagged = tuple(range(1, lags + 1))
    if equation == "return":
        return EquationSpec(
            "return",
            {"return": lagged, "trade_direction": tuple(range(0, lags + 1)),
             **{name: lagged for name in SLOPE_VARIABLES}},
        )
    if equation == "trade_direction":
        return EquationSpec(
            "trade_direction", {name: lagged for name in STATE_VARIABLES}
        )
    if equation in SLOPE_VARIABLES:
        return EquationSpec(
            equation,
            {"return": lagged, "trade_direction": tuple(range(0, lags + 1)),
             **{name: lagged for name in SLOPE_VARIABLES}},
        )
    raise ValueError(f"Unknown equation: {equation}")


def _ordered(variables: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(ORDER_COLUMNS + STATE_VARIABLES) - set(variables.columns))
    if missing:
        raise ValueError(f"Missing variables for design matrix: {missing}")
    return variables.sort_values(ORDER_COLUMNS, kind="mergesort").reset_index(drop=True)


def _group_columns(data: pd.DataFrame) -> list[str]:
    return GROUP_COLUMNS + (["session"] if "session" in data.columns else [])


def build_equation_matrix(
    variables: pd.DataFrame, equation: str, lags: int = 5
) -> tuple[pd.DataFrame, pd.Series]:
    """Build one equation of (5), including x_t only where the paper does."""
    data = _ordered(variables)
    spec = equation_spec(equation, lags)
    grouped = data.groupby(_group_columns(data), sort=False)
    features: dict[str, pd.Series] = {}
    for variable, lag_values in spec.feature_lags.items():
        for lag in lag_values:
            features[f"{variable}_lag{lag}"] = (
                data[variable] if lag == 0 else grouped[variable].shift(lag)
            )
    X = pd.DataFrame(features, index=data.index)
    y = data[spec.target].rename(spec.target)
    keep = X.notna().all(axis=1) & y.notna()
    if "book_valid" in data:
        keep &= data["book_valid"]
    index = pd.MultiIndex.from_frame(
        data.loc[keep, ["symbol", "date", "trade_seq"]],
        names=["symbol", "date", "trade_seq"],
    )
    X = X.loc[keep].copy()
    y = y.loc[keep].copy()
    X.index = index
    y.index = index
    return X, y


def build_forecast_matrix(
    variables: pd.DataFrame, lags: int = 5, require_target: bool = True
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Align information after trade t with the target return at trade t+1.

    Feature suffixes refer to their lag in the *target equation*: `lag1` is the
    value observed at signal time t. There is intentionally no x_(t+1).
    """
    data = _ordered(variables)
    grouped = data.groupby(_group_columns(data), sort=False)
    features: dict[str, pd.Series] = {}
    for variable in STATE_VARIABLES:
        for target_lag in range(1, lags + 1):
            information_age = target_lag - 1
            features[f"{variable}_lag{target_lag}"] = (
                data[variable]
                if information_age == 0
                else grouped[variable].shift(information_age)
            )
    X = pd.DataFrame(features, index=data.index)
    y = grouped["return"].shift(-1).rename("return_lead1")
    keep = X.notna().all(axis=1)
    if require_target:
        keep &= y.notna()
    meta_columns = ORDER_COLUMNS + (["session"] if "session" in data.columns else [])
    meta = data.loc[keep, meta_columns].reset_index(drop=True)
    return X.loc[keep].reset_index(drop=True), y.loc[keep].reset_index(drop=True), meta
