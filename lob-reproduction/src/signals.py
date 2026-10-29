"""Leakage-safe next-trade return forecasts and threshold signals."""

from __future__ import annotations
import numpy as np
import pandas as pd
from .design_matrix import build_forecast_matrix
from .estimation import fit_ols_hac


def returns_to_signals(predictions: pd.Series, threshold: float = 0.0) -> pd.Series:
    if threshold < 0:
        raise ValueError("Signal threshold must be nonnegative")
    values = np.select(
        [predictions.to_numpy() > threshold, predictions.to_numpy() < -threshold],
        [1, -1],
        default=0,
    )
    return pd.Series(values.astype(int), index=predictions.index, name="signal")


def fit_predict_signals(
    variables: pd.DataFrame,
    train_fraction: float = 0.7,
    threshold: float = 0.0,
    lags: int = 5,
    hac_bandwidth: int = 5,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Chronological, per-stock out-of-sample forecasts.

    The threshold is fixed by configuration. If a data-derived threshold is
    added later, it must be estimated on the training slice only.
    """
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must lie strictly between 0 and 1")
    all_signals = []
    models: dict[str, object] = {}
    for symbol, stock in variables.groupby("symbol", sort=False):
        X, y, meta = build_forecast_matrix(stock, lags=lags, require_target=True)
        split = int(len(X) * train_fraction)
        if split <= X.shape[1] + 1 or split >= len(X):
            raise ValueError(
                f"Not enough observations for chronological split for {symbol}: {len(X)}"
            )
        model = fit_ols_hac(
            X.iloc[:split], y.iloc[:split], hac_bandwidth,
            equation="forecast_return", symbol=str(symbol)
        )
        prediction = model.predict(X.iloc[split:]).reset_index(drop=True)
        result = meta.iloc[split:].reset_index(drop=True).copy()
        result["actual_return_t_plus_1"] = y.iloc[split:].reset_index(drop=True)
        result["predicted_return_t_plus_1"] = prediction
        result["signal"] = returns_to_signals(prediction, threshold)
        result["threshold"] = threshold
        result["sample"] = "out_of_sample"
        all_signals.append(result)
        models[str(symbol)] = model
    return pd.concat(all_signals, ignore_index=True), models
