"""Sampling-clock diagnostics for transaction, calendar, and volume time."""

from __future__ import annotations

import numpy as np
import pandas as pd


GROUP_COLUMNS = ["symbol", "date", "session"]


def _summarize_returns(
    frame: pd.DataFrame, scheme: str, parameter: str
) -> pd.DataFrame:
    rows = []
    for symbol, stock in frame.groupby("symbol", sort=False):
        returns = stock["sample_return"].dropna()
        nonzero = returns[returns.ne(0)]
        intervals = (
            stock.groupby(["date", "session"], sort=False)["sample_timestamp"]
            .diff()
            .dt.total_seconds()
            .dropna()
        )
        rows.append(
            {
                "scheme": scheme,
                "parameter": parameter,
                "symbol": symbol,
                "observations": len(stock),
                "return_observations": len(returns),
                "zero_returns": int(returns.eq(0).sum()),
                "zero_return_rate": float(returns.eq(0).mean()),
                "nonzero_return_std": float(nonzero.std(ddof=1)),
                "mean_interval_seconds": float(intervals.mean()),
                "median_interval_seconds": float(intervals.median()),
            }
        )
    return pd.DataFrame(rows)


def transaction_diagnostics(variables: pd.DataFrame) -> pd.DataFrame:
    sampled = variables[
        ["symbol", "date", "session", "timestamp", "return"]
    ].rename(columns={"timestamp": "sample_timestamp", "return": "sample_return"})
    return _summarize_returns(sampled, "transaction", "each_trade")


def calendar_bar_diagnostics(variables: pd.DataFrame, frequency: str) -> pd.DataFrame:
    """Diagnose regular bars using last post-trade snapshots and forward fill.

    This is intentionally labelled an approximation: order-only book changes
    between trades are unavailable in the post-trade snapshot table.
    """
    pieces = []
    columns = ["symbol", "date", "session", "timestamp", "log_midquote"]
    ordered = variables[columns].sort_values([*GROUP_COLUMNS, "timestamp"])
    for keys, group in ordered.groupby(GROUP_COLUMNS, sort=False):
        prices = (
            group.set_index("timestamp")["log_midquote"]
            .resample(frequency, label="right", closed="right")
            .last()
            .ffill()
            .dropna()
        )
        piece = pd.DataFrame(
            {
                "symbol": keys[0],
                "date": keys[1],
                "session": keys[2],
                "sample_timestamp": prices.index,
                "sample_return": prices.diff().to_numpy(),
            }
        )
        pieces.append(piece)
    sampled = pd.concat(pieces, ignore_index=True)
    return _summarize_returns(sampled, "calendar_last_trade_approximation", frequency)


def volume_bar_diagnostics(variables: pd.DataFrame, threshold: int) -> pd.DataFrame:
    """Build non-splitting volume bars and retain each completed bar's last quote."""
    if threshold <= 0:
        raise ValueError("Volume-bar threshold must be positive")
    required = {"trade_quantity", "log_midquote", *GROUP_COLUMNS}
    missing = sorted(required - set(variables.columns))
    if missing:
        raise ValueError(f"Volume bars require columns: {missing}")
    pieces = []
    ordered = variables.sort_values([*GROUP_COLUMNS, "timestamp", "trade_seq"])
    for keys, group in ordered.groupby(GROUP_COLUMNS, sort=False):
        quantity = group["trade_quantity"].to_numpy(dtype=np.int64)
        cumulative_before = np.cumsum(quantity) - quantity
        bucket = cumulative_before // threshold
        last = group.assign(_volume_bucket=bucket).groupby(
            "_volume_bucket", sort=False
        ).tail(1)
        piece = pd.DataFrame(
            {
                "symbol": keys[0],
                "date": keys[1],
                "session": keys[2],
                "sample_timestamp": last["timestamp"].to_numpy(),
                "log_midquote": last["log_midquote"].to_numpy(),
            }
        )
        piece["sample_return"] = piece["log_midquote"].diff()
        pieces.append(piece.drop(columns="log_midquote"))
    sampled = pd.concat(pieces, ignore_index=True)
    return _summarize_returns(sampled, "volume_bar", str(threshold))


def compare_sampling_clocks(
    variables: pd.DataFrame,
    calendar_frequencies: tuple[str, ...] = ("100ms", "1s", "3s"),
    volume_thresholds: tuple[int, ...] = (5_000, 10_000, 20_000),
) -> pd.DataFrame:
    results = [transaction_diagnostics(variables)]
    results.extend(calendar_bar_diagnostics(variables, x) for x in calendar_frequencies)
    results.extend(volume_bar_diagnostics(variables, x) for x in volume_thresholds)
    return pd.concat(results, ignore_index=True)
