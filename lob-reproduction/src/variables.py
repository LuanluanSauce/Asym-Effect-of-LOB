"""Equation (1)/(2) slopes, midquote returns, and LOB convexity."""

from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd

from .data_processing import prepare_snapshots


SLOPE_VARIABLES = [
    "log_slope_ask_1_5",
    "log_slope_ask_5_20",
    "log_abs_slope_bid_1_5",
    "log_abs_slope_bid_5_20",
]


def _slope(df: pd.DataFrame, side: str, lower: int, upper: int) -> pd.Series:
    quantity_columns = [f"{side}_qty_{i}" for i in range(lower + 1, upper + 1)]
    denominator = df[quantity_columns].sum(axis=1, min_count=len(quantity_columns))
    return (df[f"{side}_price_{upper}"] - df[f"{side}_price_{lower}"]) / denominator


def _row_validation(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    reasons: list[list[str]] = [[] for _ in range(len(df))]
    for side in ("bid", "ask"):
        price_cols = [f"{side}_price_{i}" for i in range(1, 21)]
        qty_cols = [f"{side}_qty_{i}" for i in range(1, 21)]
        prices = df[price_cols].to_numpy(dtype=float)
        quantities = df[qty_cols].to_numpy(dtype=float)
        bad_price = (~np.isfinite(prices) | (prices <= 0)).any(axis=1)
        bad_qty = (~np.isfinite(quantities) | (quantities <= 0)).any(axis=1)
        monotonic = np.diff(prices, axis=1)
        bad_order = (monotonic <= 0).any(axis=1) if side == "ask" else (monotonic >= 0).any(axis=1)
        for i in np.flatnonzero(bad_price):
            reasons[i].append(f"invalid_{side}_price")
        for i in np.flatnonzero(bad_qty):
            reasons[i].append(f"invalid_{side}_quantity")
        for i in np.flatnonzero(bad_order):
            reasons[i].append(f"nonmonotonic_{side}_prices")
    crossed = df["ask_price_1"].to_numpy() <= df["bid_price_1"].to_numpy()
    for i in np.flatnonzero(crossed):
        reasons[i].append("crossed_or_locked_book")
    text = pd.Series([";".join(dict.fromkeys(x)) for x in reasons], index=df.index)
    return text.eq(""), text


def validate_slope_levels(levels: tuple[int, int], name: str = "levels") -> tuple[int, int]:
    """Reject malformed, fractional or out-of-book endpoints before computation."""
    if not isinstance(levels, (tuple, list)) or len(levels) != 2:
        raise ValueError(f"{name} must contain two integer levels with 1 <= lo < hi <= 20")
    lo, hi = levels
    if (any(isinstance(value, bool) or not isinstance(value, Integral) for value in levels)
            or not 1 <= lo < hi <= 20):
        raise ValueError(f"{name} must contain two integer levels with 1 <= lo < hi <= 20")
    return int(lo), int(hi)


def compute_variables(
    snapshots: pd.DataFrame,
    x_kind: str = "sign",
    low_levels: tuple[int, int] = (1, 5),
    high_levels: tuple[int, int] = (5, 20),
) -> pd.DataFrame:
    """Compute paper variables while retaining an explicit invalid-row audit.

    Invalid books remain in the output with `book_valid=False`, an
    `invalid_reason`, and NaN derived book variables. Returns and lags are never
    constructed across symbol/day boundaries. Canonical slope column names
    identify the low/high model slots, even for alternative level definitions;
    run metadata must therefore accompany any non-default experiment.
    """
    low_levels = validate_slope_levels(low_levels, "low_levels")
    high_levels = validate_slope_levels(high_levels, "high_levels")
    out = prepare_snapshots(snapshots, x_kind=x_kind)
    valid, reason = _row_validation(out)
    out["book_valid"] = valid
    out["invalid_reason"] = reason

    # Best quotes remain usable when only distant depth is missing. Do not
    # change the historical full-book mask used for midquote returns below.
    quotes = out[["bid_price_1", "ask_price_1", "bid_qty_1", "ask_qty_1"]].to_numpy(dtype=float)
    out["best_quote_valid"] = (
        np.isfinite(quotes).all(axis=1) & (quotes > 0).all(axis=1)
        & out["ask_price_1"].gt(out["bid_price_1"]).to_numpy()
    )
    out["bid_ask_spread"] = (
        out["ask_price_1"] - out["bid_price_1"]
    ).where(out["best_quote_valid"])
    quote_mid = (out["ask_price_1"] + out["bid_price_1"]) / 2.0
    out["relative_spread"] = out["bid_ask_spread"] / quote_mid.where(out["best_quote_valid"])
    if {"trade_price", "trade_quantity"}.issubset(out.columns):
        out["trade_amount"] = (
            pd.to_numeric(out["trade_price"], errors="coerce")
            * pd.to_numeric(out["trade_quantity"], errors="coerce")
        )

    out["midquote"] = (out["ask_price_1"] + out["bid_price_1"]) / 2.0
    out.loc[~valid, "midquote"] = np.nan
    out["log_midquote"] = np.log(out["midquote"])
    group_columns = ["symbol", "date"] + (["session"] if "session" in out else [])
    out["return"] = out.groupby(group_columns, sort=False)[
        "log_midquote"
    ].diff()

    # Causal diagnostics only: retain every trade, including timestamp ties.
    grouped = out.groupby(group_columns, sort=False)
    out["duration_ms"] = grouped["timestamp"].diff().dt.total_seconds() * 1000.0
    flow_sign = np.sign(out["trade_direction"])
    previous_sign = flow_sign.groupby([out[c] for c in group_columns], sort=False).shift()
    changed = flow_sign.ne(previous_sign)
    run_id = changed.cumsum()
    runs = out.groupby(run_id, sort=False)
    out["same_direction_run_length"] = runs.cumcount() + 1
    out["same_direction_elapsed_ms"] = (
        out["timestamp"] - runs["timestamp"].transform("first")
    ).dt.total_seconds() * 1000.0

    raw_names = {}
    for side in ("ask", "bid"):
        for (lower, upper), slot in zip((low_levels, high_levels), ((1, 5), (5, 20))):
            # Preserve the four historical raw/log column slots downstream.
            name = f"slope_{side}_{slot[0]}_{slot[1]}"
            out[name] = _slope(out, side, lower, upper)
            raw_names[(side, *slot)] = name
            expected = out[name] > 0 if side == "ask" else out[name] < 0
            invalid = ~np.isfinite(out[name]) | ~expected
            out.loc[invalid, "book_valid"] = False
            out.loc[invalid & out["invalid_reason"].eq(""), "invalid_reason"] = (
                f"invalid_{name}"
            )

    derived = raw_names.values()
    out.loc[~out["book_valid"], list(derived)] = np.nan
    out["log_slope_ask_1_5"] = np.log(out["slope_ask_1_5"])
    out["log_slope_ask_5_20"] = np.log(out["slope_ask_5_20"])
    out["log_abs_slope_bid_1_5"] = np.log(out["slope_bid_1_5"].abs())
    out["log_abs_slope_bid_5_20"] = np.log(out["slope_bid_5_20"].abs())
    out["convexity_ask"] = out["slope_ask_5_20"] / out["slope_ask_1_5"] - 1
    out["convexity_bid"] = (
        out["slope_bid_5_20"].abs() / out["slope_bid_1_5"].abs() - 1
    )
    return out
