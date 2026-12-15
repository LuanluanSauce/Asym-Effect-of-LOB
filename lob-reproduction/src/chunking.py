"""Read one complete stock/day at a time and persist compact feature chunks."""

from __future__ import annotations

from pathlib import Path
from collections.abc import Iterator

import pandas as pd
import pyarrow.parquet as pq

from .data_processing import ID_COLUMNS
from .variables import SLOPE_VARIABLES


FEATURE_COLUMNS = [
    *ID_COLUMNS, "session", "trade_price", "trade_quantity",
    "book_valid", "invalid_reason", "midquote", "log_midquote", "return",
    *[f"slope_{s}_{lo}_{hi}" for s in ("ask", "bid") for lo, hi in ((1, 5), (5, 20))],
    *SLOPE_VARIABLES, "convexity_ask", "convexity_bid", "duration_ms",
    "same_direction_run_length", "same_direction_elapsed_ms",
    "bar_start", "bar_end", "bar_type", "bar_trade_count", "volume_overshoot",
    "source_trade_seq",
    "bid_price_1", "ask_price_1", "bid_qty_1", "ask_qty_1",
    "best_quote_valid", "bid_ask_spread", "relative_spread", "trade_amount",
]


def iter_symbol_days(path: str | Path) -> Iterator[tuple[str, str, pd.DataFrame]]:
    """Combine adjacent row-group fragments, never combine different stock/days.

    Input must be clustered by stock/day (the monthly extractor guarantees this).
    A repeated noncontiguous key is rejected rather than resetting returns twice.
    """
    parquet = pq.ParquetFile(path)
    pending_key = None
    fragments: list[pd.DataFrame] = []
    seen = set()
    for index in range(parquet.num_row_groups):
        frame = parquet.read_row_group(index).to_pandas()
        for key, group in frame.groupby(["symbol", "date"], sort=False):
            key = tuple(map(str, key))
            if key != pending_key:
                if pending_key is not None:
                    yield (*pending_key, pd.concat(fragments, ignore_index=True))
                    fragments.clear()
                    seen.add(pending_key)
                if key in seen:
                    raise ValueError(f"Noncontiguous stock/day in source: {key}")
                pending_key = key
            fragments.append(group.copy())
    if pending_key is not None:
        yield (*pending_key, pd.concat(fragments, ignore_index=True))


def save_feature_chunk(frame: pd.DataFrame, directory: Path) -> Path:
    symbol = str(frame["symbol"].iloc[0])
    date = str(frame["date"].iloc[0])
    target = directory / symbol / f"{date}.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".parquet.partial")
    frame[[c for c in FEATURE_COLUMNS if c in frame]].to_parquet(
        partial, index=False, compression="zstd", engine="pyarrow"
    )
    partial.replace(target)
    return target


def read_feature_chunk(path: str | Path) -> pd.DataFrame:
    return pq.ParquetFile(path).read().to_pandas()
