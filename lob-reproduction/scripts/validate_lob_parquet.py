"""Validate a rebuilt post-trade 20-level LOB Parquet row group by row group."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def validate_row_group(frame: pd.DataFrame, row_group: int) -> dict[str, object]:
    timestamps = pd.to_datetime(frame["timestamp"], errors="coerce")
    seconds = (
        timestamps.dt.hour * 3600
        + timestamps.dt.minute * 60
        + timestamps.dt.second
        + timestamps.dt.microsecond / 1_000_000
    )
    in_session = seconds.between(9.5 * 3600, 11.5 * 3600, inclusive="left") | (
        seconds.between(13 * 3600, (14 * 3600 + 57 * 60), inclusive="left")
    )
    bid_prices = frame[[f"bid_price_{i}" for i in range(1, 21)]].to_numpy(float)
    ask_prices = frame[[f"ask_price_{i}" for i in range(1, 21)]].to_numpy(float)
    bid_qty = frame[[f"bid_qty_{i}" for i in range(1, 21)]].to_numpy(float)
    ask_qty = frame[[f"ask_qty_{i}" for i in range(1, 21)]].to_numpy(float)
    all_book = np.column_stack([bid_prices, ask_prices, bid_qty, ask_qty])
    missing_depth = ~np.isfinite(all_book).all(axis=1)
    price_values = np.column_stack([bid_prices, ask_prices])
    invalid_prices = ((price_values <= 0) & np.isfinite(price_values)).any(axis=1)
    quantity_values = np.column_stack([bid_qty, ask_qty])
    invalid_quantities = ((quantity_values <= 0) & np.isfinite(quantity_values)).any(axis=1)
    nonmonotonic = (np.diff(bid_prices, axis=1) >= 0).any(axis=1) | (
        np.diff(ask_prices, axis=1) <= 0
    ).any(axis=1)
    crossed = bid_prices[:, 0] >= ask_prices[:, 0]
    sequence = frame["trade_seq"].to_numpy(dtype=np.int64)
    sequence_errors = int(sequence[0] != 1) + int(np.count_nonzero(np.diff(sequence) != 1))
    symbols = frame["symbol"].dropna().unique()
    dates = frame["date"].dropna().astype(str).unique()
    return {
        "row_group": row_group,
        "symbol": symbols[0] if len(symbols) == 1 else "|".join(map(str, symbols)),
        "date": dates[0] if len(dates) == 1 else "|".join(map(str, dates)),
        "rows": len(frame),
        "symbol_count": len(symbols),
        "date_count": len(dates),
        "first_timestamp": timestamps.min(),
        "last_timestamp": timestamps.max(),
        "invalid_timestamps": int(timestamps.isna().sum()),
        "outside_continuous_session": int((~in_session).sum()),
        "sequence_errors": sequence_errors,
        "invalid_directions": int((~frame["trade_direction"].isin([-1, 1])).sum()),
        "missing_20_level_rows": int(missing_depth.sum()),
        "invalid_price_rows": int(invalid_prices.sum()),
        "invalid_quantity_rows": int(invalid_quantities.sum()),
        "nonmonotonic_price_rows": int(nonmonotonic.sum()),
        "crossed_or_locked_rows": int(crossed.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.input.with_name(args.input.stem + "_validation.csv")
    parquet = pq.ParquetFile(args.input)
    results = []
    for row_group in range(parquet.metadata.num_row_groups):
        frame = parquet.read_row_group(row_group).to_pandas()
        results.append(validate_row_group(frame, row_group))
    validation = pd.DataFrame(results)
    validation.to_csv(output, index=False)
    count_columns = [
        "rows",
        "invalid_timestamps",
        "outside_continuous_session",
        "sequence_errors",
        "invalid_directions",
        "missing_20_level_rows",
        "invalid_price_rows",
        "invalid_quantity_rows",
        "nonmonotonic_price_rows",
        "crossed_or_locked_rows",
    ]
    print(f"row_groups={len(validation)}, symbols={validation['symbol'].nunique()}, dates={validation['date'].nunique()}")
    print(validation[count_columns].sum().to_string())
    print(f"wrote validation report to {output}")


if __name__ == "__main__":
    main()
