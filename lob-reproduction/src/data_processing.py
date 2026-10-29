"""Input-contract validation and loading for post-trade LOB snapshots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ID_COLUMNS = ["symbol", "date", "timestamp", "trade_seq", "trade_direction"]


def book_columns(levels: int = 20) -> list[str]:
    return [
        f"{side}_{field}_{level}"
        for side in ("bid", "ask")
        for field in ("price", "qty")
        for level in range(1, levels + 1)
    ]


def required_columns(levels: int = 20) -> list[str]:
    return ID_COLUMNS + book_columns(levels)


def validate_snapshot_schema(
    df: pd.DataFrame, levels: int = 20, x_kind: str = "sign"
) -> None:
    """Fail fast on structural errors; row-level book errors are handled later."""
    missing = sorted(set(required_columns(levels)) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df[ID_COLUMNS].isna().any().any():
        bad = df[ID_COLUMNS].columns[df[ID_COLUMNS].isna().any()].tolist()
        raise ValueError(f"Identifier columns contain missing values: {bad}")
    numeric_x = pd.to_numeric(df["trade_direction"], errors="coerce")
    if not np.isfinite(numeric_x.to_numpy(dtype=float)).all():
        raise ValueError("trade_direction/x must contain finite numeric values")
    if x_kind not in {"sign", "signed_volume"}:
        raise ValueError(f"Unknown x_kind: {x_kind}")
    if x_kind == "sign" and not set(numeric_x) <= {-1, 1}:
        raise ValueError("trade_direction must contain only -1 or +1")
    if x_kind == "signed_volume" and (numeric_x != np.floor(numeric_x)).any():
        raise ValueError("Signed share volume must be integer-valued")
    duplicated = df.duplicated(["symbol", "date", "trade_seq"])
    if duplicated.any():
        raise ValueError("trade_seq must be unique within each symbol/date")


def prepare_snapshots(
    df: pd.DataFrame, levels: int = 20, x_kind: str = "sign"
) -> pd.DataFrame:
    """Validate and deterministically order post-trade snapshots.

    `trade_seq` is the tie-breaker for equal timestamps. Rows are never ordered
    by timestamp alone.
    """
    validate_snapshot_schema(df, levels, x_kind)
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.date.astype(str)
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    for col in book_columns(levels):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["trade_seq"] = pd.to_numeric(out["trade_seq"], errors="raise").astype(int)
    out["trade_direction"] = pd.to_numeric(
        out["trade_direction"], errors="raise"
    ).astype(int)
    out = out.sort_values(
        ["symbol", "date", "timestamp", "trade_seq"], kind="mergesort"
    ).reset_index(drop=True)
    seq_diff = out.groupby(["symbol", "date"], sort=False)["trade_seq"].diff()
    if (seq_diff.dropna() <= 0).any():
        raise ValueError(
            "trade_seq must increase in timestamp order within each symbol/date"
        )
    return out


def assign_trading_sessions(
    df: pd.DataFrame, sessions: list[dict[str, str]]
) -> pd.DataFrame:
    """Assign configured half-open trading sessions to each timestamp.

    Rows outside every interval are rejected so that an auction or lunch record
    cannot silently enter return or lag construction.
    """
    if not sessions:
        raise ValueError("At least one trading session must be configured")
    out = df.copy()
    timestamps = pd.to_datetime(out["timestamp"])
    seconds = (
        timestamps.dt.hour * 3600
        + timestamps.dt.minute * 60
        + timestamps.dt.second
        + timestamps.dt.microsecond / 1_000_000
    )
    labels = pd.Series(pd.NA, index=out.index, dtype="string")

    def parse_clock(value: str) -> float:
        parts = value.split(":")
        if len(parts) != 3:
            raise ValueError(f"Session clock must be HH:MM:SS: {value}")
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])

    for session in sessions:
        start = parse_clock(session["start"])
        end = parse_clock(session["end"])
        if end <= start:
            raise ValueError(f"Session end must follow start: {session}")
        mask = seconds.ge(start) & seconds.lt(end)
        if labels[mask].notna().any():
            raise ValueError("Configured trading sessions overlap")
        labels.loc[mask] = session["name"]
    if labels.isna().any():
        examples = timestamps[labels.isna()].head(3).astype(str).tolist()
        raise ValueError(f"Rows fall outside configured trading sessions: {examples}")
    out["session"] = labels.astype(str)
    return out


def load_snapshots(
    path: str | Path, levels: int = 20, x_kind: str = "sign"
) -> pd.DataFrame:
    """Load a wide snapshot CSV or Parquet file and apply the input contract."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    elif path.suffix.lower() in {".parquet", ".pq"}:
        frame = pd.read_parquet(path)
    else:
        raise ValueError("Only .csv and .parquet snapshot inputs are supported")
    return prepare_snapshots(frame, levels, x_kind=x_kind)


def assert_post_trade_snapshots(data_kind: str) -> None:
    """Prevent an event stream from being mistaken for an already rebuilt book."""
    if data_kind not in {"post_trade_snapshot", "bar_snapshot"}:
        raise NotImplementedError(
            "Raw event streams must be reconstructed using venue-specific event "
            "semantics before this pipeline; selecting 20 rows/columns is invalid."
        )
