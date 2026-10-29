"""Rebuild post-trade 20-level LOB snapshots from order/trade event CSVs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


SIDE_TO_DIRECTION = {3: 1, 1: -1}
PRICE_SCALE = 10_000
MORNING_START = 93000000
MORNING_END = 113000000
AFTERNOON_START = 130000000
AFTERNOON_END = 145700000


@dataclass
class LiveOrder:
    side: int
    price: int
    quantity: int


def _event_time(value: int) -> int:
    return int(value)


def _timestamp(date: int, action_time: int) -> str:
    text = f"{int(action_time):09d}"
    return f"{int(date):08d} {text[:2]}:{text[2:4]}:{text[4:6]}.{text[6:]}000"


def _apply_fill(
    live: dict[tuple[int, int], LiveOrder],
    depth: dict[int, defaultdict[int, int]],
    order_key: tuple[int, int] | None,
    quantity: int,
    missing_fills: list[tuple[int, int]],
) -> bool:
    order = live.get(order_key) if order_key is not None else None
    if order is None:
        if order_key is not None:
            missing_fills.append(order_key)
        return False
    depth[order.side][order.price] -= min(quantity, order.quantity)
    if depth[order.side][order.price] <= 0:
        del depth[order.side][order.price]
    order.quantity -= quantity
    if order.quantity <= 0:
        del live[order_key]
    return True


def _apply_order_event(
    order_type: str,
    side: int,
    channel: int,
    original_order_number: int,
    price: int,
    event_quantity: int,
    live: dict[tuple[int, int], LiveOrder],
    depth: dict[int, defaultdict[int, int]],
) -> bool:
    """Apply only Add and Cancel events; Status messages never alter the book."""
    if order_type == "S":
        return False
    if order_type == "A":
        order_key = (channel, original_order_number)
        live[order_key] = LiveOrder(side, price, event_quantity)
        depth[side][price] += event_quantity
        return True
    if order_type == "D":
        order_key = (channel, original_order_number)
        order = live.get(order_key)
        if order is None:
            return False
        quantity = min(event_quantity, order.quantity)
        _apply_fill(live, depth, order_key, quantity, [])
        return True
    raise ValueError(f"Unsupported order type: {order_type}")


def _book_levels(depth: dict[int, defaultdict[int, int]], side: int) -> list[tuple[float, int]]:
    prices = sorted(depth[side], reverse=side == 3)[:20]
    return [(price / PRICE_SCALE, depth[side][price]) for price in prices]


def _is_continuous_trade(event_time: int) -> bool:
    return (
        MORNING_START <= event_time < MORNING_END
        or AFTERNOON_START <= event_time < AFTERNOON_END
    )


def load_merged_events(order_path: Path, trade_path: Path):
    """Shared ordering for post-trade and full-event sampled snapshots."""
    orders = pd.read_csv(order_path)
    trades = pd.read_csv(trade_path)
    orders["EventTime"] = orders["ActionTime"].map(_event_time)
    trades["EventTime"] = trades["ActionTime"].map(_event_time)
    orders["EventKind"] = "O"
    trades["EventKind"] = "T"
    orders["RowOrder"] = range(len(orders))
    trades["RowOrder"] = range(len(trades))
    events = pd.concat([orders, trades], ignore_index=True, sort=False)
    events["KindOrder"] = events["EventKind"].map({"T": 0, "O": 1})
    events = events.sort_values(
        ["EventTime", "ApplSeqNum", "KindOrder", "RowOrder"],
        kind="mergesort",
    )
    return events, len(orders), len(trades)


def rebuild_symbol(order_path: Path, trade_path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    events, order_count, trade_count = load_merged_events(order_path, trade_path)

    live: dict[tuple[int, int], LiveOrder] = {}
    depth: dict[int, defaultdict[int, int]] = {1: defaultdict(int), 3: defaultdict(int)}
    missing_fills: list[tuple[int, int]] = []
    missing_cancels = 0
    snapshots: list[dict[str, object]] = []
    continuous_trades = 0
    crossed_snapshots = 0
    for event in events.itertuples(index=False):
        if event.EventKind == "O":
            order_type = str(event.OrdType)
            channel = int(event.ChannelNo)
            original_order_number = int(event.OrigOrderNo)
            if order_type == "D":
                order_key = (channel, original_order_number)
                if order_key not in live:
                    missing_cancels += 1
            _apply_order_event(
                order_type=order_type,
                side=int(event.Side),
                channel=channel,
                original_order_number=original_order_number,
                price=int(event.Price),
                event_quantity=int(event.Quantity),
                live=live,
                depth=depth,
            )
            continue

        quantity = int(event.Quantity)
        channel = int(event.ChannelNo)
        for appl_seq_num in (int(event.BidApplSeqNum), int(event.OfferApplSeqNum)):
            order_key = (channel, appl_seq_num)
            _apply_fill(live, depth, order_key, quantity, missing_fills)
        if not _is_continuous_trade(int(event.EventTime)):
            continue
        continuous_trades += 1
        bids = _book_levels(depth, 3)
        asks = _book_levels(depth, 1)
        if bids and asks and bids[0][0] >= asks[0][0]:
            crossed_snapshots += 1
        row: dict[str, object] = {
            "symbol": f"SSE.STK.{int(event.IssueCode):06d}",
            "date": str(int(event.ActionDate)),
            "timestamp": _timestamp(event.ActionDate, event.ActionTime),
            "trade_seq": continuous_trades,
            "trade_direction": SIDE_TO_DIRECTION.get(int(event.Side)),
            "trade_price": int(event.Price) / PRICE_SCALE,
            "trade_quantity": quantity,
        }
        for level in range(1, 21):
            bid = bids[level - 1] if level <= len(bids) else (None, None)
            ask = asks[level - 1] if level <= len(asks) else (None, None)
            row[f"bid_price_{level}"], row[f"bid_qty_{level}"] = bid
            row[f"ask_price_{level}"], row[f"ask_qty_{level}"] = ask
        snapshots.append(row)

    stats = {
        "orders": order_count,
        "trades": trade_count,
        "continuous_trades": continuous_trades,
        "snapshots": len(snapshots),
        "crossed_snapshots": crossed_snapshots,
        "missing_fills": len(missing_fills),
        "missing_cancels": missing_cancels,
    }
    return pd.DataFrame(snapshots), stats


def _output_schema() -> pa.Schema:
    fields = [
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("date", pa.string(), nullable=False),
        pa.field("timestamp", pa.string(), nullable=False),
        pa.field("trade_seq", pa.int64(), nullable=False),
        pa.field("trade_direction", pa.int64(), nullable=False),
        pa.field("trade_price", pa.float64(), nullable=False),
        pa.field("trade_quantity", pa.int64(), nullable=False),
    ]
    for level in range(1, 21):
        fields.extend(
            [
                pa.field(f"bid_price_{level}", pa.float64()),
                pa.field(f"bid_qty_{level}", pa.int64()),
                pa.field(f"ask_price_{level}", pa.float64()),
                pa.field(f"ask_qty_{level}", pa.int64()),
            ]
        )
    return pa.schema(fields)


def discover_pairs(
    input_directory: Path,
) -> tuple[list[tuple[Path, Path]], pd.DataFrame]:
    """Recursively match Order/Trade files by relative date directory and name."""
    orders_directory = input_directory / "orders"
    trades_directory = input_directory / "trades"
    orders = {
        path.relative_to(orders_directory).as_posix(): path
        for path in orders_directory.rglob("*_order_*.csv")
    }
    trades = {
        path.relative_to(trades_directory).as_posix(): path
        for path in trades_directory.rglob("*_trade_*.csv")
    }
    pairs: list[tuple[Path, Path]] = []
    audit_rows: list[dict[str, str]] = []
    for trade_key in sorted(trades):
        order_key = trade_key.replace("_trade_", "_order_")
        order_path = orders.get(order_key)
        status = "paired" if order_path is not None else "missing_order"
        audit_rows.append(
            {"relative_trade": trade_key, "relative_order": order_key, "status": status}
        )
        if order_path is not None:
            pairs.append((order_path, trades[trade_key]))
    expected_trade_keys = {key.replace("_order_", "_trade_") for key in orders}
    for trade_key in sorted(expected_trade_keys - set(trades)):
        audit_rows.append(
            {
                "relative_trade": trade_key,
                "relative_order": trade_key.replace("_trade_", "_order_"),
                "status": "missing_trade",
            }
        )
    return pairs, pd.DataFrame(audit_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parents[2] / "backtest_data")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "raw" / "backtest_lob_20.parquet")
    parser.add_argument(
        "--pair-policy",
        choices=("strict", "intersection"),
        default="strict",
        help="strict rejects any unpaired input; intersection processes pairs and audits the rest",
    )
    args = parser.parse_args()
    pairs, audit = discover_pairs(args.input)
    audit_path = args.output.with_name(args.output.stem + "_input_audit.csv")
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(audit_path, index=False)
    unpaired = audit["status"].ne("paired").sum()
    if args.pair_policy == "strict" and unpaired:
        raise ValueError(
            f"Found {unpaired} unpaired input files; see {audit_path}. "
            "Use --pair-policy intersection only after reviewing the audit."
        )
    if not pairs:
        raise ValueError(f"No matched Order/Trade files found below {args.input}")

    all_stats: list[dict[str, int | str]] = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial_output = args.output.with_suffix(args.output.suffix + ".partial")
    if partial_output.exists():
        raise FileExistsError(
            f"Partial output already exists: {partial_output}. Review and remove it before retrying."
        )
    writer = pq.ParquetWriter(partial_output, _output_schema(), compression="zstd")
    total_snapshots = 0
    try:
        for number, (order_path, trade_path) in enumerate(pairs, start=1):
            frame, stats = rebuild_symbol(order_path, trade_path)
            table = pa.Table.from_pandas(
                frame, schema=_output_schema(), preserve_index=False, safe=True
            )
            writer.write_table(table)
            total_snapshots += len(frame)
            all_stats.append(
                {
                    "relative_file": trade_path.relative_to(args.input / "trades").as_posix(),
                    **stats,
                }
            )
            print(
                f"[{number}/{len(pairs)}] {trade_path.name}: "
                f"{len(frame):,} snapshots, crossed={stats['crossed_snapshots']}",
                flush=True,
            )
    finally:
        writer.close()
    partial_output.replace(args.output)
    summary = pd.DataFrame(all_stats)
    summary_path = args.output.with_name(args.output.stem + "_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"wrote {total_snapshots:,} snapshots to {args.output}")
    print(f"wrote validation summary to {summary_path}")
    print(f"wrote input pairing audit to {audit_path}")
    print(summary.sum(numeric_only=True).to_string())


if __name__ == "__main__":
    main()
