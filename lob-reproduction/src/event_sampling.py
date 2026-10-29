"""Full Order+Trade replay into fixed-time and threshold-volume LOB bars."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa

from scripts.extract_backtest_lob import (
    LiveOrder, PRICE_SCALE, SIDE_TO_DIRECTION, _apply_fill, _apply_order_event,
    _book_levels, load_merged_events, _output_schema,
)


# Half-open intervals: raw auction/lunch events update the book but no bar flow.
SESSIONS_MS = [("morning", 34_200_000, 41_400_000), ("afternoon", 46_800_000, 53_820_000)]


def action_time_ms(value: int) -> int:
    value = int(value)
    return (value // 10_000_000 * 3_600_000
            + value // 100_000 % 100 * 60_000
            + value // 1_000 % 100 * 1_000 + value % 1_000)


def session_at(milliseconds: int) -> str | None:
    for name, start, end in SESSIONS_MS:
        if start <= milliseconds < end:
            return name
    return None


@dataclass
class Flow:
    quantity: int = 0
    signed: int = 0
    trades: int = 0
    turnover: int = 0  # raw price integer times shares
    first_ms: int | None = None

    def add(self, quantity: int, sign: int, price: int, milliseconds: int) -> None:
        self.quantity += quantity
        self.signed += sign * quantity
        self.trades += 1
        self.turnover += price * quantity
        if self.first_ms is None:
            self.first_ms = milliseconds


def bar_schema() -> pa.Schema:
    fields = list(_output_schema())
    fields[5] = pa.field("trade_price", pa.float64(), nullable=True)
    return pa.schema(fields + [
        pa.field("session", pa.string(), nullable=False),
        pa.field("bar_start", pa.string(), nullable=False),
        pa.field("bar_end", pa.string(), nullable=False),
        pa.field("bar_type", pa.string(), nullable=False),
        pa.field("bar_trade_count", pa.int64(), nullable=False),
        pa.field("volume_overshoot", pa.int64(), nullable=False),
        pa.field("source_trade_seq", pa.int64(), nullable=False),
    ])


def replay_bars(
    order_path: Path, trade_path: Path, time_seconds: int = 3, volume_threshold: int = 20_000
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Replay once; emit two schemes with no interpolation or forward look.

    Time bars are [start,end). Their timestamp is end-1ms, the last observable
    exchange millisecond; all events at end are handled in the next interval.
    Volume bars do not split trades: close at the first trade reaching/exceeding
    the threshold, reset to zero, discard each session's incomplete tail.
    """
    if time_seconds <= 0 or volume_threshold <= 0:
        raise ValueError("Sampling thresholds must be positive")
    events, order_count, trade_count = load_merged_events(order_path, trade_path)
    dates = events["ActionDate"].unique()
    issues = events["IssueCode"].unique()
    if len(dates) != 1 or len(issues) != 1:
        raise ValueError("Replay requires one symbol and date per input pair")
    date = str(int(dates[0]))
    symbol = f"SSE.STK.{int(issues[0]):06d}"
    base = pd.Timestamp(date)

    def clock(milliseconds: int) -> str:
        return (base + pd.Timedelta(milliseconds=milliseconds)).strftime("%Y%m%d %H:%M:%S.%f")

    grid = []
    step = time_seconds * 1000
    for name, start, end in SESSIONS_MS:
        if (end - start) % step:
            raise ValueError("Time step must divide each session duration")
        grid.extend((name, right - step, right) for right in range(start + step, end + 1, step))

    live: dict[tuple[int, int], LiveOrder] = {}
    depth = {1: defaultdict(int), 3: defaultdict(int)}
    missing_fills = []
    frames = {"time_3s": [], "volume_20000": []}
    crossed = {key: 0 for key in frames}
    time_flow = Flow()
    volume_flow = {name: Flow() for name, _, _ in SESSIONS_MS}
    boundary_index = 0
    missing_cancels = continuous_trades = total_quantity = total_signed = 0

    def emit(scheme: str, name: str, start: int, end: int, flow: Flow, cutoff: int):
        bids, asks = _book_levels(depth, 3), _book_levels(depth, 1)
        crossed[scheme] += int(bool(bids and asks and bids[0][0] >= asks[0][0]))
        row = {
            "symbol": symbol, "date": date, "timestamp": clock(cutoff),
            "trade_seq": len(frames[scheme]) + 1, "trade_direction": flow.signed,
            "trade_price": flow.turnover / flow.quantity / PRICE_SCALE if flow.quantity else None,
            "trade_quantity": flow.quantity, "session": name,
            "bar_start": clock(start), "bar_end": clock(end), "bar_type": scheme,
            "bar_trade_count": flow.trades,
            "source_trade_seq": continuous_trades,
            "volume_overshoot": max(0, flow.quantity - volume_threshold) if scheme == "volume_20000" else 0,
        }
        for level in range(1, 21):
            bp, bq = bids[level - 1] if level <= len(bids) else (None, None)
            ap, aq = asks[level - 1] if level <= len(asks) else (None, None)
            row[f"bid_price_{level}"], row[f"bid_qty_{level}"] = bp, bq
            row[f"ask_price_{level}"], row[f"ask_qty_{level}"] = ap, aq
        frames[scheme].append(row)

    for event in events.itertuples(index=False):
        milliseconds = action_time_ms(event.EventTime)
        # Emit before applying any event at/after a boundary, including orders.
        while boundary_index < len(grid) and grid[boundary_index][2] <= milliseconds:
            name, start, end = grid[boundary_index]
            emit("time_3s", name, start, end, time_flow, end - 1)
            time_flow = Flow()
            boundary_index += 1
        channel = int(event.ChannelNo)
        if event.EventKind == "O":
            kind, number = str(event.OrdType), int(event.OrigOrderNo)
            if kind == "D" and (channel, number) not in live:
                missing_cancels += 1
            _apply_order_event(kind, int(event.Side), channel, number,
                               int(event.Price), int(event.Quantity), live, depth)
            continue
        if str(event.ExecType) != "F":
            raise ValueError(f"Unexpected trade ExecType: {event.ExecType}")
        quantity, price = int(event.Quantity), int(event.Price)
        for reference in (int(event.BidApplSeqNum), int(event.OfferApplSeqNum)):
            _apply_fill(live, depth, (channel, reference), quantity, missing_fills)
        name = session_at(milliseconds)
        if name is None:
            continue
        sign = SIDE_TO_DIRECTION.get(int(event.Side))
        if sign is None or quantity <= 0:
            raise ValueError("Invalid continuous trade direction/quantity")
        continuous_trades += 1
        total_quantity += quantity
        total_signed += sign * quantity
        time_flow.add(quantity, sign, price, milliseconds)
        flow = volume_flow[name]
        flow.add(quantity, sign, price, milliseconds)
        if flow.quantity >= volume_threshold:
            emit("volume_20000", name, flow.first_ms, milliseconds, flow, milliseconds)
            volume_flow[name] = Flow()

    while boundary_index < len(grid):
        name, start, end = grid[boundary_index]
        emit("time_3s", name, start, end, time_flow, end - 1)
        time_flow = Flow()
        boundary_index += 1
    result = {name: pd.DataFrame(rows) for name, rows in frames.items()}
    tails = {name: flow.quantity for name, flow in volume_flow.items()}
    tail_signed = sum(flow.signed for flow in volume_flow.values())
    if int(result["time_3s"]["trade_quantity"].sum()) != total_quantity:
        raise AssertionError("Time-bar volume not conserved")
    volume_closed = int(result["volume_20000"]["trade_quantity"].sum()) if len(result["volume_20000"]) else 0
    signed_closed = int(result["volume_20000"]["trade_direction"].sum()) if len(result["volume_20000"]) else 0
    if volume_closed + sum(tails.values()) != total_quantity:
        raise AssertionError("Volume-bar flow and tails not conserved")
    if int(result["time_3s"]["trade_direction"].sum()) != total_signed or signed_closed + tail_signed != total_signed:
        raise AssertionError("Signed flow not conserved")
    audit = {
        "symbol": symbol, "date": date, "orders": order_count, "trades": trade_count,
        "continuous_trades": continuous_trades, "continuous_volume": total_quantity,
        "continuous_signed_volume": total_signed, "missing_fills": len(missing_fills),
        "missing_cancels": missing_cancels, "time_bars": len(result["time_3s"]),
        "volume_bars": len(result["volume_20000"]),
        "time_crossed": crossed["time_3s"], "volume_crossed": crossed["volume_20000"],
        "morning_tail_volume": tails["morning"], "afternoon_tail_volume": tails["afternoon"],
        "tail_signed_volume": tail_signed,
    }
    return result, audit
