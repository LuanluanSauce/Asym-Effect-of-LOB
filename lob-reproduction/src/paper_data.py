"""Caption-specific event queries and compact regular-clock features.

All as-of queries include every event at the queried exchange millisecond.
Trade-immediate snapshots remain distinct from these calendar-time snapshots.
"""

from __future__ import annotations

from collections import defaultdict
from bisect import bisect_left, insort
from pathlib import Path
import hashlib
import json
import math

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.extract_backtest_lob import (
    LiveOrder, PRICE_SCALE, SIDE_TO_DIRECTION, _apply_fill, _apply_order_event,
    _book_levels, load_merged_events,
)
from .event_sampling import SESSIONS_MS
from .variables import SLOPE_VARIABLES

HOUR_WINDOWS = [(34_200_000, 37_800_000), (37_800_000, 41_400_000),
                (46_800_000, 50_220_000), (50_220_000, 53_820_000)]
HOUR_LABELS = ["09:30-10:30", "10:30-11:30", "13:00-13:57", "13:57-14:57"]
RAW_SLOPES = [f"slope_{s}_{a}_{b}" for s in ("ask", "bid") for a, b in ((1, 5), (5, 20))]
BOOK_METRICS = ["best_midquote", "midquote", "book_spread", *RAW_SLOPES,
                *SLOPE_VARIABLES, "convexity_ask", "convexity_bid"]
DATA_VERSION = "paper-event-queries-v1"


class TrackedDepth(defaultdict):
    """Original quantity mapping plus a sorted key index and top-20 version.

    Venue event mutations are still performed by the original extraction engine.
    Updates outside the visible top 20 need not invalidate cached plot metrics.
    """
    def __init__(self, bid=False):
        super().__init__(int)
        self.prices = []
        self.bid = bid
        self.top_version = 0

    def _visible(self, price):
        if len(self.prices) <= 20:
            return True
        return price >= self.prices[-20] if self.bid else price <= self.prices[19]

    def __setitem__(self, price, quantity):
        old = self.get(price)
        if price not in self:
            insort(self.prices, price)
        if old != quantity and self._visible(price):
            self.top_version += 1
        super().__setitem__(price, quantity)

    def __delitem__(self, price):
        if self._visible(price):
            self.top_version += 1
        self.prices.pop(bisect_left(self.prices, price))
        super().__delitem__(price)

    def levels(self):
        keys = self.prices[-20:][::-1] if self.bid else self.prices[:20]
        return [(p / PRICE_SCALE, self[p]) for p in keys]


def milliseconds(values) -> np.ndarray:
    v = np.asarray(values, dtype=np.int64)
    return (v // 10_000_000 * 3_600_000 + v // 100_000 % 100 * 60_000
            + v // 1_000 % 100 * 1_000 + v % 1_000)


def clock_ms(timestamps) -> np.ndarray:
    t = pd.to_datetime(pd.Series(timestamps))
    return (t.dt.hour.to_numpy(dtype=np.int64) * 3_600_000
            + t.dt.minute.to_numpy(dtype=np.int64) * 60_000
            + t.dt.second.to_numpy(dtype=np.int64) * 1000
            + t.dt.microsecond.to_numpy(dtype=np.int64) // 1000)


def hour_bins(times) -> np.ndarray:
    t = np.asarray(times)
    bins = np.full(len(t), -1, dtype=np.int8)
    for i, (start, end) in enumerate(HOUR_WINDOWS):
        bins[(t >= start) & (t < end)] = i
    return bins


def session_codes(times) -> np.ndarray:
    t = np.asarray(times)
    result = np.full(len(t), -1, dtype=np.int8)
    for i, (_, start, end) in enumerate(SESSIONS_MS):
        result[(t >= start) & (t < end)] = i
    return result


def book_metrics(bids, asks) -> np.ndarray:
    """Scalar equivalent of variables.py, without materializing 80 wide columns."""
    out = np.full(len(BOOK_METRICS), np.nan)
    if not bids or not asks or not (0 < bids[0][0] < asks[0][0]):
        return out
    out[0] = (bids[0][0] + asks[0][0]) / 2
    if len(bids) != 20 or len(asks) != 20:
        return out
    if (any(p <= 0 or q <= 0 or not math.isfinite(p) or not math.isfinite(q) for p, q in bids + asks)
            or any(bids[i][0] <= bids[i+1][0] or asks[i][0] >= asks[i+1][0] for i in range(19))):
        return out
    slopes = [(asks[4][0] - asks[0][0]) / sum(q for _, q in asks[1:5]),
              (asks[19][0] - asks[4][0]) / sum(q for _, q in asks[5:20]),
              (bids[4][0] - bids[0][0]) / sum(q for _, q in bids[1:5]),
              (bids[19][0] - bids[4][0]) / sum(q for _, q in bids[5:20])]
    out[1] = out[0]
    out[2] = (sum(p*q for p, q in asks) / sum(q for _, q in asks)
              - sum(p*q for p, q in bids) / sum(q for _, q in bids))
    out[3:7] = slopes
    out[7:11] = [math.log(abs(s)) for s in slopes]
    out[11:] = [slopes[1] / slopes[0] - 1, slopes[3] / slopes[2] - 1]
    return out


def query_event_states(events: pd.DataFrame, query_times, example_times=()):
    """Replay original event ordering; query in compact arrays, never wide dicts.

    Queries at q are emitted before the first event strictly later than q,
    hence all messages tied at q have been applied. Repeated unchanged states
    are broadcast into the query array, including empty 100 ms intervals.
    """
    queries = np.asarray(query_times, dtype=np.int64)
    if len(queries) == 0 or np.any(np.diff(queries) <= 0):
        raise ValueError("Queries must be nonempty, unique and increasing")
    states = np.full((len(queries), len(BOOK_METRICS)), np.nan)
    live: dict[tuple[int, int], LiveOrder] = {}
    depth = {1: TrackedDepth(), 3: TrackedDepth(bid=True)}
    cursor = 0
    cached_version = None
    cached = None
    examples = {}
    wanted = set(map(int, example_times))
    missing_fills = missing_cancels = 0
    event_times = milliseconds(events.EventTime)

    def emit_before(boundary):
        nonlocal cursor, cached, cached_version
        if cursor == len(queries) or queries[cursor] >= boundary:
            return
        stop = int(np.searchsorted(queries, boundary, side="left"))
        version = (depth[3].top_version, depth[1].top_version)
        if version != cached_version:
            bids, asks = depth[3].levels(), depth[1].levels()
            cached = book_metrics(bids, asks)
            cached_version = version
        states[cursor:stop] = cached
        for t in wanted:
            if queries[cursor] <= t <= queries[stop - 1]:
                examples[t] = {"bids": depth[3].levels(), "asks": depth[1].levels()}
        cursor = stop

    previous_time = -1
    for t, event in zip(event_times, events.itertuples(index=False)):
        if t < previous_time:
            raise ValueError("Events must already follow the shared venue ordering")
        previous_time = t
        emit_before(t)
        channel = int(event.ChannelNo)
        if event.EventKind == "O":
            kind, number = str(event.OrdType), int(event.OrigOrderNo)
            missing_cancels += int(kind == "D" and (channel, number) not in live)
            _apply_order_event(kind, int(event.Side), channel, number,
                               int(event.Price), int(event.Quantity), live, depth)
        else:
            if str(event.ExecType) != "F":
                raise ValueError(f"Unexpected trade execution type: {event.ExecType}")
            missed = []
            for ref in (int(event.BidApplSeqNum), int(event.OfferApplSeqNum)):
                _apply_fill(live, depth, (channel, ref), int(event.Quantity), missed)
            missing_fills += len(missed)
    emit_before(int(queries[-1]) + 1)
    return states, examples, {"missing_fills": missing_fills, "missing_cancels": missing_cancels}


def regular_grid(step_ms: int):
    if not isinstance(step_ms, int) or step_ms <= 0:
        raise ValueError("time_step_ms must be a positive integer")
    starts, ends, sessions = [], [], []
    for code, (_, start, end) in enumerate(SESSIONS_MS):
        if (end - start) % step_ms:
            raise ValueError("Step must divide each session duration")
        right = np.arange(start + step_ms, end + 1, step_ms, dtype=np.int64)
        starts.append(right - step_ms)
        ends.append(right)
        sessions.append(np.full(len(right), code, dtype=np.int8))
    return np.concatenate(starts), np.concatenate(ends), np.concatenate(sessions)


def interval_flows(trade_times, quantities, directions, starts, ends):
    """All flows use [start,end), including trades exactly at the left edge."""
    t = np.asarray(trade_times)
    left, right = np.searchsorted(t, starts, side="left"), np.searchsorted(t, ends, side="left")
    qty = np.r_[0, np.cumsum(quantities, dtype=np.int64)]
    signed = np.r_[0, np.cumsum(np.asarray(quantities) * directions, dtype=np.int64)]
    return qty[right] - qty[left], signed[right] - signed[left], right - left


def compact_regular_features(symbol, date, starts, ends, sessions, states, quantities, signed, counts):
    frame = pd.DataFrame(states, columns=BOOK_METRICS)
    frame["symbol"], frame["date"] = symbol, date
    frame["timestamp"] = pd.Timestamp(date) + pd.to_timedelta(ends - 1, unit="ms")
    frame["session"] = np.asarray(["morning", "afternoon"])[sessions]
    frame["trade_seq"] = np.arange(1, len(frame) + 1, dtype=np.int64)
    frame["trade_direction"], frame["trade_quantity"] = signed, quantities
    frame["bar_trade_count"] = counts
    frame["bar_type"] = "time_100ms"
    frame["book_valid"] = np.isfinite(frame.midquote)
    frame["invalid_reason"] = np.where(frame.book_valid, "", "incomplete_or_invalid_20_levels")
    frame["log_midquote"] = np.log(frame.midquote)
    frame["return"] = frame.groupby("session", sort=False).log_midquote.diff()
    frame["duration_ms"] = frame.groupby("session", sort=False).timestamp.diff().dt.total_seconds() * 1000
    add_run_diagnostics(frame)
    return frame


def add_run_diagnostics(frame):
    sign = np.sign(frame.trade_direction)
    previous = sign.groupby(frame.session, sort=False).shift()
    runs = sign.ne(previous).cumsum()
    grouped = frame.groupby(runs, sort=False)
    frame["same_direction_run_length"] = grouped.cumcount() + 1
    frame["same_direction_elapsed_ms"] = (frame.timestamp - grouped.timestamp.transform("first")).dt.total_seconds() * 1000


def write_parquet_batches(frame: pd.DataFrame, target: Path, batch_rows=10_000):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".parquet.partial")
    table = pa.Table.from_pandas(frame, preserve_index=False)
    with pq.ParquetWriter(partial, table.schema, compression="zstd") as writer:
        for batch in table.to_batches(max_chunksize=batch_rows):
            writer.write_batch(batch)
    partial.replace(target)


def input_fingerprint(paths):
    payload = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    return hashlib.sha256(json.dumps([DATA_VERSION, payload]).encode()).hexdigest()


def build_event_day(order: Path, trade: Path, root: Path, destination: Path, feature_directory: Path):
    """One stock/day: pre/post 1 ms, RV anchors, exact example, 100 ms bars."""
    # Filename discovery is venue-specific; actual identifiers are checked below.
    datestr = trade.parent.name
    # Locate cache by the same symbol/date derived from the source naming scheme.
    cached = destination / datestr / (trade.stem + ".json")
    fingerprint = input_fingerprint([order, trade])
    if cached.exists():
        metadata = json.loads(cached.read_text(encoding="utf-8"))
        if metadata.get("fingerprint") == fingerprint and all((root / p).exists() for p in metadata["artifacts"]):
            return metadata
    events, norders, ntrades = load_merged_events(order, trade)
    if events.ActionDate.nunique() != 1 or events.IssueCode.nunique() != 1:
        raise ValueError("One symbol/day required")
    date = str(pd.Timestamp(str(int(events.ActionDate.iloc[0]))).date())
    symbol = f"SSE.STK.{int(events.IssueCode.iloc[0]):06d}"
    tframe = events.loc[events.EventKind.eq("T")].copy()
    trade_times = milliseconds(tframe.EventTime)
    mask = session_codes(trade_times) >= 0
    tframe = tframe.loc[mask]
    trade_times = trade_times[mask]
    quantities = tframe.Quantity.to_numpy(dtype=np.int64)
    directions = tframe.Side.map(SIDE_TO_DIRECTION).to_numpy(dtype=np.int64)
    trade_sessions = session_codes(trade_times)
    if (quantities <= 0).any() or not np.isin(directions, [-1, 1]).all():
        raise ValueError("Invalid trade flow")
    pre_times, post_times = trade_times - 1, trade_times + 1
    pre_ok = session_codes(pre_times) == trade_sessions
    post_ok = session_codes(post_times) == trade_sessions
    starts, ends, sessions = regular_grid(100)
    rv_times = [np.arange(start, end + 1, 300_000, dtype=np.int64) - 1 for _, start, end in SESSIONS_MS]
    example_times = [36_000_000, 39_600_000] if (symbol, date) == ("SSE.STK.600000", "2026-08-17") else []
    queries = np.unique(np.concatenate([pre_times[pre_ok], post_times[post_ok], ends - 1,
                                         *rv_times, np.asarray(example_times, dtype=np.int64)]))
    states, examples, audit = query_event_states(events, queries, example_times)
    del events

    def lookup(times):
        return states[np.searchsorted(queries, times)]

    pre = np.full((len(trade_times), len(BOOK_METRICS)), np.nan)
    post = np.full_like(pre, np.nan)
    pre[pre_ok], post[post_ok] = lookup(pre_times[pre_ok]), lookup(post_times[post_ok])
    trades = pd.DataFrame({
        "symbol": symbol, "date": date, "timestamp": pd.Timestamp(date) + pd.to_timedelta(trade_times, unit="ms"),
        "trade_seq": np.arange(1, len(trade_times) + 1), "hour_bin": hour_bins(trade_times),
        "trade_quantity": quantities, "trade_direction": directions,
        "trade_price": tframe.Price.to_numpy(dtype=float) / PRICE_SCALE,
        "pre_convexity_ask": pre[:, 11], "pre_convexity_bid": pre[:, 12],
        "post_book_spread": post[:, 2], "post_midquote": post[:, 1],
        "pre_book_valid": np.isfinite(pre[:, 1]), "post_book_valid": np.isfinite(post[:, 1]),
        "pre_query_in_session": pre_ok, "post_query_in_session": post_ok,
    })
    trade_path = destination / symbol / f"{date}_trades.parquet"
    write_parquet_batches(trades, trade_path)
    q, x, count = interval_flows(trade_times, quantities, directions, starts, ends)
    if int(q.sum()) != int(quantities.sum()) or int(x.sum()) != int((quantities * directions).sum()):
        raise AssertionError("100 ms flow conservation failed")
    regular = compact_regular_features(symbol, date, starts, ends, sessions, lookup(ends - 1), q, x, count)
    feature_path = feature_directory / symbol / f"{date}.parquet"
    write_parquet_batches(regular, feature_path)
    rv, rv_n = 0.0, 0
    rv_records = []
    for code, times in enumerate(rv_times):
        mid = lookup(times)[:, 0]
        returns = np.diff(np.log(mid))
        good = np.isfinite(returns)
        rv += float(np.square(returns[good]).sum())
        rv_n += int(good.sum())
        rv_records.extend({"session": code, "cutoff_ms": int(t), "midquote": float(m)} for t, m in zip(times, mid))
    rv_path = destination / symbol / f"{date}_rv_grid.csv"
    pd.DataFrame(rv_records).to_csv(rv_path, index=False)
    artifacts = [str(p.relative_to(root)) for p in (trade_path, feature_path, rv_path)]
    if examples:
        example_rows = []
        for t, snapshot in examples.items():
            for side, key in (("bid", "bids"), ("ask", "asks")):
                cum = 0
                for level, (price, quantity) in enumerate(snapshot[key], start=1):
                    cum += quantity
                    example_rows.append({"symbol": symbol, "date": date, "cutoff_ms": t, "side": side,
                                         "level": level, "price": price, "quantity": quantity, "cumulative_quantity": cum})
        ep = destination / "figure01_snapshots.csv"
        pd.DataFrame(example_rows).to_csv(ep, index=False)
        artifacts.append(str(ep.relative_to(root)))
    metadata = {"fingerprint": fingerprint, "data_version": DATA_VERSION, "symbol": symbol, "date": date,
                "path": str(feature_path.relative_to(root)), "rows": len(regular),
                "trade_path": str(trade_path.relative_to(root)), "artifacts": artifacts,
                "orders": norders, "trades": ntrades, "continuous_trades": len(trades),
                "continuous_volume": int(quantities.sum()), "continuous_signed_volume": int((quantities * directions).sum()),
                "pre_valid": int(trades.pre_book_valid.sum()), "post_valid": int(trades.post_book_valid.sum()),
                "time_valid_books": int(regular.book_valid.sum()), "time_zero_flow": int((count == 0).sum()),
                "time_best_quote_invalid": int(regular.best_midquote.isna().sum()),
                "rv": rv if rv_n else None, "rv_intervals": rv_n, "rv_minutes": 5 * rv_n,
                "time_step_ms": 100, "query_boundary": "all events at or before cutoff; bars [start,end) at end-1ms",
                **audit}
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata
