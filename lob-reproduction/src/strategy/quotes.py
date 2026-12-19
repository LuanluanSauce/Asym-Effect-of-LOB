"""Day 6 L1 quotes: post-trade snapshots at 0 ms, event as-of at positive latency."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.extract_backtest_lob import (
    LiveOrder, PRICE_SCALE, _apply_fill, _apply_order_event, _is_continuous_trade,
    load_merged_events,
)
from src.event_sampling import action_time_ms, session_at
from src.paper_data import TrackedDepth

L1 = ('bid_price_1', 'bid_qty_1', 'ask_price_1', 'ask_qty_1')
TIMELINE_COLUMNS = ('event_ms', 'session_code', *L1, 'midquote', 'quote_valid')


def valid_quote(row) -> bool:
    try:
        bid, bq, ask, aq = (float(row[k]) for k in L1)
        return bool(np.isfinite([bid, bq, ask, aq]).all() and
                    0 < bid < ask and bq > 0 and aq > 0)
    except (KeyError, TypeError, ValueError):
        return False


def quote_from_snapshot(row) -> dict:
    """0ms keeps each trade_seq, including trades tied at one millisecond."""
    quote = {k: row[k] for k in L1}
    quote['quote_valid'] = valid_quote(quote)
    quote['midquote'] = ((float(quote['bid_price_1']) + float(quote['ask_price_1'])) / 2
                         if quote['quote_valid'] else float('nan'))
    quote['status'] = 'OK' if quote['quote_valid'] else 'INVALID_QUOTE'
    return quote


def build_l1_timeline(order_path: Path, trade_path: Path,
                      sample_trade_seqs=()) -> tuple[pd.DataFrame, dict]:
    """Replay one stock/day with venue ordering; keep only changed L1 millisecond states."""
    events, orders, trades = load_merged_events(order_path, trade_path)
    if events.ActionDate.nunique() != 1 or events.IssueCode.nunique() != 1:
        raise ValueError('One stock/date per event pair required')
    live: dict[tuple[int, int], LiveOrder] = {}
    depth = {1: TrackedDepth(), 3: TrackedDepth(bid=True)}
    rows = []
    missing_fills = missing_cancels = 0
    continuous_seq = 0
    sampled_immediate = {}
    wanted = set(sample_trade_seqs)
    last_ms = None
    last_l1 = None

    def current_l1():
        bid_key = depth[3].prices[-1] if depth[3].prices else None
        ask_key = depth[1].prices[0] if depth[1].prices else None
        return (bid_key / PRICE_SCALE if bid_key is not None else float('nan'),
                depth[3][bid_key] if bid_key is not None else 0,
                ask_key / PRICE_SCALE if ask_key is not None else float('nan'),
                depth[1][ask_key] if ask_key is not None else 0)

    def emit(ms):
        nonlocal last_l1
        values = current_l1()
        # NaNs compare unequal; compare missing levels through integer quantities.
        signature = (round(values[0] * PRICE_SCALE) if values[1] else None, values[1],
                     round(values[2] * PRICE_SCALE) if values[3] else None, values[3])
        if signature == last_l1:
            return
        last_l1 = signature
        quote = dict(zip(L1, values))
        good = valid_quote(quote)
        name = session_at(ms)
        rows.append({'event_ms': ms, 'session_code': name or 'outside', **quote,
                     'midquote': (values[0] + values[2]) / 2 if good else float('nan'),
                     'quote_valid': good})

    for event in events.itertuples(index=False):
        ms = action_time_ms(event.EventTime)
        if last_ms is not None and ms != last_ms:
            emit(last_ms)
        if last_ms is not None and ms < last_ms:
            raise ValueError('Venue event ordering regressed')
        last_ms = ms
        channel = int(event.ChannelNo)
        if event.EventKind == 'O':
            kind, number = str(event.OrdType), int(event.OrigOrderNo)
            missing_cancels += int(kind == 'D' and (channel, number) not in live)
            _apply_order_event(kind, int(event.Side), channel, number,
                               int(event.Price), int(event.Quantity), live, depth)
        else:
            if str(event.ExecType) != 'F':
                raise ValueError('Unexpected trade execution type')
            misses = []
            for ref in (int(event.BidApplSeqNum), int(event.OfferApplSeqNum)):
                _apply_fill(live, depth, (channel, ref), int(event.Quantity), misses)
            missing_fills += len(misses)
            if _is_continuous_trade(int(event.EventTime)):
                continuous_seq += 1
                if continuous_seq in wanted:
                    sampled_immediate[continuous_seq] = current_l1()
    if last_ms is not None:
        emit(last_ms)
    frame = pd.DataFrame(rows, columns=TIMELINE_COLUMNS)
    if not frame.empty and not frame.event_ms.is_monotonic_increasing:
        raise AssertionError('Timeline is not ordered')
    audit = {'orders': orders, 'trades': trades, 'missing_fills': missing_fills,
             'missing_cancels': missing_cancels, 'l1_change_nodes': len(frame),
             'sampled_immediate': sampled_immediate}
    return frame, audit


def lookup_delayed_quote(timeline: pd.DataFrame, signal_ms: int,
                         signal_session: str, latency_ms: int) -> dict:
    if latency_ms < 0:
        raise ValueError('Negative latency')
    exec_ms = int(signal_ms) + int(latency_ms)
    if session_at(signal_ms) != signal_session or session_at(exec_ms) != signal_session:
        return {'status': 'OUT_OF_SESSION', 'exec_ms': exec_ms}
    event_ms = timeline.event_ms.to_numpy(dtype=np.int64, copy=False)
    index = int(np.searchsorted(event_ms, exec_ms, side='right')) - 1
    if index < 0:
        return {'status': 'INVALID_QUOTE', 'exec_ms': exec_ms}
    quote = quote_from_snapshot(timeline.iloc[index])
    quote['exec_ms'] = exec_ms
    return quote
