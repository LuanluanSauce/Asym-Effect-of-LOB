"""Boundary, order-only update, flow conservation and volume-tail tests."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.event_sampling import action_time_ms, replay_bars
from src.variables import compute_variables
from test_variables import hand_book


def event_files(directory: Path):
    date, issue = 20260817, 600000
    def order(t, seq, key, side, price, quantity, kind="A"):
        return dict(ActionDate=date, ActionTime=t, MarketCode=1, IssueCode=issue,
                    ChannelNo=5, Side=side, OrdType=kind, OrigOrderNo=key,
                    ApplSeqNum=seq, Price=price, Quantity=quantity, LocalTime=t)
    def trade(t, seq, sign, quantity):
        return dict(ActionDate=date, ActionTime=t, MarketCode=1, IssueCode=issue,
                    ChannelNo=5, Side=3 if sign == 1 else 1, ExecType="F",
                    ApplSeqNum=seq, Price=1_000_000, Quantity=quantity,
                    BidApplSeqNum=999 if sign == 1 else 11,
                    OfferApplSeqNum=21 if sign == 1 else 999, LocalTime=t)
    orders = [
        order(91500000, 1, 11, 3, 990000, 1_000_000),
        order(91500000, 2, 21, 1, 1010000, 1_000_000),
        order(93002000, 4, 22, 1, 1000000, 1_000_000),
        # Exactly on a 3s boundary: must not alter the previous time bar.
        order(93003000, 5, 23, 1, 995000, 1_000_000),
    ]
    trades = [
        trade(93001000, 3, 1, 12000), trade(93003000, 6, -1, 8000),
        trade(93004000, 7, 1, 10000),
        trade(113000000, 8, -1, 20000),  # outside continuous session
        trade(130000000, 9, -1, 15000), trade(130001000, 10, 1, 5000),
        trade(145700000, 11, 1, 11000),  # closing auction
    ]
    op, tp = directory / "orders.csv", directory / "trades.csv"
    pd.DataFrame(orders).to_csv(op, index=False)
    pd.DataFrame(trades).to_csv(tp, index=False)
    return op, tp


class EventSamplingTests(unittest.TestCase):
    def test_full_event_quotes_boundaries_and_flow_conservation(self):
        with tempfile.TemporaryDirectory() as temp:
            op, tp = event_files(Path(temp))
            frames, audit = replay_bars(op, tp)
        time = frames["time_3s"]
        self.assertEqual(len(time), 4740)
        self.assertEqual(time.iloc[0].ask_price_1, 100.0)  # order-only change included
        self.assertEqual(time.iloc[1].ask_price_1, 99.5)
        self.assertEqual(time.trade_direction.iloc[:3].tolist(), [12000, 2000, 0])
        self.assertEqual(time.trade_quantity.sum(), 50000)
        self.assertEqual(time.trade_direction.sum(), 4000)
        self.assertEqual(audit["continuous_trades"], 5)
        self.assertTrue(time.iloc[-1].timestamp.endswith("14:56:59.999000"))
        volume = frames["volume_20000"]
        self.assertEqual(volume.trade_quantity.tolist(), [20000, 20000])
        self.assertEqual(volume.trade_direction.tolist(), [4000, -10000])
        self.assertEqual(volume.session.tolist(), ["morning", "afternoon"])
        self.assertEqual(audit["morning_tail_volume"], 10000)
        self.assertEqual(audit["afternoon_tail_volume"], 0)

    def test_oversized_trade_is_not_split_into_duplicate_snapshots(self):
        with tempfile.TemporaryDirectory() as temp:
            op, tp = event_files(Path(temp))
            trades = pd.read_csv(tp)
            trades.loc[0, "Quantity"] = 50000
            trades.to_csv(tp, index=False)
            frames, _ = replay_bars(op, tp)
        volume = frames["volume_20000"]
        self.assertEqual(volume.iloc[0].trade_quantity, 50000)
        self.assertEqual(volume.iloc[0].volume_overshoot, 30000)
        self.assertEqual((volume.timestamp == volume.iloc[0].timestamp).sum(), 1)

    def test_same_time_and_sequence_trade_precedes_remaining_order_add(self):
        with tempfile.TemporaryDirectory() as temp:
            op, tp = event_files(Path(temp))
            orders = pd.read_csv(op)
            remainder = orders.iloc[0].copy()
            remainder[["ActionTime", "ApplSeqNum", "OrigOrderNo", "Price", "Quantity"]] = [
                93001000, 3, 999, 999000, 3000
            ]
            pd.concat([orders, remainder.to_frame().T], ignore_index=True).to_csv(op, index=False)
            frames, _ = replay_bars(op, tp)
        # The first trade references the still-unentered taker order 999. The
        # remaining Add arrives after it and must retain all 3,000 shares.
        first = frames["time_3s"].iloc[0]
        self.assertEqual(first.bid_price_1, 99.9)
        self.assertEqual(first.bid_qty_1, 3000)

    def test_signed_volume_allows_zero_and_uses_sign_for_run_diagnostics(self):
        frame = pd.DataFrame([hand_book(i) for i in range(1, 5)])
        frame["trade_direction"] = [12000, 4000, 0, -8000]
        result = compute_variables(frame, x_kind="signed_volume")
        self.assertEqual(result.trade_direction.tolist(), [12000, 4000, 0, -8000])
        self.assertEqual(result.same_direction_run_length.tolist(), [1, 2, 1, 1])
        with self.assertRaises(ValueError):
            compute_variables(frame)  # tick schema still requires +/-1

    def test_millisecond_clock_conversion(self):
        self.assertEqual(action_time_ms(93000123), 34_200_123)
        self.assertEqual(action_time_ms(130000000), 46_800_000)


if __name__ == "__main__":
    unittest.main()
