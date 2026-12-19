"""Day 6 execution boundary, quote, account and replay checks (synthetic only)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.extract_backtest_lob import rebuild_symbol
from src.strategy.accounting import (AShareAccount, ExecutionCostConfig,
                                     PaperBidirectionalAccount, PassiveHoldBenchmark)
from src.strategy.config import SignalRuleConfig, StrategyMode
from src.strategy.execution import (ExecutionSettings, fill_intent,
                                    require_execution_slice, run_execution_day)
from src.strategy.quotes import (build_l1_timeline, lookup_delayed_quote,
                                 quote_from_snapshot)
from src.strategy.signals import OrderIntent
from test_day5_signals import frame
from test_event_sampling import event_files


def book(data, bid=10.0, ask=10.02, bid_qty=1000, ask_qty=1000):
    return pd.DataFrame({'trade_seq': data.trade_seq, 'timestamp': data.timestamp,
                         'bid_price_1': bid, 'bid_qty_1': bid_qty,
                         'ask_price_1': ask, 'ask_qty_1': ask_qty})


def timeline():
    times = [34_200_000, 34_200_100, 34_200_500, 41_399_800,
             46_800_000, 53_819_800]
    return pd.DataFrame({'event_ms': times,
                         'bid_price_1': [10, 10.01, 10.02, 10, 10, 10],
                         'bid_qty_1': [1000] * 6,
                         'ask_price_1': [10.02, 10.03, 10.04, 10.02, 10.02, 10.02],
                         'ask_qty_1': [1000] * 6})


class Day6ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.config = SignalRuleConfig(StrategyMode.ASHARE, base_qty=100,
                                       max_position_qty=300, order_qty=200)
        self.costs = ExecutionCostConfig()

    def test_asof_100_and_500ms_include_boundary(self):
        t = timeline()
        self.assertAlmostEqual(lookup_delayed_quote(t, 34_200_000, 'morning', 100)['bid_price_1'], 10.01)
        self.assertAlmostEqual(lookup_delayed_quote(t, 34_200_000, 'morning', 500)['bid_price_1'], 10.02)

    def test_asof_refuses_lunch_and_auction(self):
        t = timeline()
        self.assertEqual(lookup_delayed_quote(t, 41_399_800, 'morning', 500)['status'], 'OUT_OF_SESSION')
        self.assertEqual(lookup_delayed_quote(t, 53_819_800, 'afternoon', 500)['status'], 'OUT_OF_SESSION')

    def test_trade_seq_immediate_can_differ_within_millisecond(self):
        first = quote_from_snapshot({'bid_price_1': 10, 'bid_qty_1': 100,
                                     'ask_price_1': 10.02, 'ask_qty_1': 100})
        second = quote_from_snapshot({'bid_price_1': 10.01, 'bid_qty_1': 100,
                                      'ask_price_1': 10.02, 'ask_qty_1': 100})
        self.assertNotEqual(first['midquote'], second['midquote'])

    def test_crossed_and_missing_quote_rejected(self):
        a = AShareAccount.initialize(10, 100, 300)
        before = (a.cash, a.total_qty)
        intent = OrderIntent('BUY', 200, 'EMITTED_BUY')
        for q in ({'status': 'OK', 'bid_price_1': 10, 'bid_qty_1': 1000,
                   'ask_price_1': 9, 'ask_qty_1': 1000, 'midquote': 9.5},
                  {'status': 'INVALID_QUOTE'}):
            self.assertEqual(fill_intent(intent, q, self.config, self.costs, a,
                                         ExecutionSettings())[2], 'REJECTED_INVALID_QUOTE')
        self.assertEqual(before, (a.cash, a.total_qty))

    def test_l1_partial_lot_and_insufficient_l1(self):
        a = AShareAccount.initialize(10, 100, 300)
        intent = OrderIntent('BUY', 200, 'EMITTED_BUY')
        q = quote_from_snapshot({'bid_price_1': 10, 'bid_qty_1': 1000,
                                 'ask_price_1': 10.02, 'ask_qty_1': 150})
        self.assertEqual(fill_intent(intent, q, self.config, self.costs, a,
                                     ExecutionSettings())[::2], (100, 'PARTIAL_FILL'))
        q['ask_qty_1'] = 80
        self.assertEqual(fill_intent(intent, q, self.config, self.costs, a,
                                     ExecutionSettings())[2], 'REJECTED_INSUFFICIENT_L1_QTY')

    def test_cash_shrink_and_cash_rejection(self):
        a = AShareAccount.initialize(10, 100, 200)
        q = quote_from_snapshot({'bid_price_1': 10, 'bid_qty_1': 1000,
                                 'ask_price_1': 10.02, 'ask_qty_1': 1000})
        intent = OrderIntent('BUY', 200, 'EMITTED_BUY')
        qty, price, status = fill_intent(intent, q, self.config, self.costs, a,
                                         ExecutionSettings())
        self.assertEqual((qty, status), (100, 'PARTIAL_FILL'))
        a.fill('BUY', qty, price, self.costs)
        self.assertGreaterEqual(a.cash, 0)
        self.assertEqual(fill_intent(intent, q, self.config, self.costs, a,
                                     ExecutionSettings())[2], 'REJECTED_INSUFFICIENT_CASH')

    def test_fees_buy_sell_and_minimum(self):
        c = ExecutionCostConfig()
        buy, sell = c.fees('BUY', 100, 10), c.fees('SELL', 100, 10)
        self.assertAlmostEqual(buy['total'], .11, delta=1e-10)
        self.assertAlmostEqual(sell['total'], .61, delta=1e-10)
        retail = ExecutionCostConfig(min_commission=5)
        self.assertAlmostEqual(retail.fees('BUY', 100, 10)['total'], 5.01, delta=1e-10)
        self.assertAlmostEqual(retail.fees('SELL', 100, 10)['total'], 5.51, delta=1e-10)

    def test_t1_roll_and_ledger(self):
        a = AShareAccount.initialize(10, 100, 300)
        a.fill('BUY', 100, 10.02, self.costs)
        self.assertEqual((a.sellable_qty, a.bought_today_qty), (100, 100))
        with self.assertRaises(ValueError):
            a.fill('SELL', 200, 10, self.costs)
        self.assertLess(abs(a.assert_ledger(10.01)), 1e-8)
        a.roll_new_day()
        self.assertEqual((a.sellable_qty, a.bought_today_qty), (200, 0))
        a.fill('SELL', 100, 10, self.costs)
        self.assertLess(abs(a.assert_ledger(10)), 1e-8)
        self.assertAlmostEqual(a.realized_pnl, -1.0, delta=1e-10)
        self.assertAlmostEqual(a.cost_basis, 1001.0, delta=1e-10)

    def test_two_day_engine_t1_and_eod_restore_limit(self):
        cfg = SignalRuleConfig(StrategyMode.ASHARE, base_qty=0, max_position_qty=200,
                               order_qty=100)
        first = frame([.02, -.02, 0], date='2026-08-31')
        first.loc[2, 'timestamp'] = pd.Timestamp('2026-08-31 14:55:00')
        first.loc[2, 'session'] = 'afternoon'
        first_book = book(first)
        detail, state, account, result = run_execution_day(
            first, first_book, pd.DataFrame(), cfg, self.costs, ExecutionSettings())
        self.assertEqual(state.bought_today_qty, 100)
        self.assertEqual(state.sellable_qty, 0)
        self.assertEqual(result.get('BLOCKED_T1_SELLABLE_LIMIT'), 1)
        self.assertEqual(result.get('BLOCKED_T1_EOD_RESTORE_LIMIT'), 1)
        self.assertLess(result['max_ledger_error'], 1e-8)
        second = frame([-.02, 0], date='2026-09-01')
        second.loc[1, 'timestamp'] = pd.Timestamp('2026-09-01 14:55:00')
        second.loc[1, 'session'] = 'afternoon'
        second_book = book(second)
        _, next_state, account, next_result = run_execution_day(
            second, second_book, pd.DataFrame(), cfg, self.costs,
            ExecutionSettings(), account=account, previous_state=state)
        self.assertEqual((next_state.sellable_qty, next_state.bought_today_qty), (0, 0))
        self.assertEqual(next_result.get('FILLED'), 1)
        self.assertLess(next_result['max_ledger_error'], 1e-8)

    def test_zero_trade_passive_exact(self):
        a = AShareAccount.initialize(10, 100, 300)
        passive = PassiveHoldBenchmark.from_account(a)
        for mid in (10.0, 10.05, 9.99):
            self.assertEqual(a.equity(mid), passive.equity(mid))
            self.assertEqual(passive.compare(a, mid)['active_excess_return'], 0.0)

    def test_rejected_intent_does_not_fill_or_change_cash(self):
        a = AShareAccount.initialize(10, 100, 300)
        before = (a.cash, a.total_qty)
        intent = OrderIntent('BUY', 200, 'EMITTED_BUY')
        qty, _, status = fill_intent(intent, {'status': 'OUT_OF_SESSION'}, self.config,
                                     self.costs, a, ExecutionSettings())
        self.assertEqual((qty, status), (0, 'REJECTED_OUT_OF_SESSION'))
        self.assertEqual(before, (a.cash, a.total_qty))

    def test_paper_mid_bid_ask_and_flat(self):
        q = quote_from_snapshot({'bid_price_1': 10, 'bid_qty_1': 10,
                                 'ask_price_1': 10.02, 'ask_qty_1': 10})
        mid = ExecutionCostConfig.paper('midquote')
        spread = ExecutionCostConfig.paper('best_bid_ask')
        self.assertGreater(spread.price(q, 'BUY'), mid.price(q, 'BUY'))
        self.assertLess(spread.price(q, 'SELL'), mid.price(q, 'SELL'))
        a = PaperBidirectionalAccount()
        a.open_day(q['midquote'])
        a.fill('BUY', 1, spread.price(q, 'BUY'))
        a.fill('SELL', 1, spread.price(q, 'SELL'))
        self.assertEqual(a.pos, 0)
        self.assertLess(a.close_day()['daily_return'], 0)

    def test_paper_compounding_invalid_below_minus_100_percent(self):
        a = PaperBidirectionalAccount()
        a.open_day(10)
        a.fill('BUY', 1, 20)
        a.fill('SELL', 1, 5)
        day = a.close_day()
        self.assertEqual(day['daily_return'], -1.5)
        self.assertFalse(day['compounding_valid'])
        self.assertTrue(np.isnan(day['cumulative_compound_return']))

    def test_future_columns_are_ignored_by_engine(self):
        data = frame([.02, 0], afternoon=False)
        cfg = SignalRuleConfig(StrategyMode.ASHARE, base_qty=100, max_position_qty=300,
                               order_qty=100, force_eod_on_last_row=False)
        source = book(data)
        result1 = run_execution_day(data, source, pd.DataFrame(), cfg, self.costs,
                                    ExecutionSettings())
        mutated = data.copy()
        mutated['actual_return'] = [-1000, 1000]
        mutated['evaluation_eligible'] = [False, True]
        mutated['target_random'] = [777, -777]
        result2 = run_execution_day(mutated, source, pd.DataFrame(), cfg, self.costs,
                                    ExecutionSettings())
        pd.testing.assert_frame_equal(result1[0], result2[0], check_exact=True)
        self.assertEqual(result1[3], result2[3])

    def test_holdout_gate(self):
        with self.assertRaises(ValueError):
            require_execution_slice(frame([.01], split='holdout'))
        require_execution_slice(frame([.01], split='holdout'), allow_holdout=True)

    def test_timeline_matches_existing_full_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            op, tp = event_files(Path(directory))
            timeline_frame, audit = build_l1_timeline(op, tp)
            snapshots, old_audit = rebuild_symbol(op, tp)
        self.assertEqual(audit['missing_fills'], old_audit['missing_fills'])
        self.assertTrue(timeline_frame.event_ms.is_monotonic_increasing)
        for row in snapshots.itertuples(index=False):
            timestamp = pd.Timestamp(row.timestamp)
            ms = (timestamp.hour * 3600 + timestamp.minute * 60 + timestamp.second) * 1000 + timestamp.microsecond // 1000
            q = lookup_delayed_quote(timeline_frame, ms,
                                     'morning' if ms < 41_400_000 else 'afternoon', 0)
            self.assertEqual(q['status'], 'OK')
            for name in ('bid_price_1', 'bid_qty_1', 'ask_price_1', 'ask_qty_1'):
                self.assertAlmostEqual(q[name], getattr(row, name))


if __name__ == '__main__':
    unittest.main()
