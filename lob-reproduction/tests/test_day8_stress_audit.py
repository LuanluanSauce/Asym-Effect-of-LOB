"""Synthetic-only Day 8 friction, attribution and figure checks."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from scripts.run_day8_stress_audit import make_figures
from src.strategy.accounting import AShareAccount
from src.strategy.backtest import HOLDOUT_DATES
from src.strategy.config import SignalRuleConfig, StrategyMode
from src.strategy.execution import fill_intent
from src.strategy.quotes import lookup_delayed_quote, quote_from_snapshot
from src.strategy.signals import OrderIntent
from src.strategy.stress_audit import (BUCKETS, SCENARIOS, SCENARIO_MAP,
                                       daily_fill_attribution, summarize_stress,
                                       waterfall)


class Day8StressTests(unittest.TestCase):
    def test_scenario_matrix_is_predeclared(self):
        self.assertEqual(len(SCENARIOS), 10)
        self.assertEqual(len(SCENARIO_MAP), 10)
        self.assertEqual(SCENARIO_MAP['S5_inst_1000ms'].settings.latency_ms, 1000)
        self.assertEqual(SCENARIO_MAP['S9_l1_part25'].settings.max_l1_participation, .25)

    def test_fixed_path_friction_monotonicity(self):
        quote = quote_from_snapshot({'bid_price_1': 9.99, 'bid_qty_1': 1000,
                                     'ask_price_1': 10.01, 'ask_qty_1': 1000})
        effects = {}
        for name in ('S0_mid_zero_fee', 'S1_bba_zero_fee', 'S2_inst_0ms',
                     'S6_inst_slip2bp', 'S7_inst_slip5bp', 'S8_retail_min5'):
            costs = SCENARIO_MAP[name].costs
            buy, sell = costs.price(quote, 'BUY'), costs.price(quote, 'SELL')
            effects[name] = 100 * (sell - buy) - costs.fees('BUY', 100, buy)['total'] - costs.fees('SELL', 100, sell)['total']
        self.assertGreaterEqual(effects['S0_mid_zero_fee'], effects['S1_bba_zero_fee'])
        self.assertGreaterEqual(effects['S1_bba_zero_fee'], effects['S2_inst_0ms'])
        self.assertGreaterEqual(effects['S2_inst_0ms'], effects['S8_retail_min5'])
        self.assertGreater(effects['S2_inst_0ms'], effects['S6_inst_slip2bp'])
        self.assertGreater(effects['S6_inst_slip2bp'], effects['S7_inst_slip5bp'])

    def test_retail_minimum_commission_exact(self):
        fees = SCENARIO_MAP['S8_retail_min5'].costs.fees('BUY', 100, 10)
        self.assertEqual(fees['commission'], 5.)
        self.assertAlmostEqual(fees['commission'] / 1000 * 1e4, 50.)

    def test_l1_25pct_round_lot_rejection(self):
        config = SignalRuleConfig(StrategyMode.ASHARE)
        account = AShareAccount.initialize(10, 1000, 2000)
        intent = OrderIntent('BUY', 100, 'EMITTED_BUY')
        quote = quote_from_snapshot({'bid_price_1': 9.99, 'bid_qty_1': 300,
                                     'ask_price_1': 10.01, 'ask_qty_1': 300})
        for name, quantity, status in (('S3_inst_100ms', 100, 'FILLED'),
                                       ('S9_l1_part25', 0, 'REJECTED_INSUFFICIENT_L1_QTY')):
            scenario = SCENARIO_MAP[name]
            actual = fill_intent(intent, quote, config, scenario.costs, account, scenario.settings)
            self.assertEqual((actual[0], actual[2]), (quantity, status))

    def test_1000ms_cannot_cross_session(self):
        timeline = pd.DataFrame({'event_ms': [41_399_000, 53_819_000]})
        for ms, session in ((41_399_200, 'morning'), (53_819_200, 'afternoon')):
            quote = lookup_delayed_quote(timeline, ms, session, 1000)
            self.assertEqual(quote['status'], 'OUT_OF_SESSION')

    def test_waterfall_telescope(self):
        rows = [{'clock': 'tick', 'model': 'M1_baseline', 'stocks': 10,
                 'scenario': scenario.name, 'active_excess_bp': float(i)}
                for i, scenario in enumerate(SCENARIOS)]
        item = waterfall(pd.DataFrame(rows)).iloc[0]
        self.assertAlmostEqual(item.s0_mid_zero_fee_bp + item.spread_stage_delta_bp +
                               item.institutional_stage_delta_bp, item.s2_inst_0ms_bp)

    def test_five_bucket_daily_conservation(self):
        details = pd.DataFrame([
            {'timestamp': '2026-09-04 09:31:00', 'intent_status': 'EMITTED_BUY',
             'fill_qty': 100, 'side': 'BUY', 'fill_price': 10., 'total': 1.},
            {'timestamp': '2026-09-04 14:55:00', 'intent_status': 'EMITTED_EOD_RESTORE_SELL',
             'fill_qty': 100, 'side': 'SELL', 'fill_price': 10.1, 'total': 2.}])
        result = {'scenario': 'S2_inst_0ms', 'clock': 'tick', 'model': 'M1_baseline',
                  'symbol': 'SSE.STK.600000', 'date': '2026-09-04',
                  'close_midquote': 10.05, 'daily_active_net_pnl': 7.,
                  'daily_fees': 3., 'fills': 2}
        buckets = daily_fill_attribution(details, result, None)
        self.assertEqual(len(buckets), 5)
        self.assertEqual(sum(x['fills'] for x in buckets), 2)
        self.assertEqual(sum(x['fees_yuan'] for x in buckets), 3.)
        self.assertAlmostEqual(sum(x['net_contribution_yuan'] for x in buckets), 7.)

    def test_ten_stock_concentration_conservation(self):
        rows = []
        for s in range(10):
            for date in HOLDOUT_DATES:
                rows.append({'scenario': 'S2_inst_0ms', 'clock': 'tick',
                             'model': 'M1_baseline', 'symbol': f'SSE.STK.{600000+(10 if s == 9 else s):06d}',
                             'date': date, 'initial_equity': 1000.,
                             'cum_gross_active_pnl': -float(s), 'total_fees': 1.,
                             'cum_active_net_pnl': -float(s+1),
                             'total_commission': .4, 'total_stamp_duty': .5,
                             'total_transfer_fee': .1, 'realized_spread_cost': 0.,
                             'realized_extra_slippage_cost': 0., 'intents': 1,
                             'fills': 1, 'partial_fills': 0, 'max_ledger_error': 0.})
        summary = summarize_stress(pd.DataFrame(rows))
        self.assertAlmostEqual(summary[summary.stocks == 10].active_net_pnl_yuan.iloc[0], -55.)
        self.assertAlmostEqual(summary[summary.stocks == 9].active_net_pnl_yuan.iloc[0], -45.)

    def test_two_300dpi_figures_smoke(self):
        names = [scenario.name for scenario in SCENARIOS]
        summary = pd.DataFrame([{'scenario': name, 'clock': clock, 'model': model,
                                 'stocks': 10, 'active_excess_bp': -float(i)}
                                for clock in ('tick', 'time_3s', 'volume_20000')
                                for model in ('M1_baseline', 'M3_near_far')
                                for i, name in enumerate(names)])
        stock = pd.DataFrame([{'scenario': 'S2_inst_0ms', 'clock': 'tick',
                               'model': 'M3_near_far', 'symbol': f'SSE.STK.{600000+(10 if i == 9 else i):06d}',
                               'net_active_pnl_yuan': -float(i),
                               'gross_active_pnl_yuan': -float(i) + float(i)/10,
                               'fees_yuan': float(i)/10}
                              for i in range(10)])
        session = pd.DataFrame([{'scenario': 'S2_inst_0ms', 'clock': 'tick',
                                 'model': 'M3_near_far', 'bucket': bucket,
                                 'net_contribution_yuan': -float(i), 'fills': i}
                                for i, bucket in enumerate(BUCKETS)])
        with tempfile.TemporaryDirectory() as tmp:
            make_figures(summary, stock, session, Path(tmp))
            files = list(Path(tmp).glob('*.png'))
            self.assertEqual(len(files), 2)
            self.assertTrue(all(path.stat().st_size > 1000 for path in files))


if __name__ == '__main__':
    unittest.main()
