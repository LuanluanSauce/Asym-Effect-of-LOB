"""Day 7 locked fanout, independent Holdout, attribution and figures (synthetic)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from scripts.run_day7_backtest import make_figures
from src.strategy.backtest import (ASHARE_MODELS, HOLDOUT_DATES, Case,
    ashare_incremental, load_locked_rules, locked_cases, run_stock_day,
    summarize_ashare, summarize_paper)
from src.strategy.config import SignalRuleConfig, StrategyMode
from test_day5_signals import frame
from test_day6_execution import book


def case(model='M1_baseline', mode=StrategyMode.ASHARE, variant='0ms'):
    config = SignalRuleConfig(mode, model=model, base_qty=100,
                              max_position_qty=300, order_qty=100,
                              min_abs_threshold=0, cooldown_ms=0)
    return Case('tick', mode.value, model, 0.0, variant, 0,
                'best_bid_ask' if mode == StrategyMode.ASHARE else 'midquote', config)


def sample(date, split='holdout'):
    f = frame([.02, -.02, 0], date=date, split=split)
    f.loc[2, 'timestamp'] = pd.Timestamp(date + ' 14:55:00')
    f.loc[2, 'session'] = 'afternoon'
    return f


def stock_rows(symbols=10, days=8):
    rows = []
    for clock in ('tick', 'time_3s', 'volume_20000'):
        for model_index, model in enumerate(ASHARE_MODELS):
            for variant in ('0ms', '100ms', '500ms'):
                for si in range(symbols):
                    for day in range(days):
                        net = (model_index - 1) * (day + 1) + si * .01
                        rows.append({'window': 'holdout_8d', 'clock': clock, 'model': model,
                                     'variant': variant, 'symbol': f'SSE.STK.{600000+(10 if si == 9 else si):06d}',
                                     'date': HOLDOUT_DATES[day], 'initial_equity': 1000.,
                                     'cum_gross_active_pnl': net + .1,
                                     'gross_strategy_pnl': net + .1, 'passive_gross_pnl': 0.,
                                     'total_fees': .1, 'total_commission': .05,
                                     'total_stamp_duty': .04, 'total_transfer_fee': .01,
                                     'realized_spread_cost': .2, 'realized_extra_slippage_cost': 0.,
                                     'cum_active_net_pnl': net,
                                     'daily_active_net_pnl': model_index - 1 + (si * .01 if day == 0 else 0),
                                     'intents': 1, 'fills': 1, 'max_ledger_error': 0.})
    return pd.DataFrame(rows)


class Day7BacktestTests(unittest.TestCase):
    def test_holdout_clean_initialization(self):
        c = case()
        valid = sample('2026-09-03', 'validation')
        vf = sample('2026-09-04')
        full_accounts, full_states = {}, {}
        run_stock_day(valid, book(valid), pd.DataFrame(), [c],
                      full_accounts, full_states, 'oos_full_12d')
        hold_accounts, hold_states = {}, {}
        clean = run_stock_day(vf, book(vf), pd.DataFrame(), [c],
                              hold_accounts, hold_states, 'holdout_8d')
        direct = run_stock_day(vf, book(vf), pd.DataFrame(), [c], {}, {}, 'holdout_8d')
        self.assertEqual(clean[0]['initial_equity'], direct[0]['initial_equity'])
        self.assertEqual(clean[0]['active_excess_pnl'], direct[0]['active_excess_pnl'])
        self.assertIsNot(full_accounts[c.key], hold_accounts[c.key])

    def test_locked_rules_hash_and_no_hardcoded_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'outputs/day5_signals'
            folder.mkdir(parents=True)
            source = root / 'src/example.py'
            source.parent.mkdir()
            source.write_text('locked', encoding='utf-8')
            cfg = SignalRuleConfig(StrategyMode.ASHARE, min_abs_threshold=.002).to_dict()
            cfg_p = SignalRuleConfig(StrategyMode.PAPER).to_dict()
            lock = {'holdout_dates_sealed': list(HOLDOUT_DATES),
                    'source_sha256': {'src/example.py': hashlib.sha256(b'locked').hexdigest()},
                    'ashare_t1_base_primary': {'tick': {m: cfg | {'model': m} for m in ASHARE_MODELS}},
                    'paper_bidirectional': {'tick': {m: [cfg_p | {'model': m, 'kappa': k}
                                                       for k in (0., .1, .2, .3, .4, .5)]
                                                     for m in (*ASHARE_MODELS, 'R_H1a', 'R_H1b', 'R_H2a', 'R_H2b')}}}
            path = folder / 'locked_strategy_rules.json'
            path.write_text(json.dumps(lock), encoding='utf-8')
            loaded, digest = load_locked_rules(path)
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertTrue(all(c.config.min_abs_threshold == .002 for c in locked_cases(loaded, 'tick')
                                if c.mode == 'ashare_t1_base'))
            source.write_text('changed', encoding='utf-8')
            with self.assertRaises(AssertionError):
                load_locked_rules(path)

    def test_ashare_incremental_and_capital_weights(self):
        data = stock_rows()
        summary = summarize_ashare(data)
        inc = ashare_incremental(summary)
        self.assertEqual(len(summary), 54)
        row = summary[(summary.clock == 'tick') & (summary.model == 'M1_baseline') &
                      (summary.variant == '0ms') & (summary.stocks == 10)].iloc[0]
        self.assertEqual(row.capital_yuan, 10000.)
        self.assertAlmostEqual(row.active_excess_bp, row.active_net_pnl_yuan / 10000 * 1e4)
        value = inc[(inc.clock == 'tick') & (inc.variant == '0ms') &
                    (inc.stocks == 9) & (inc.comparison == 'M3-M2')].iloc[0]
        a = summary[(summary.clock == 'tick') & (summary.variant == '0ms') &
                    (summary.stocks == 9)].set_index('model')
        self.assertAlmostEqual(value.incremental_active_bp,
                               a.loc['M3_near_far', 'active_excess_bp'] - a.loc['M2_near', 'active_excess_bp'])

    def test_paper_relative_bonferroni_and_invalid_compound(self):
        rows = []
        for i in range(10):
            for model in (*ASHARE_MODELS, 'R_H1a', 'R_H1b', 'R_H2a', 'R_H2b'):
                for day, date in enumerate(HOLDOUT_DATES):
                    ret = .01 * (i + 1) if model == 'M3_near_far' else 0.
                    if i == 0 and model == 'R_H1a' and day == 0:
                        ret = -1.1
                    rows.append({'clock': 'tick', 'model': model, 'variant': 'midquote_0ms',
                                 'kappa': 0., 'symbol': f'SSE.STK.{600000+i:06d}',
                                 'date': date, 'daily_return': ret, 'daily_cash_pnl': ret * 10,
                                 'realized_spread_cost': 0., 'fills': 0, 'end_pos': 0})
        absolute, relative = summarize_paper(pd.DataFrame(rows))
        self.assertFalse(absolute[(absolute.symbol == 'SSE.STK.600000') &
                                  (absolute.model == 'R_H1a')].iloc[0].compounding_valid)
        self.assertEqual(relative[relative.comparison == 'M3-M1_baseline'].iloc[0].nb_positive, 10)
        self.assertTrue(np.allclose(relative.bonferroni_p,
                                    np.minimum(1., relative.paired_t_p * 6)))

    def test_fanout_equals_separate_runs(self):
        f = sample('2026-09-04')
        cases = [case('M1_baseline'), case('M2_near')]
        combined = run_stock_day(f, book(f), pd.DataFrame(), cases, {}, {}, 'holdout_8d')
        separate = [run_stock_day(f, book(f), pd.DataFrame(), [c], {}, {}, 'holdout_8d')[0]
                    for c in cases]
        self.assertEqual(combined, separate)

    def test_future_fields_never_change_backtest(self):
        f = sample('2026-09-04')
        c = case()
        before = run_stock_day(f, book(f), pd.DataFrame(), [c], {}, {}, 'holdout_8d')
        f['actual_return'] = 1e9
        f['evaluation_eligible'] = False
        f['target_timestamp'] = '2099-01-01'
        f['target_random'] = -123
        after = run_stock_day(f, book(f), pd.DataFrame(), [c], {}, {}, 'holdout_8d')
        self.assertEqual(before, after)

    def test_multiday_ledger_conservation(self):
        c = case()
        accounts, states = {}, {}
        results = []
        for date in ('2026-09-04', '2026-09-07'):
            f = sample(date)
            results.extend(run_stock_day(f, book(f), pd.DataFrame(), [c],
                                         accounts, states, 'holdout_8d'))
        account = accounts[c.key]
        last = results[-1]
        self.assertLess(abs(account.assert_ledger(last['close_midquote'])), 1e-6)
        self.assertAlmostEqual(last['cum_gross_active_pnl'] - account.total_fees,
                               last['cum_active_net_pnl'], delta=1e-6)
        self.assertGreaterEqual(account.sellable_qty, 0)

    def test_unflattened_paper_carry_is_invalid_not_fabricated(self):
        c = case(mode=StrategyMode.PAPER)
        first = sample('2026-09-04')
        first_book = book(first)
        first_book.loc[2, 'bid_qty_1'] = 0
        accounts, states = {}, {}
        initial = run_stock_day(first, first_book, pd.DataFrame(), [c],
                                accounts, states, 'holdout_8d')[0]
        self.assertNotEqual(initial['end_pos'], 0)
        later = sample('2026-09-07')
        second = run_stock_day(later, book(later), pd.DataFrame(), [c],
                               accounts, states, 'holdout_8d')[0]
        self.assertEqual(second['invalid_reason'], 'UNFLATTENED_PREVIOUS_DAY')
        self.assertTrue(np.isnan(second['daily_cash_pnl']))

    def test_three_png_figures_smoke(self):
        rows = stock_rows()
        summary = summarize_ashare(rows)
        paper = []
        for clock in ('tick', 'time_3s', 'volume_20000'):
            for model in ASHARE_MODELS:
                for variant in ('midquote_0ms', 'best_bid_ask_0ms', 'delayed_500ms'):
                    for si in range(10):
                        paper.append({'clock': clock, 'model': model, 'variant': variant,
                                      'kappa': 0., 'cash_flow_yuan': 1.,
                                      'symbol': f'SSE.STK.{600000+si:06d}',
                                      'complete_cash_flow': True})
        with tempfile.TemporaryDirectory() as tmp:
            make_figures(summary, rows, pd.DataFrame(paper), Path(tmp))
            self.assertEqual(len(list(Path(tmp).glob('*.png'))), 3)
            self.assertTrue(all(p.stat().st_size > 1000 for p in Path(tmp).glob('*.png')))


if __name__ == '__main__':
    unittest.main()
