"""Read-only Day 1–8 evidence synthesis; write outputs/day9_final only."""
from __future__ import annotations

from datetime import datetime, timezone
import ast
import json
from pathlib import Path
import re
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.audit_day1_baseline import fingerprint
from src.strategy.backtest import sha256

OUT = ROOT / 'outputs/day9_final'
MANIFEST = OUT / 'frozen_pre_day9_manifest.json'
FROZEN_SOURCES = ('README.md', 'src/strategy/signals.py', 'src/paper_data.py',
                  'src/strategy/quotes.py', 'src/strategy/accounting.py',
                  'src/strategy/execution.py', 'src/strategy/backtest.py',
                  'src/strategy/stress_audit.py',
                  'scripts/run_day7_backtest.py', 'scripts/run_day8_stress_audit.py',
                  'outputs/day5_signals/locked_strategy_rules.json')
STAGES = ('day1_audit', 'day2_diagnostics', 'day3_robustness',
          'day4_forecast', 'day5_signals', 'day6_execution',
          'day7_backtest', 'day8_stress_audit')
INTEGRITY_FILES = ('baseline_integrity_check.json',
                   'historical_and_day1_integrity.json',
                   'historical_day1_day2_integrity.json',
                   'historical_day1_day2_day3_integrity.json',
                   'historical_integrity.json', 'historical_integrity.json',
                   'historical_integrity.json', 'historical_integrity.json')


def read_json(relative: str, root: Path = ROOT) -> dict:
    return json.loads((root / relative).read_text(encoding='utf-8'))


def read_csv(relative: str, root: Path = ROOT) -> pd.DataFrame:
    return pd.read_csv(root / relative)


def exact_one(frame: pd.DataFrame, **filters) -> pd.Series:
    selected = frame
    for column, value in filters.items():
        selected = selected[selected[column].eq(value)]
    if len(selected) != 1:
        raise AssertionError(f'Expected one row for {filters}; got {len(selected)}')
    return selected.iloc[0]


def verify_stage_chain(root: Path = ROOT) -> list[dict]:
    """Check stage acceptance, archived test logs and historical-integrity reports."""
    stages = []
    for day, (folder, integrity_name) in enumerate(zip(STAGES, INTEGRITY_FILES), 1):
        base = f'outputs/{folder}'
        acceptance = read_json(f'{base}/day{day}_acceptance.json', root)
        integrity = read_json(f'{base}/{integrity_name}', root)
        log = (root / base / 'unit_tests.log').read_text(encoding='utf-8')
        found = re.findall(r'Ran\s+(\d+)\s+tests?\s+in\s+', log)
        if not acceptance.get('passed') or not integrity.get('passed'):
            raise AssertionError(f'Day {day} failed acceptance or integrity')
        if not found or not re.search(r'(?m)^OK\s*$', log) or 'FAILED' in log:
            raise AssertionError(f'Day {day} test log is incomplete or failed')
        tests = int(found[-1])
        if 'unit_tests' in acceptance and tests != acceptance['unit_tests']:
            raise AssertionError(f'Day {day} test count differs from acceptance')
        if acceptance.get('unit_test_exit_code', 0) != 0 or acceptance.get('failures', 0) or acceptance.get('errors', 0):
            raise AssertionError(f'Day {day} acceptance records test failures')
        for key in ('changed', 'missing', 'unexpected_new', 'day1_baseline_changed',
                    'frozen_source_changed', 'new_outside_day1_audit'):
            if integrity.get(key):
                raise AssertionError(f'Day {day} historical integrity has {key}')
        stages.append({'day': day, 'stage': folder,
                       'acceptance_path': f'{base}/day{day}_acceptance.json',
                       'test_log_path': f'{base}/unit_tests.log',
                       'historical_integrity_path': f'{base}/{integrity_name}',
                       'tests_passed': tests, 'passed': True})
    if any(a['tests_passed'] >= b['tests_passed'] for a, b in zip(stages, stages[1:])):
        raise AssertionError('Historical test totals must increase by stage')
    return stages


class Evidence:
    def __init__(self, root: Path = ROOT):
        self.root = root
        self.items: dict[str, dict] = {}

    def add(self, key: str, value, unit: str, source: str, calculation: str):
        if key in self.items or not (self.root / source).is_file():
            raise AssertionError(f'Duplicate metric or missing source: {key} {source}')
        if isinstance(value, (np.integer, np.floating)):
            value = value.item()
        if isinstance(value, float) and not np.isfinite(value):
            raise AssertionError(f'Nonfinite metric: {key}')
        self.items[key] = {'value': value, 'unit': unit, 'source': source,
                           'source_sha256': sha256(self.root / source),
                           'calculation': calculation}
        return value

    def value(self, key: str):
        return self.items[key]['value']

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([{'metric': key, **record} for key, record in self.items.items()])


def collect_evidence(root: Path = ROOT) -> Evidence:
    """No fitting/replay: every value comes from a frozen CSV or JSON."""
    e = Evidence(root)
    a1 = read_json('outputs/day1_audit/table1_stock_characteristics_audit.json', root)
    t1_all = read_csv('outputs/day1_audit/table1_stock_characteristics.csv', root)
    t1 = t1_all[t1_all.symbol.str.startswith('SSE.STK.', na=False)]
    d1 = read_csv('outputs/day1_audit/table1_stock_characteristics_by_day.csv', root)
    p1 = 'outputs/day1_audit/table1_stock_characteristics_audit.json'
    pt = 'outputs/day1_audit/table1_stock_characteristics.csv'
    e.add('stocks', a1['stocks'], 'stocks', p1, 'stocks')
    e.add('stock_days', a1['stock_days'], 'stock-days', p1, 'stock_days')
    e.add('trading_days', int(t1.trading_days.min()), 'days', pt, 'minimum trading_days, all stocks equal')
    if t1.trading_days.nunique() != 1 or len(t1) != a1['stocks'] or a1['stock_days'] != len(d1):
        raise AssertionError('Day1 coverage discrepancy')
    e.add('snapshots', a1['input_rows'], 'rows', p1, 'input_rows')
    e.add('invalid_best_quotes', a1['invalid_best_quotes'], 'rows', p1, 'invalid_best_quotes')
    e.add('incomplete_20lvl_rows', a1['invalid_20lvl'], 'rows', p1, 'invalid_20lvl')
    e.add('table1_mean_stock_spread_bp', float(exact_one(t1_all, symbol='Mean').avg_relative_spread_bps),
          'bp', pt, 'precomputed Table 1 Mean row avg_relative_spread_bps')
    e.add('table1_median_stock_spread_bp', float(exact_one(t1_all, symbol='Median').avg_relative_spread_bps),
          'bp', pt, 'precomputed Table 1 Median row avg_relative_spread_bps')
    stock10 = exact_one(t1, symbol='SSE.STK.600010')
    e.add('600010_relative_tick_bp', float(stock10.avg_relative_tick_bps), 'bp', pt,
          '600010 avg_relative_tick_bps')
    e.add('600010_incomplete_20lvl_rate', float(stock10.incomplete_20lvl_rate), 'fraction', pt,
          '600010 incomplete_20lvl_rate')
    d10 = d1[d1.symbol.eq('SSE.STK.600010')]
    e.add('600010_incomplete_days', int((d10.valid_20lvl < d10.trades).sum()), 'days',
          'outputs/day1_audit/table1_stock_characteristics_by_day.csv',
          '600010 days with valid_20lvl < trades')
    e.add('600010_complete_days', int((d10.valid_20lvl == d10.trades).sum()), 'days',
          'outputs/day1_audit/table1_stock_characteristics_by_day.csv',
          '600010 days with all 20 levels valid')

    a2 = read_json('outputs/day2_diagnostics/day2_acceptance.json', root)
    t2 = read_csv('outputs/day2_diagnostics/diagnostics_summary.csv', root)
    anomaly = read_csv('outputs/day2_diagnostics/anomaly_600010_day_groups.csv', root)
    p2 = 'outputs/day2_diagnostics/day2_acceptance.json'
    pd2 = 'outputs/day2_diagnostics/diagnostics_summary.csv'
    for key, source_key in (('stable_var_systems', 'stable_systems'),
                            ('total_var_systems', 'systems'),
                            ('split_effect_sign_disagreements', 'split_effect_sign_disagreements')):
        e.add(key, a2['summary'][source_key], 'count', p2, f'summary.{source_key}')
    e.add('var_max_root_min', float(a2['summary']['max_root_min']), 'modulus', p2,
          'summary.max_root_min')
    e.add('var_max_root_max', float(a2['summary']['max_root_max']), 'modulus', p2,
          'summary.max_root_max')
    e.add('slope_acf1_min', float(t2.slope_acf1_min.min()), 'acf', pd2, 'minimum slope_acf1_min')
    e.add('slope_acf1_max', float(t2.slope_acf1_max.max()), 'acf', pd2, 'maximum slope_acf1_max')
    near10 = exact_one(anomaly, symbol='SSE.STK.600010', slope='log_abs_slope_bid_1_5',
                       effect='immediate')
    e.add('600010_complete_day_near_effect_bp', float(near10.right_bps), 'bp',
          'outputs/day2_diagnostics/anomaly_600010_day_groups.csv',
          '600010 log_abs_slope_bid_1_5 immediate, depth_complete_days right_bps')

    r3 = read_csv('outputs/day3_robustness/robustness_master_summary.csv', root)
    pr3 = 'outputs/day3_robustness/robustness_master_summary.csv'
    e.add('robustness_specs', len(r3), 'specs', pr3, 'row count')
    h2_values = pd.concat([r3.h2_ask_rej_rate, r3.h2_bid_rej_rate])
    e.add('h2_rejection_min', float(h2_values.min()), 'fraction', pr3,
          'min across ask and bid H2 rejection rates')
    e.add('h2_rejection_max', float(h2_values.max()), 'fraction', pr3,
          'max across ask and bid H2 rejection rates')
    e.add('h2_bonferroni_max_p', float(max(r3.h2_ask_bonf_p.max(), r3.h2_bid_bonf_p.max())),
          'p-value', pr3, 'max H2 Bonferroni p-value across all specs and sides')
    h1 = r3[['h1_ask_rej_rate', 'h1_bid_rej_rate']]
    h3 = r3[[c for c in r3 if c.startswith('h3_') and c.endswith('_rej_rate')]]
    e.add('h1_rejection_max', float(h1.max().max()), 'fraction', pr3, 'maximum H1 rejection rate')
    e.add('h3_rejection_min', float(h3.min().min()), 'fraction', pr3, 'minimum H3 rejection rate')
    e.add('h3_rejection_max', float(h3.max().max()), 'fraction', pr3, 'maximum H3 rejection rate')

    a4 = read_json('outputs/day4_forecast/day4_acceptance.json', root)
    p4 = 'outputs/day4_forecast/day4_acceptance.json'
    protocol = read_json('outputs/day4_forecast/forecast_protocol.json', root)
    e.add('rolling_train_days', protocol['rolling_train_days'], 'days',
          'outputs/day4_forecast/forecast_protocol.json', 'rolling_train_days')
    e.add('validation_days', protocol['validation_date_count'], 'days',
          'outputs/day4_forecast/forecast_protocol.json', 'validation_date_count')
    for key, source_key in (('rolling_windows', 'rolling_windows'),
                            ('unestimable_windows', 'unestimable_windows'),
                            ('native_prediction_rows', 'native_prediction_rows'),
                            ('missing_future_label_rows', 'native_prediction_rows_with_missing_future_label')):
        e.add(key, a4[source_key], 'count', p4, source_key)
    e.add('estimable_windows', a4['rolling_windows'] - a4['unestimable_windows'], 'windows', p4,
          'rolling_windows - unestimable_windows')
    forecast = read_csv('outputs/day4_forecast/forecast_summary_by_clock.csv', root)
    pf = 'outputs/day4_forecast/forecast_summary_by_clock.csv'
    for clock, horizon in (('tick', 'step1'), ('time_3s', 'horizon_3s'),
                           ('volume_20000', 'step1')):
        row = exact_one(forecast, clock=clock, target_horizon=horizon,
                        model='M1_baseline', universe='all_10', split_slice='all_oos')
        e.add(f'm1_oos_r2_{clock}', float(row.oos_r2_vs_zero), 'fraction', pf,
              f'{clock}/{horizon}/M1/all_10/all_oos oos_r2_vs_zero')
    far = read_csv('outputs/day4_forecast/far_level_incremental_value.csv', root)
    pf = 'outputs/day4_forecast/far_level_incremental_value.csv'
    cohort = far[(far.universe == 'all_10') & (far.split_slice == 'all_oos')]
    m3m2 = cohort[cohort.comparison == 'M3_near_far_vs_M2_near']
    restricted = cohort[cohort.comparison.isin([f'M3_near_far_vs_R_H{x}'
                                                for x in ('1a', '1b', '2a', '2b')])]
    e.add('far_mse_improve_cases', int((m3m2.delta_mse_pct > 0).sum()), 'cases', pf,
          'M3_near_far_vs_M2_near all_10 all_oos delta_mse_pct > 0')
    e.add('far_mse_cases', len(m3m2), 'cases', pf, 'M3_near_far_vs_M2_near all_10 all_oos row count')
    e.add('restricted_outperform_cases', int((restricted.delta_mse_pct < 0).sum()), 'cases', pf,
          'four M3-vs-restricted all_10 all_oos comparisons with delta_mse_pct < 0')
    e.add('restricted_cases', len(restricted), 'cases', pf,
          'four M3-vs-restricted all_10 all_oos comparison rows')

    lock = read_json('outputs/day5_signals/locked_strategy_rules.json', root)
    pl = 'outputs/day5_signals/locked_strategy_rules.json'
    e.add('signal_floor_bp', lock['selection_rule']['chosen_floor_bp'], 'bp', pl,
          'selection_rule.chosen_floor_bp')
    e.add('signal_cooldown_s', lock['selection_rule']['cooldown_ms'] / 1000, 'seconds', pl,
          'selection_rule.cooldown_ms / 1000')
    e.add('lock_spread_median_bp', lock['selection_rule']['spread_median_bp'], 'bp', pl,
          'selection_rule.spread_median_bp (Validation selection reference)')
    smoke = read_json('outputs/day5_signals/holdout_schema_smoke_audit.json', root)
    e.add('holdout_causal_rows', smoke['historical_legal_rows'], 'rows',
          'outputs/day5_signals/holdout_schema_smoke_audit.json', 'historical_legal_rows')
    activity = read_csv('outputs/day5_signals/validation_paper_mode_activity.csv', root)
    pa = 'outputs/day5_signals/validation_paper_mode_activity.csv'
    for clock in ('tick', 'time_3s', 'volume_20000'):
        row = exact_one(activity, clock=clock, model='M1_baseline',
                        mode='paper_bidirectional', kappa=0.)
        e.add(f'm1_prediction_p99_{clock}_bp', float(row.prediction_abs_p99_bp), 'bp', pa,
              f'{clock}/M1/paper/kappa=0 prediction_abs_p99_bp')
    e.add('validation_spread_reference_bp', float(exact_one(activity, clock='tick',
          model='M1_baseline', mode='paper_bidirectional', kappa=0.).day1_avg_relative_spread_bp),
          'bp', pa, 'tick/M1/paper/kappa=0 day1_avg_relative_spread_bp')

    a6 = read_json('outputs/day6_execution/day6_acceptance.json', root)
    l1 = read_csv('outputs/day6_execution/l1_timeline_audit.csv', root)
    p6 = 'outputs/day6_execution/day6_acceptance.json'
    e.add('l1_cache_stock_days', a6['cache_stock_days'], 'stock-days', p6, 'cache_stock_days')
    e.add('l1_change_nodes', int(l1.l1_change_nodes.sum()), 'nodes',
          'outputs/day6_execution/l1_timeline_audit.csv', 'sum l1_change_nodes')
    e.add('l1_sample_mismatches', int(l1.snapshot_l1_mismatches.sum()), 'count',
          'outputs/day6_execution/l1_timeline_audit.csv', 'sum snapshot_l1_mismatches')
    e.add('day6_max_ledger_error_yuan', float(a6['ashare_max_ledger_error']), 'CNY', p6,
          'ashare_max_ledger_error')
    paper6 = read_csv('outputs/day6_execution/validation_paper_execution_summary.csv', root)
    pp6 = 'outputs/day6_execution/validation_paper_execution_summary.csv'
    for mode in ('midquote', 'best_bid_ask'):
        sample = paper6[(paper6.clock == 'tick') & (paper6.model == 'M1_baseline') &
                        (paper6.kappa == 0) & (paper6.latency_ms == 0) &
                        (paper6.price_mode == mode)]
        e.add(f'day6_m1_tick_{mode}_cash_yuan', float(sample.daily_cash_pnl.sum()), 'CNY', pp6,
              f'sum tick/M1/kappa=0/0ms/{mode} Validation daily_cash_pnl')

    a7 = read_json('outputs/day7_backtest/day7_acceptance.json', root)
    p7 = 'outputs/day7_backtest/day7_acceptance.json'
    e.add('day7_max_ledger_error_yuan', float(a7['max_ledger_error']), 'CNY', p7, 'max_ledger_error')
    e.add('day7_paper_affected_rows', int(a7['paper_unflattened_rows']), 'rows', p7,
          'paper_unflattened_rows; includes later propagated invalid rows')
    s7 = read_csv('outputs/day7_backtest/holdout_ashare_summary.csv', root)
    ps7 = 'outputs/day7_backtest/holdout_ashare_summary.csv'
    s10 = s7[(s7.window == 'holdout_8d') & (s7.stocks == 10)]
    e.add('day7_negative_configs', int((s10.active_excess_bp < 0).sum()), 'configs', ps7,
          'ten-stock Holdout active_excess_bp < 0')
    e.add('day7_total_configs', len(s10), 'configs', ps7, 'ten-stock Holdout row count')
    stockdays7 = read_csv('outputs/day7_backtest/holdout_ashare_stock_day.csv', root)
    e.add('holdout_days', int(stockdays7.date.nunique()), 'days',
          'outputs/day7_backtest/holdout_ashare_stock_day.csv', 'unique date count')
    for clock in ('tick', 'time_3s', 'volume_20000'):
        group = s10[s10.clock.eq(clock)]
        e.add(f'day7_active_bp_min_{clock}', float(group.active_excess_bp.min()), 'bp', ps7,
              f'{clock} ten-stock Holdout minimum active_excess_bp')
        e.add(f'day7_active_bp_max_{clock}', float(group.active_excess_bp.max()), 'bp', ps7,
              f'{clock} ten-stock Holdout maximum active_excess_bp')
    inc = read_csv('outputs/day7_backtest/holdout_ashare_incremental_value.csv', root)
    pi = 'outputs/day7_backtest/holdout_ashare_incremental_value.csv'
    for clock in ('tick', 'time_3s', 'volume_20000'):
        row = exact_one(inc, window='holdout_8d', clock=clock, variant='0ms',
                        stocks=10, comparison='M3-M2')
        e.add(f'day7_m3m2_0ms_{clock}_bp', float(row.incremental_active_bp), 'bp', pi,
              f'{clock}/0ms/ten-stock M3-M2 incremental_active_bp')
    paper7 = read_csv('outputs/day7_backtest/holdout_paper_absolute_summary.csv', root)
    pp7 = 'outputs/day7_backtest/holdout_paper_absolute_summary.csv'
    pcohort = paper7[(paper7.clock == 'tick') & (paper7.model == 'M3_near_far') &
                     (paper7.kappa == 0)]
    variants = ('midquote_0ms', 'best_bid_ask_0ms', 'delayed_500ms')
    common = set.intersection(*(set(pcohort[(pcohort.variant == variant) &
                                            (pcohort.complete_cash_flow)].symbol)
                                for variant in variants))
    e.add('paper_common_stocks', len(common), 'stocks', pp7,
          'intersection of complete tick/M3/kappa=0 stocks across three variants')
    for variant in variants:
        rows = pcohort[(pcohort.variant == variant) & pcohort.symbol.isin(common)]
        e.add(f'paper_tick_m3_{variant}_cash_yuan', float(rows.cash_flow_yuan.sum()), 'CNY', pp7,
              f'sum tick/M3/kappa=0/{variant} complete common-stock cash_flow_yuan')

    a8 = read_json('outputs/day8_stress_audit/day8_acceptance.json', root)
    p8 = 'outputs/day8_stress_audit/day8_acceptance.json'
    e.add('day8_scenarios', a8['scenarios'], 'scenarios', p8, 'scenarios')
    e.add('day8_stock_day_rows', a8['stock_day_rows'], 'rows', p8, 'stock_day_rows')
    e.add('day8_max_ledger_error_yuan', float(a8['max_ledger_error']), 'CNY', p8, 'max_ledger_error')
    e.add('day8_day7_reconcile_error', float(a8['day7_max_reconciliation_error']),
          'CNY or bp', p8, 'day7_max_reconciliation_error')
    s8 = read_csv('outputs/day8_stress_audit/stress_test_summary.csv', root)
    ps8 = 'outputs/day8_stress_audit/stress_test_summary.csv'
    main8 = s8[s8.stocks == 10]
    zero_fee = main8[main8.scenario == 'S1_bba_zero_fee']
    e.add('s1_zero_fee_negative_configs', int((zero_fee.active_excess_bp < 0).sum()), 'configs', ps8,
          'S1 ten-stock active_excess_bp < 0')
    e.add('s1_zero_fee_configs', len(zero_fee), 'configs', ps8, 'S1 ten-stock row count')
    retail = main8[(main8.scenario == 'S8_retail_min5') & (main8.model == 'M3_near_far')]
    e.add('s8_m3_min_active_bp', float(retail.active_excess_bp.min()), 'bp', ps8,
          'S8 M3 ten-stock minimum across clocks')
    e.add('s8_m3_max_active_bp', float(retail.active_excess_bp.max()), 'bp', ps8,
          'S8 M3 ten-stock maximum across clocks')
    for clock in ('tick', 'time_3s'):
        for scenario in ('S0_mid_zero_fee', 'S1_bba_zero_fee', 'S2_inst_0ms',
                         'S4_inst_500ms', 'S8_retail_min5'):
            row = exact_one(main8, scenario=scenario, clock=clock, model='M3_near_far')
            e.add(f'stress_m3_{clock}_{scenario}_bp', float(row.active_excess_bp), 'bp', ps8,
                  f'{clock}/M3/{scenario}/ten-stock active_excess_bp')
    failure = read_csv('outputs/day8_stress_audit/failure_modes_audit.csv', root)
    pf8 = 'outputs/day8_stress_audit/failure_modes_audit.csv'
    for scenario in ('S3_inst_100ms', 'S9_l1_part25'):
        e.add(f'{scenario}_l1_rejections', int(failure[failure.scenario == scenario]
              .REJECTED_INSUFFICIENT_L1_QTY.sum()), 'rejections', pf8,
              f'sum {scenario} REJECTED_INSUFFICIENT_L1_QTY')
    stock = read_csv('outputs/day8_stress_audit/stock_concentration_audit.csv', root)
    pst = 'outputs/day8_stress_audit/stock_concentration_audit.csv'
    st = stock[(stock.scenario == 'S2_inst_0ms') & (stock.clock == 'tick') &
               (stock.model == 'M3_near_far')]
    e.add('tick_m3_zero_fill_stocks', int(st.fills.eq(0).sum()), 'stocks', pst,
          'S2/tick/M3 stocks with fills=0')
    for symbol in ('600008', '600010'):
        row = exact_one(st, symbol=f'SSE.STK.{symbol}')
        e.add(f'tick_m3_{symbol}_net_yuan', float(row.net_active_pnl_yuan), 'CNY', pst,
              f'S2/tick/M3/{symbol} net_active_pnl_yuan')
    e.add('tick_m3_pred_p99_below_spread_stocks', int((st.holdout_p99_abs_prediction_bp <
          st.mean_relative_spread_bp).sum()), 'stocks', pst,
          'S2/tick/M3 stocks with Holdout prediction P99 below average relative spread')
    session = read_csv('outputs/day8_stress_audit/session_and_eod_attribution.csv', root)
    pss = 'outputs/day8_stress_audit/session_and_eod_attribution.csv'
    eod = exact_one(session, scenario='S2_inst_0ms', clock='tick', model='M3_near_far',
                    bucket='EOD_RESTORE')
    e.add('tick_m3_eod_net_yuan', float(eod.net_contribution_yuan), 'CNY', pss,
          'S2/tick/M3/EOD_RESTORE net_contribution_yuan')
    e.add('tick_m3_eod_fills', int(eod.fills), 'fills', pss, 'S2/tick/M3/EOD_RESTORE fills')
    fjson = read_json('outputs/day8_stress_audit/failure_modes_audit.json', root)
    pj = 'outputs/day8_stress_audit/failure_modes_audit.json'
    for key in ('paper_600010_trigger_total', 'paper_600010_propagated_invalid_total',
                'paper_600010_affected_total'):
        e.add(key, fjson[key], 'stock-case-days', pj, key)
    coverage = fjson['day4_prediction_coverage_2026_09_11']
    for clock in ('tick', 'time_3s', 'volume_20000'):
        e.add(f'600010_0911_afternoon_rows_{clock}', coverage[clock]['afternoon_rows'],
              'rows', pj, f'day4_prediction_coverage_2026_09_11.{clock}.afternoon_rows')
        e.add(f'600010_0911_last_timestamp_{clock}', coverage[clock]['last_prediction_timestamp'],
              'timestamp', pj, f'day4_prediction_coverage_2026_09_11.{clock}.last_prediction_timestamp')
    if (e.value('day7_total_configs') != 27 or e.value('day7_negative_configs') != 27 or
            e.value('far_mse_cases') != 8 or e.value('restricted_cases') != 32 or
            e.value('s1_zero_fee_configs') != 9 or
            e.value('paper_600010_trigger_total') + e.value('paper_600010_propagated_invalid_total')
            != e.value('paper_600010_affected_total')):
        raise AssertionError('Cross-stage denominators or failure accounting differ')
    if e.value('day7_paper_affected_rows') != e.value('paper_600010_affected_total'):
        raise AssertionError('Day7/Day8 paper invalidity totals disagree')
    if (abs(e.value('table1_mean_stock_spread_bp') - e.value('validation_spread_reference_bp')) >= 1e-10 or
            abs(e.value('table1_median_stock_spread_bp') - e.value('lock_spread_median_bp')) >= 1e-10):
        raise AssertionError('Table1 spread summary and Day5 selection reference differ')
    if e.value('h2_bonferroni_max_p') >= .05:
        raise AssertionError('H2 Bonferroni summary no longer fully significant')
    for clock, variant in (('tick', '0ms'), ('time_3s', '0ms'), ('volume_20000', '0ms')):
        for model in ('M1_baseline', 'M2_near', 'M3_near_far'):
            old = exact_one(s10, clock=clock, model=model, variant=variant)
            newer = exact_one(main8, clock=clock, model=model, scenario='S2_inst_0ms')
            if abs(old.active_excess_bp - newer.active_excess_bp) >= 1e-10 or old.fills != newer.fills:
                raise AssertionError('Day7/Day8 base portfolio mismatch')
    return e


def verify_registry_sources(registry: dict, root: Path = ROOT):
    if not registry.get('metrics'):
        raise AssertionError('Empty evidence registry')
    for key, record in registry['metrics'].items():
        source = root / record['source']
        if not source.is_file() or sha256(source) != record['source_sha256']:
            raise AssertionError(f'Evidence source changed: {key}')


def make_summary_figure(e: Evidence, folder: Path = OUT / 'figures') -> Path:
    """Read chart data directly from frozen CSVs; registry values are cross-checks."""
    robustness = read_csv('outputs/day3_robustness/robustness_master_summary.csv', e.root)
    forecast = read_csv('outputs/day4_forecast/far_level_incremental_value.csv', e.root)
    stress = read_csv('outputs/day8_stress_audit/stress_test_summary.csv', e.root)
    h2 = np.r_[robustness.h2_ask_rej_rate, robustness.h2_bid_rej_rate]
    cohort = forecast[(forecast.universe == 'all_10') &
                      (forecast.split_slice == 'all_oos') &
                      (forecast.comparison == 'M3_near_far_vs_M2_near')]
    values = [100 * float(np.min(h2)), 100 * float(np.max(h2)),
              100 * float((cohort.delta_mse_pct > 0).mean())]
    if (not np.isclose(values[0] / 100, e.value('h2_rejection_min')) or
            not np.isclose(values[1] / 100, e.value('h2_rejection_max')) or
            int((cohort.delta_mse_pct > 0).sum()) != e.value('far_mse_improve_cases')):
        raise AssertionError('Figure left panel differs from evidence registry')
    steps = ('S0_mid_zero_fee', 'S1_bba_zero_fee', 'S2_inst_0ms',
             'S4_inst_500ms', 'S8_retail_min5')
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.7), gridspec_kw={'width_ratios': [1, 1.35]})
    ax = axes[0]
    ax.bar(range(3), values, color=('#4077a8', '#6ca0b7', '#d46b4b'))
    ax.set_xticks(range(3), ['H2 min\nDay 3', 'H2 max\nDay 3', 'M3>M2 MSE\nDay 4'])
    ax.set_ylim(0, 110)
    ax.set_ylabel('Percent (%)')
    for i, value in enumerate(values):
        ax.text(i, value + 2, f'{value:.1f}%', ha='center', fontsize=9)
    ax.set_title('In-sample structure vs out-of-sample gain')
    ax.text(.02, .02, 'Different denominators: stock rejection vs forecast cases',
            transform=ax.transAxes, fontsize=8, color='#555555')
    ax.grid(axis='y', alpha=.2)

    ax = axes[1]
    for clock, color in (('tick', '#3564a1'), ('time_3s', '#d76b32')):
        part = stress[(stress.stocks == 10) & (stress.model == 'M3_near_far') &
                      (stress.clock == clock)].set_index('scenario')
        points = part.loc[list(steps), 'active_excess_bp'].to_numpy(dtype=float)
        for scenario, value in zip(steps, points):
            if not np.isclose(value, e.value(f'stress_m3_{clock}_{scenario}_bp')):
                raise AssertionError('Figure right panel differs from evidence registry')
        ax.plot(range(len(steps)), points, marker='o', linewidth=2, label=clock, color=color)
    ax.axhline(0, color='black', linewidth=.8, linestyle='--')
    ax.set_xticks(range(len(steps)), ['S0\nmid', 'S1\nBBA', 'S2\ninst',
                                      'S4\n500ms', 'S8\nretail ¥5'])
    ax.set_ylabel('Net active excess vs passive hold (bp)')
    ax.set_title('From frictionless quote to executable A-share costs')
    ax.grid(axis='y', alpha=.2)
    ax.legend()
    fig.suptitle('Research arc: H2 is not a deployable trading edge')
    fig.tight_layout()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'fig_summary_research_arc.png'
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def executive_summary(e: Evidence, stages: list[dict]) -> str:
    v = e.value
    return f'''# 项目最终执行摘要：订单簿结构有差异，不等于策略有超额收益

**一句话结论**：A 股近端与远端订单簿在样本内呈现稳健动态差异（H2），但这一差异没有稳定转化为样本外远端预测增益；按可执行买卖价和费用计入后，锁定的 A 股主动策略全部跑输同本金、同底仓的被动持有。

## 从“论文复现”到“经济可行性审计”

| 阶段 | 原先能回答什么 | 现在新增的可核验证据 |
|---|---|---|
| 数据与模型 | 能重建盘口、估计 VAR 和论文式 H1–H3 | Table 1、稳定性、持久性、分段和稳健性诊断均有机器验收；{v('snapshots'):,} 条快照，最优报价无效 {v('invalid_best_quotes')} 条。 |
| 预测 | 样本内系数是否显著 | 按过去 {v('rolling_train_days')} 个交易日训练、逐日向前预测；远端 M3 相对近端 M2 的整体 MSE 改善仅 {v('far_mse_improve_cases')}/{v('far_mse_cases')}。 |
| 交易 | 预测方向看似有用 | 冻结信号、T+1 账户与延迟盘口查价，在 {v('holdout_days')} 日 Holdout 上检验；{v('day7_negative_configs')}/{v('day7_total_configs')} 个主档配置净主动超额为负。 |
| 摩擦与失效 | 缺少策略为何失效的归因 | {v('day8_scenarios')} 种预设摩擦场景、五时段归因及输入覆盖审计，明确价差、最低佣金、零成交和尾盘平仓缺口。 |

## 最核心的实证与策略结论

1. **统计显著不等于收益**。{v('robustness_specs')} 组稳健性中 H2 高低档动态差异拒绝率为 {v('h2_rejection_min'):.1%}–{v('h2_rejection_max'):.0%}，且 H2 的最大 Bonferroni 校正 p 值仍低于显著性阈值；H3 反转拒绝率却从 {v('h3_rejection_min'):.0%} 到 {v('h3_rejection_max'):.0%} 不等。[证据](../day3_robustness/robustness_master_summary.csv)
2. **远端没有稳定预测增量**。M1 在逐笔、三秒、量条选定原生口径的样本外 R² 分别为 {v('m1_oos_r2_tick'):.2%}、{v('m1_oos_r2_time_3s'):.2%}、{v('m1_oos_r2_volume_20000'):.2%}，但 M3 相对 M2 整体 MSE 改善仅 {v('far_mse_improve_cases')}/{v('far_mse_cases')}；受限模型优于无约束 M3 为 {v('restricted_outperform_cases')}/{v('restricted_cases')}。[证据](../day4_forecast/far_level_incremental_value.csv)
3. **可执行价格吞噬理论收益**。Validation 的逐笔 M1、κ=0 理论中间价现金流 {v('day6_m1_tick_midquote_cash_yuan'):+.2f} 元，改用买一/卖一为 {v('day6_m1_tick_best_bid_ask_cash_yuan'):+.2f} 元。Holdout 论文账户 M3、κ=0 的共同完整 {v('paper_common_stocks')} 股，三种价格/延迟口径依次为 {v('paper_tick_m3_midquote_0ms_cash_yuan'):+.2f}、{v('paper_tick_m3_best_bid_ask_0ms_cash_yuan'):+.2f}、{v('paper_tick_m3_delayed_500ms_cash_yuan'):+.2f} 元；论文双向一股账户不能解释为 A 股实盘 ROI。[证据](../day7_backtest/holdout_paper_absolute_summary.csv)
4. **主档不能凭挑选时钟包装盈利**。Holdout {v('day7_total_configs')} 个配置全部负超额；逐笔、三秒、量条各自范围为 {v('day7_active_bp_min_tick'):.2f} 至 {v('day7_active_bp_max_tick'):.2f}、{v('day7_active_bp_min_time_3s'):.2f} 至 {v('day7_active_bp_max_time_3s'):.2f}、{v('day7_active_bp_min_volume_20000'):.2f} 至 {v('day7_active_bp_max_volume_20000'):.2f} bp。三时钟 M3−M2 的零延迟经济增量也均为负。[证据](../day7_backtest/holdout_ashare_summary.csv)
5. **摩擦与覆盖缺口都是实质边界**。零显式费用仍按买一/卖一成交时，{v('s1_zero_fee_negative_configs')}/{v('s1_zero_fee_configs')} 个配置负超额；散户最低佣金情景下 M3 为 {v('s8_m3_min_active_bp'):.2f} 至 {v('s8_m3_max_active_bp'):.2f} bp。逐笔 M3 有 {v('tick_m3_zero_fill_stocks')}/{v('stocks')} 股零成交；600010 的论文账户于预测仅到 {v('600010_0911_last_timestamp_tick')} 的那天首次出现 {v('paper_600010_trigger_total')} 条未平仓配置，另有 {v('paper_600010_propagated_invalid_total')} 条后续连锁无效，不能写成重复 L1 拒单。[证据](../day8_stress_audit/failure_modes_audit.json)

## 边界和下一步

这段 Holdout 是**已观察月份中的样本切分，非新月份盲测**；交易日和股票数量有限。可见 L1 参与率不是实际排队成交保证，未建模真实队列位置、撤单竞争与冲击成本；600010 在上述日期有下午预测覆盖缺口。样本内 H2、德国论文的结构性结论与中国市场可盈利性必须分开表述。后续方向：用全新月份严格盲测并预注册正则化/非线性模型；转向被动限价做市与撤单防逆向选择；若面向已有机构调仓需求，则以智能拆单执行降本而非预测绝对收益为目标。

本摘要由[证据登记表](master_evidence_registry.json)生成，所有数字及源文件指纹可追溯；总览图见 `figures/fig_summary_research_arc.png`。
'''


FIGURES = {
    'day7_active': 'outputs/day7_backtest/figures/fig1_holdout_ashare_active_excess.png',
    'day7_paper': 'outputs/day7_backtest/figures/fig2_holdout_paper_friction_erosion.png',
    'day7_path': 'outputs/day7_backtest/figures/fig3_holdout_cumulative_excess_curve.png',
    'day8_ladder': 'outputs/day8_stress_audit/figures/fig1_stress_friction_ladder.png',
    'day8_concentration': 'outputs/day8_stress_audit/figures/fig2_stock_and_session_attribution.png',
    'day9_arc': 'outputs/day9_final/figures/fig_summary_research_arc.png',
}


def mentor_outline(e: Evidence) -> str:
    v = e.value
    pages = [
        ('研究问题与结论',
         ['近端/远端盘口信息是否会改变 A 股短期价格，以及这种差异能否交易。',
          f"样本内 H2 稳健，但远端样本外 MSE 改善 {v('far_mse_improve_cases')}/{v('far_mse_cases')}，主档净超额 {v('day7_negative_configs')}/{v('day7_total_configs')} 为负。"],
         ['day9_arc'], '这是因子还是策略？——先做特征和预测检验，再把锁定信号接入账户；统计因子不自动等于可盈利策略。'),
        ('原论文与 A 股可比边界',
         ['保留论文的近端/远端形状和 H1/H2/H3 检验，但交易制度和撮合可行性不同。',
          '论文双向一股模式只作结构对照，A 股主结论由 T+1 账户给出。'],
         ['day7_paper'], '德国原论文自己赚钱吗？——本文复现其结构与条件回归，不把原论文统计结果解读为已经证明的可交易利润。'),
        ('数据、重建与质量底座',
         [f"{v('stocks')} 股、{v('trading_days')} 日、{v('snapshots'):,} 条快照；最优报价无效 {v('invalid_best_quotes')} 条。",
          f"600010 的 20 档不全率 {v('600010_incomplete_20lvl_rate'):.2%}，集中于 {v('600010_incomplete_days')} 日；不伪造远档。"],
         ['day9_arc'], '为什么保留 600010？——主样本不事后删股，同时报告完整深度敏感性和执行覆盖例外。'),
        ('样本内论文假设与诊断',
         [f"{v('robustness_specs')} 组稳健性中 H2 拒绝率 {v('h2_rejection_min'):.1%}–{v('h2_rejection_max'):.0%}。",
          f"伴随矩阵稳定 {v('stable_var_systems')}/{v('total_var_systems')}，但斜率 ACF(1) 最多 {v('slope_acf1_max'):.4f}，提示持久性。"],
         ['day9_arc'], '为什么 H2 显著却未必能预测？——条件动态系数差异与独立样本预测增益是两个不同检验。'),
        ('滚动样本外协议',
         [f"每次仅用此前 {v('rolling_train_days')} 个交易日，{v('estimable_windows')}/{v('rolling_windows')} 个滚动窗口可估计。",
          f"{v('native_prediction_rows'):,} 行因果预测中，未来标签缺失的 {v('missing_future_label_rows')} 行仍保留供交易信号使用。"],
         ['day9_arc'], f"为什么只用 {v('rolling_train_days')} 天滚动窗口？——这是事前统一协议，控制训练历史长度并严格排除测试日及未来数据；并非对 Holdout 调参。"),
        ('远端的样本外增量',
         [f"M3 相对 M2 整体 MSE 改善仅 {v('far_mse_improve_cases')}/{v('far_mse_cases')}。",
          f"受限模型优于无约束 M3 为 {v('restricted_outperform_cases')}/{v('restricted_cases')}，更复杂并不自动更准。"],
         ['day9_arc'], '为什么训练 R² 或显著系数不够？——真正的问题是新时点误差是否下降；比较采用相同样本和目标。'),
        ('冻结信号与可执行账户',
         [f"Validation 锁定门槛 {v('signal_floor_bp')} bp、冷却 {v('signal_cooldown_s'):.0f} 秒；Holdout 决策只用 {v('holdout_causal_rows'):,} 行因果输入。",
          f"Day 6 L1 缓存覆盖 {v('l1_cache_stock_days')} 个股票日、{v('l1_change_nodes'):,} 节点，抽检不符 {v('l1_sample_mismatches')}。"],
         ['day7_active'], '为什么不能调低门槛？——门槛已在 Validation 按锁规则确定，看到 Holdout 结果后再改会泄露评估集。'),
        ('一次性 Holdout：主档经济结果',
         [f"{v('holdout_days')} 日里 {v('day7_negative_configs')}/{v('day7_total_configs')} 个十股配置净主动超额为负。",
          f"零延迟 M3−M2：逐笔 {v('day7_m3m2_0ms_tick_bp'):+.3f}、三秒 {v('day7_m3m2_0ms_time_3s_bp'):+.3f}、量条 {v('day7_m3m2_0ms_volume_20000_bp'):+.3f} bp。"],
         ['day7_active', 'day7_path'], '这是独立盲测吗？——不是，月份此前已被研究者观察；只可称已观察月份内的探索性 Holdout。'),
        ('论文模式的摩擦与失真',
         [f"共同完整 {v('paper_common_stocks')} 股的逐笔 M3 理论现金流，从中间价 {v('paper_tick_m3_midquote_0ms_cash_yuan'):+.2f} 元降为买卖价 {v('paper_tick_m3_best_bid_ask_0ms_cash_yuan'):+.2f} 元。",
          '论文模式允许双向一股，日收益并非按实盘净资产归一化。'],
         ['day7_paper'], '为何不看正的中间价结果？——中间价不是可直接成交的价格；应先过价差、税费、延迟和账户约束。'),
        ('压力测试：摩擦主杀手',
         [f"零费用但按买卖价执行，{v('s1_zero_fee_negative_configs')}/{v('s1_zero_fee_configs')} 个组合仍为负。",
          f"M3 的散户最低佣金情景净超额为 {v('s8_m3_min_active_bp'):.2f} 至 {v('s8_m3_max_active_bp'):.2f} bp。"],
         ['day8_ladder'], '为何不选表现更好的延迟？——延迟会改变整条成交路径；压力情景不是可回头优化的参数网格。'),
        ('集中度、输入覆盖与结项',
         [f"逐笔 M3 有 {v('tick_m3_zero_fill_stocks')}/{v('stocks')} 股零成交；尾盘还原盯市净贡献 {v('tick_m3_eod_net_yuan'):.2f} 元。",
          f"600010 首次未平仓 {v('paper_600010_trigger_total')} 条，后续连锁无效 {v('paper_600010_propagated_invalid_total')} 条；其预测在 {v('600010_0911_last_timestamp_tick')} 截止，下午记录为 {v('600010_0911_afternoon_rows_tick')}。"],
         ['day8_concentration', 'day9_arc'], '为什么七股没成交？——锁定门槛与风控使信号稀疏，零成交要如实计为零超额，不可改门槛制造交易。'),
    ]
    lines = ['# 导师汇报逐页脚本（素材均为现成产物）', '',
             '口径：已观察月份内的探索性 Holdout，不是独立新月份盲测；所有数值由证据登记表自动注入。', '']
    for number, (title, points, images, question) in enumerate(pages, 1):
        lines += [f'## 第 {number} 页｜{title}', '',
                  f'- 核心观点：{points[0]}', f'- 补充说明：{points[1]}',
                  '- 可贴素材：' + '；'.join(f'`{FIGURES[name]}`' for name in images),
                  f'- 追问备忘：{question}', '']
    for path in FIGURES.values():
        if not (e.root / path).is_file():
            raise AssertionError(f'Missing presentation figure: {path}')
    return '\n'.join(lines)


ROLE_OVERRIDES = {
    'src/strategy/signals.py': '冻结的双模式信号状态机与因果字段选择。',
    'src/strategy/config.py': '信号规则的结构化、可校验配置。',
    'src/strategy/quotes.py': '即时与延迟盘口查价、L1 时间线。',
    'src/strategy/accounting.py': 'A 股 T+1 与论文账户、费用和被动持有基准。',
    'src/strategy/execution.py': '意图到可见报价、成交与账本的执行引擎。',
    'src/strategy/backtest.py': '锁定 Holdout 的逐股票日回测与组合汇总。',
    'src/strategy/stress_audit.py': '预设摩擦情景、集中度与时段归因。',
    'scripts/run_day9_synthesis.py': '只读汇总 Day 1–8；生成证据、图、导师文档并复核冻结文件。',
    'tests/test_day9_synthesis.py': '最终综合验收、引用、边界与总览图的人工夹具测试。',
}


def file_role(relative: str, root: Path = ROOT) -> str:
    if relative in ROLE_OVERRIDES:
        return ROLE_OVERRIDES[relative]
    path = root / relative
    if path.suffix == '.py':
        try:
            doc = ast.get_docstring(ast.parse(path.read_text(encoding='utf-8')))
        except (SyntaxError, UnicodeError):
            doc = None
        if doc:
            return doc.splitlines()[0].strip().replace('|', '｜')
    if relative.startswith('tests/'):
        return '对应模块的单元测试与边界回归检查。'
    if path.suffix == '.json':
        return '结构化配置、验收或审计证据。'
    if path.suffix == '.csv':
        return '可复核汇总或逐项指标表。'
    if path.suffix == '.md':
        return '方法、发现或交接说明。'
    if path.suffix == '.log':
        return '历史单元测试日志。'
    return '项目输入或运行产物；具体格式见对应脚本。'


def artifact_index(e: Evidence, stages: list[dict]) -> str:
    lines = ['# 项目产物导航与只读复验', '',
             '从 `lob-reproduction/` 目录执行以下命令。Day 9 汇总只读取既有结果；不重新估计、不重跑回测。', '',
             '## 代码职责', '',
             '| 文件 | 职责 |', '|---|---|']
    for stem in ('src', 'src/strategy', 'scripts', 'tests'):
        files = sorted(p for p in (e.root / stem).glob('*.py') if p.is_file())
        for path in files:
            rel = path.relative_to(e.root).as_posix()
            lines.append(f'| `{rel}` | {file_role(rel, e.root)} |')
    lines += ['', '## Day 1–9 产物导航', '',
              '所有历史目录在 Day 9 汇总中只读。大体量逐股票日缓存仅列目录，不逐一列每份数据文件。', '']
    for item in stages:
        folder = e.root / 'outputs' / item['stage']
        lines += [f"### Day {item['day']} · `outputs/{item['stage']}/`", '',
                  '| 文件/子目录 | 职责 |', '|---|---|']
        for path in sorted(folder.iterdir()):
            rel = path.relative_to(e.root).as_posix()
            if path.is_dir():
                lines.append(f'| `{rel}/` | {"图表" if path.name == "figures" else "按股票日或实验分组的中间文件/检查点"}；只读保留。 |')
            elif path.is_file():
                lines.append(f'| `{rel}` | {file_role(rel, e.root)} |')
        lines.append('')
    lines += ['### Day 9 · `outputs/day9_final/`', '',
              '| 文件/子目录 | 职责 |', '|---|---|',
              '| `frozen_pre_day9_manifest.json` | 启动前数据/历史结果 SHA-256 冻结清单。 |',
              '| `master_evidence_registry.json` | 指标数值、来源文件、计算式和来源哈希。 |',
              '| `master_metrics_table.csv` | 可筛选的总指标长表。 |',
              '| `FINAL_EXECUTIVE_SUMMARY.md` | 导师一页纸结论与边界。 |',
              '| `MENTOR_PRESENTATION_OUTLINE.md` | 逐页汇报讲稿、素材索引和追问备忘。 |',
              '| `PROJECT_ARTIFACT_INDEX.md` | 本文件。 |',
              '| `figures/fig_summary_research_arc.png` | 样本内/外落差和执行摩擦总览图。 |',
              '| `historical_integrity.json` | 历史文件与原 Day 1 基线复核结果。 |',
              '| `unit_tests.log` | 全量单元测试日志。 |',
              '| `day9_acceptance.json` | 最终验收状态。 |', '',
              '## 一键只读复验', '',
              '环境：Python 与既有 `requirements.txt`；不新增第三方包。', '',
              '```powershell',
              'cd lob-reproduction',
              'python -B -m pip check',
              'python -B scripts/run_day9_synthesis.py --verify-only',
              'python -B -m unittest discover -s tests -q',
              '```', '',
              '第一条核对环境依赖；第二条重新核验 Day 1–8 验收、证据来源哈希、Day 9 交付物与冻结清单，**不产生新的研究结果**；第三条只运行人工夹具与逻辑单元测试。',
              '如需重新生成 Day 9 文档和图表，可运行 `python -B scripts/run_day9_synthesis.py`；它只重读历史文件并覆盖 Day 9 自己的产物，不执行任何 Day 1–8 流水线。',
              '不运行旧日的提取、估计、预测、信号或回测入口；原始数据与历史产物保持冻结。', '']
    return '\n'.join(lines)


def write_json(path: Path, payload: dict):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding='utf-8')


def freeze_existing() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding='utf-8'))
    paths = sorted(p for stem in ('data/raw', 'data/processed', 'outputs')
                   for p in (ROOT / stem).rglob('*') if p.is_file()
                   and not p.is_relative_to(OUT))
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
                'scope': 'Pre-Day9 data and outputs, excluding outputs/day9_final',
                'files': [fingerprint(p) for p in paths],
                'frozen_source_sha256': {name: sha256(ROOT / name) for name in FROZEN_SOURCES}}
    write_json(MANIFEST, manifest)
    return manifest


def verify_integrity(manifest: dict, write_report: bool = True) -> dict:
    current = {p.relative_to(ROOT).as_posix(): p
               for stem in ('data/raw', 'data/processed', 'outputs')
               for p in (ROOT / stem).rglob('*') if p.is_file()
               and not p.is_relative_to(OUT)}
    changed, missing = [], []
    for entry in manifest['files']:
        path = current.pop(entry['path'], None)
        if path is None:
            missing.append(entry['path'])
        elif fingerprint(path) != entry:
            changed.append(entry['path'])
    sources = [name for name, expected in manifest['frozen_source_sha256'].items()
               if sha256(ROOT / name) != expected]
    baseline = json.loads((ROOT / 'outputs/day1_audit/frozen_baseline_manifest.json').read_text(encoding='utf-8'))
    baseline_changed = [entry['path'] for entry in baseline['protected_artifacts']
                        if not (ROOT / entry['path']).exists()
                        or fingerprint(ROOT / entry['path']) != entry]
    result = {'passed': not (changed or missing or current or sources or baseline_changed),
              'files_verified': len(manifest['files']),
              'baseline_files_verified': len(baseline['protected_artifacts']),
              'changed': changed, 'missing': missing, 'unexpected_new': sorted(current),
              'frozen_source_changed': sources, 'day1_baseline_changed': baseline_changed}
    if write_report:
        write_json(OUT / 'historical_integrity.json', result)
    if not result['passed']:
        raise AssertionError(result)
    return result


REQUIRED_FINAL = ('FINAL_EXECUTIVE_SUMMARY.md', 'MENTOR_PRESENTATION_OUTLINE.md',
                  'PROJECT_ARTIFACT_INDEX.md', 'master_evidence_registry.json',
                  'master_metrics_table.csv', 'figures/fig_summary_research_arc.png')


def check_final_delivery(out: Path = OUT, root: Path = ROOT):
    for name in REQUIRED_FINAL:
        path = out / name
        if not path.is_file() or path.stat().st_size == 0:
            raise AssertionError(f'Missing or empty Day 9 deliverable: {path}')
    summary = (out / 'FINAL_EXECUTIVE_SUMMARY.md').read_text(encoding='utf-8')
    if not all(x in summary for x in ('已观察月份', '非新月份盲测', '600010', '覆盖缺口')):
        raise AssertionError('Executive summary omits a material boundary')
    if re.search(r'\b(?:TBD|XX|TODO)\b', summary):
        raise AssertionError('Executive summary contains a placeholder')
    outline = (out / 'MENTOR_PRESENTATION_OUTLINE.md').read_text(encoding='utf-8')
    references = re.findall(r'`(outputs/[^`]+\.png)`', outline)
    if not set(FIGURES.values()).issubset(references):
        raise AssertionError('Mentor outline omits required figure(s)')
    missing = [p for p in references if not (root / p).is_file()]
    if missing:
        raise AssertionError(f'Figure references broken: {missing}')
    with (out / 'figures/fig_summary_research_arc.png').open('rb') as handle:
        if handle.read(8) != b'\x89PNG\r\n\x1a\n':
            raise AssertionError('Summary figure is not PNG')
    return references


def run_synthesis():
    manifest = freeze_existing()
    stages = verify_stage_chain()
    e = collect_evidence()
    max_ledger_error = max(e.value(f'day{day}_max_ledger_error_yuan') for day in (6, 7, 8))
    if max_ledger_error >= 1e-8:
        raise AssertionError('Ledger reconciliation exceeds tolerance')
    registry = {'generated_utc': datetime.now(timezone.utc).isoformat(),
                'scope': 'Day 1–8 landed CSV/JSON only; no new model or backtest',
                'stages': stages, 'metrics': e.items}
    verify_registry_sources(registry)
    write_json(OUT / 'master_evidence_registry.json', registry)
    e.frame().to_csv(OUT / 'master_metrics_table.csv', index=False, encoding='utf-8-sig')
    make_summary_figure(e)
    (OUT / 'FINAL_EXECUTIVE_SUMMARY.md').write_text(executive_summary(e, stages), encoding='utf-8')
    (OUT / 'MENTOR_PRESENTATION_OUTLINE.md').write_text(mentor_outline(e), encoding='utf-8')
    (OUT / 'PROJECT_ARTIFACT_INDEX.md').write_text(artifact_index(e, stages), encoding='utf-8')
    references = check_final_delivery()
    result = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover',
                             '-s', 'tests', '-q'], cwd=ROOT, capture_output=True,
                            text=True, encoding='utf-8', errors='replace')
    log = result.stdout + result.stderr
    (OUT / 'unit_tests.log').write_text(log, encoding='utf-8')
    if result.returncode or not re.search(r'(?m)^OK\s*$', log):
        raise AssertionError(f'Full unit suite failed: {log[-2000:]}')
    tests = re.findall(r'Ran\s+(\d+)\s+tests?\s+in\s+', log)
    integrity = verify_integrity(manifest)
    acceptance = {'passed': True, 'day': 9, 'prior_stages_passed': len(stages),
                  'prior_test_count': stages[-1]['tests_passed'],
                  'unit_tests': int(tests[-1]), 'unit_test_exit_code': result.returncode,
                  'registry_metrics': len(e.items), 'figure_references_checked': len(references),
                  'ledger_error_yuan': max_ledger_error,
                  'frozen_files_verified': integrity['files_verified'],
                  'baseline_files_verified': integrity['baseline_files_verified'],
                  'historical_integrity_passed': integrity['passed']}
    write_json(OUT / 'day9_acceptance.json', acceptance)
    print(json.dumps(acceptance, ensure_ascii=False, indent=2))


def verify_only():
    if not MANIFEST.is_file():
        raise AssertionError('Day 9 freeze manifest missing')
    manifest = read_json('outputs/day9_final/frozen_pre_day9_manifest.json')
    stages = verify_stage_chain()
    acceptance = read_json('outputs/day9_final/day9_acceptance.json')
    registry = read_json('outputs/day9_final/master_evidence_registry.json')
    verify_registry_sources(registry)
    fresh = collect_evidence()
    if registry['metrics'] != fresh.items or not acceptance.get('passed'):
        raise AssertionError('Day 9 registry or acceptance differs from source')
    check_final_delivery()
    integrity = verify_integrity(manifest, write_report=False)
    if acceptance['prior_stages_passed'] != len(stages) or not integrity['passed']:
        raise AssertionError('Day 9 final verification failed')
    print('Day 9 read-only verification passed')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze-only', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if args.freeze_only:
        manifest = freeze_existing()
        print(f"Frozen {len(manifest['files'])} pre-Day9 files")
    elif args.verify_only:
        verify_only()
    else:
        run_synthesis()
