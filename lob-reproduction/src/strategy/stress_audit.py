"""Day 8: predeclared execution-friction scenarios and conservative attribution."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .accounting import ExecutionCostConfig
from .backtest import ASHARE_MODELS, HOLDOUT_DATES
from .config import SignalRuleConfig
from .execution import ExecutionSettings, run_execution_day


@dataclass(frozen=True)
class Scenario:
    name: str
    costs: ExecutionCostConfig
    settings: ExecutionSettings


SCENARIOS = (
    Scenario('S0_mid_zero_fee', ExecutionCostConfig.paper('midquote'), ExecutionSettings()),
    Scenario('S1_bba_zero_fee', ExecutionCostConfig.paper('best_bid_ask'), ExecutionSettings()),
    Scenario('S2_inst_0ms', ExecutionCostConfig(), ExecutionSettings()),
    Scenario('S3_inst_100ms', ExecutionCostConfig(), ExecutionSettings(100)),
    Scenario('S4_inst_500ms', ExecutionCostConfig(), ExecutionSettings(500)),
    Scenario('S5_inst_1000ms', ExecutionCostConfig(), ExecutionSettings(1000)),
    Scenario('S6_inst_slip2bp', ExecutionCostConfig(extra_slippage_bps=2), ExecutionSettings(100)),
    Scenario('S7_inst_slip5bp', ExecutionCostConfig(extra_slippage_bps=5), ExecutionSettings(100)),
    Scenario('S8_retail_min5', ExecutionCostConfig(commission_rate=.00025,
             min_commission=5), ExecutionSettings(100)),
    Scenario('S9_l1_part25', ExecutionCostConfig(), ExecutionSettings(100, .25)),
)
SCENARIO_MAP = {scenario.name: scenario for scenario in SCENARIOS}
AUDIT_SCENARIOS = frozenset(('S2_inst_0ms', 'S3_inst_100ms', 'S4_inst_500ms',
                             'S5_inst_1000ms', 'S8_retail_min5', 'S9_l1_part25'))
BUCKETS = ('09:30-10:30', '10:30-11:30', '13:00-13:57', '13:57-14:55', 'EOD_RESTORE')


def bucket_for_fill(row: dict) -> str:
    if str(row['intent_status']).startswith('EMITTED_EOD_RESTORE'):
        return 'EOD_RESTORE'
    timestamp = pd.Timestamp(row['timestamp']).time()
    hhmm = timestamp.strftime('%H:%M:%S')
    if hhmm < '10:30:00':
        return BUCKETS[0]
    if hhmm < '11:30:00':
        return BUCKETS[1]
    if hhmm < '13:57:00':
        return BUCKETS[2]
    if hhmm < '14:55:00':
        return BUCKETS[3]
    # A late ordinary order is not relabeled as a restoration action.
    raise AssertionError('Unexpected non-restoration fill after 14:55')


def run_stress_day(frame: pd.DataFrame, book: pd.DataFrame, timeline: pd.DataFrame,
                   config: SignalRuleConfig, scenario: Scenario, account=None,
                   state=None, previous: dict | None = None) -> tuple[pd.DataFrame, object, object, dict]:
    """Run the frozen signal, with only execution friction varied."""
    details, state, account, result = run_execution_day(
        frame, book, timeline, config, scenario.costs, scenario.settings,
        account=account, previous_state=state, allow_holdout=True)
    close = result['close_midquote']
    gross_strategy = account.gross_cash + account.total_qty * close - account.initial_equity
    passive_gross = account.base_qty * (close - account.p0)
    gross_active = gross_strategy - passive_gross
    net_active = result['active_excess_pnl']
    prior_gross = 0.0 if previous is None else previous['cum_gross_active_pnl']
    prior_net = 0.0 if previous is None else previous['cum_active_net_pnl']
    prior_fees = 0.0 if previous is None else previous['cum_total_fees']
    result.update({'scenario': scenario.name, 'gross_strategy_pnl': gross_strategy,
                   'passive_gross_pnl': passive_gross, 'cum_gross_active_pnl': gross_active,
                   'cum_active_net_pnl': net_active,
                   'daily_gross_active_pnl': gross_active - prior_gross,
                   'daily_active_net_pnl': net_active - prior_net,
                   'daily_fees': account.total_fees - prior_fees,
                   'active_excess_bp': net_active / account.initial_equity * 1e4})
    if abs(net_active - (gross_active - account.total_fees)) >= 1e-6:
        raise AssertionError('Day8 active ledger attribution fails')
    return details, state, account, result


def current_state(result: dict) -> dict:
    return {'cum_gross_active_pnl': result['cum_gross_active_pnl'],
            'cum_active_net_pnl': result['cum_active_net_pnl'],
            'cum_total_fees': result['total_fees'],
            'close_midquote': result['close_midquote'],
            'end_active_qty': result['sellable_qty'] + result['bought_today_qty'] - result['base_qty']}


def daily_fill_attribution(details: pd.DataFrame, result: dict, previous: dict | None) -> list[dict]:
    """Each fill marks to that day's close; carried active inventory goes in first bucket."""
    carry = (0.0 if previous is None else previous['end_active_qty'] *
             (result['close_midquote'] - previous['close_midquote']))
    rows = []
    for bucket in BUCKETS:
        fills = [row for row in details.to_dict('records')
                 if row['fill_qty'] > 0 and bucket_for_fill(row) == bucket]
        gross = sum((1 if row['side'] == 'BUY' else -1) * row['fill_qty'] *
                    (result['close_midquote'] - row['fill_price']) for row in fills)
        fees = sum(row['total'] for row in fills)
        carry_here = carry if bucket == BUCKETS[0] else 0.0
        rows.append({'scenario': result['scenario'], 'clock': result['clock'],
                     'model': result['model'], 'symbol': result['symbol'],
                     'date': result['date'], 'bucket': bucket,
                     'fills': len(fills),
                     'turnover_yuan': sum(row['fill_qty'] * row['fill_price'] for row in fills),
                     'gross_mark_to_close_yuan': gross,
                     'carry_mark_yuan': carry_here,
                     'fees_yuan': fees,
                     'net_contribution_yuan': gross + carry_here - fees})
    if abs(sum(row['net_contribution_yuan'] for row in rows)
           - result['daily_active_net_pnl']) >= 1e-6:
        raise AssertionError('Intraday bucket attribution fails')
    if abs(sum(row['fees_yuan'] for row in rows) - result['daily_fees']) >= 1e-8:
        raise AssertionError('Intraday fee attribution fails')
    if sum(row['fills'] for row in rows) != result['fills']:
        raise AssertionError('Intraday fill attribution fails')
    return rows


def waterfall(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (clock, model, stocks), group in summary.groupby(['clock', 'model', 'stocks']):
        g = group.set_index('scenario')
        if set(g.index) != set(SCENARIO_MAP):
            raise AssertionError('Incomplete scenario ladder')
        b = lambda name: float(g.loc[name, 'active_excess_bp'])
        s0, s1, s2 = b('S0_mid_zero_fee'), b('S1_bba_zero_fee'), b('S2_inst_0ms')
        row = {'clock': clock, 'model': model, 'stocks': stocks,
               's0_mid_zero_fee_bp': s0,
               'spread_stage_delta_bp': s1 - s0,
               's1_bba_zero_fee_bp': s1,
               'institutional_stage_delta_bp': s2 - s1,
               's2_inst_0ms_bp': s2,
               's3_100ms_delta_vs_s2_bp': b('S3_inst_100ms') - s2,
               's4_500ms_delta_vs_s2_bp': b('S4_inst_500ms') - s2,
               's5_1000ms_delta_vs_s2_bp': b('S5_inst_1000ms') - s2,
               'slip2_delta_vs_s3_bp': b('S6_inst_slip2bp') - b('S3_inst_100ms'),
               'slip5_delta_vs_s3_bp': b('S7_inst_slip5bp') - b('S3_inst_100ms'),
               'retail_delta_vs_s3_bp': b('S8_retail_min5') - b('S3_inst_100ms'),
               'l1_part25_delta_vs_s3_bp': b('S9_l1_part25') - b('S3_inst_100ms'),
               's1_zero_fee_still_negative': s1 < 0,
               'path_dependency_warning': 'Scenario differences include changed fills and inventory paths'}
        if abs(s0 + row['spread_stage_delta_bp'] + row['institutional_stage_delta_bp'] - s2) >= 1e-10:
            raise AssertionError('Waterfall fails conservation')
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_stress(stock_days: pd.DataFrame) -> pd.DataFrame:
    """Portfolio totals from final per-stock state; nine-stock cohort is diagnostic."""
    rows = []
    keys = ['scenario', 'clock', 'model']
    for values, group in stock_days.groupby(keys, sort=True):
        symbols = sorted(group.symbol.unique())
        if len(symbols) != 10:
            raise AssertionError('Ten stocks required')
        for subset in (symbols, [s for s in symbols if not s.endswith('600010')]):
            frame = group[group.symbol.isin(subset)]
            if any(len(g) != len(HOLDOUT_DATES) for _, g in frame.groupby('symbol')):
                raise AssertionError('Incomplete stock-day cohort')
            final = frame.sort_values('date').groupby('symbol').tail(1)
            capital = float(final.initial_equity.sum())
            net = float(final.cum_active_net_pnl.sum())
            gross = float(final.cum_gross_active_pnl.sum())
            fees = float(final.total_fees.sum())
            item = dict(zip(keys, values)) | {
                'stocks': len(subset), 'capital_yuan': capital,
                'gross_active_pnl_yuan': gross, 'total_fees_yuan': fees,
                'commission_yuan': float(final.total_commission.sum()),
                'stamp_duty_yuan': float(final.total_stamp_duty.sum()),
                'transfer_fee_yuan': float(final.total_transfer_fee.sum()),
                'spread_cost_yuan': float(frame.realized_spread_cost.sum()),
                'extra_slippage_cost_yuan': float(frame.realized_extra_slippage_cost.sum()),
                'active_net_pnl_yuan': net, 'active_excess_bp': net / capital * 1e4,
                'intents': int(frame.intents.sum()), 'fills': int(frame.fills.sum()),
                'partial_fills': int(frame.partial_fills.sum()),
                'fill_rate': float(frame.fills.sum() / frame.intents.sum()) if frame.intents.sum() else 0.,
                'max_ledger_error': float(frame.max_ledger_error.max())}
            for col in frame.columns:
                if col.startswith('REJECTED_'):
                    item[col] = int(frame[col].fillna(0).sum())
            if abs(gross - fees - net) >= 1e-6:
                raise AssertionError('Portfolio friction attribution fails')
            rows.append(item)
    return pd.DataFrame(rows)
