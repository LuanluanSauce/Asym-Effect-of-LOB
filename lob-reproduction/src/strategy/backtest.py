"""Day 7 locked, stock-day streaming backtest and transparent aggregations."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .accounting import ExecutionCostConfig
from .config import SignalRuleConfig
from .execution import ExecutionSettings, run_execution_day

ASHARE_MODELS = ('M1_baseline', 'M2_near', 'M3_near_far')
PAPER_MODELS = (*ASHARE_MODELS, 'R_H1a', 'R_H1b', 'R_H2a', 'R_H2b')
COMPARATORS = ('R_H1a', 'R_H1b', 'R_H2a', 'R_H2b', 'M1_baseline', 'M2_near')
HOLDOUT_DATES = ('2026-09-04', '2026-09-07', '2026-09-08', '2026-09-09',
                 '2026-09-10', '2026-09-11', '2026-09-14', '2026-09-15')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_locked_rules(path: Path) -> tuple[dict, str]:
    digest = sha256(path)
    lock = json.loads(path.read_text(encoding='utf-8'))
    if tuple(lock['holdout_dates_sealed']) != HOLDOUT_DATES:
        raise AssertionError('Holdout calendar differs from locked rules')
    for relative, expected in lock['source_sha256'].items():
        source = path.parents[2] / relative
        if sha256(source) != expected:
            raise AssertionError(f'Locked source changed: {relative}')
    return lock, digest


@dataclass(frozen=True)
class Case:
    clock: str
    mode: str
    model: str
    kappa: float
    variant: str
    latency_ms: int
    price_mode: str
    config: SignalRuleConfig

    @property
    def key(self):
        return (self.clock, self.mode, self.model, self.kappa, self.variant)


def locked_cases(lock: dict, clock: str) -> list[Case]:
    cases = []
    for model in ASHARE_MODELS:
        config = SignalRuleConfig.from_dict(lock['ashare_t1_base_primary'][clock][model])
        for latency in (0, 100, 500):
            cases.append(Case(clock, 'ashare_t1_base', model, config.kappa,
                              f'{latency}ms', latency, 'best_bid_ask', config))
    for model in PAPER_MODELS:
        raw_by_kappa = {float(item['kappa']): item for item in lock['paper_bidirectional'][clock][model]}
        thresholds = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5) if clock == 'tick' else (0.0, 0.3, 0.5)
        for kappa in thresholds:
            config = SignalRuleConfig.from_dict(raw_by_kappa[kappa])
            cases.append(Case(clock, 'paper_bidirectional', model, kappa,
                              'midquote_0ms', 0, 'midquote', config))
        for kappa in (0.0, 0.3):
            config = SignalRuleConfig.from_dict(raw_by_kappa[kappa])
            cases.extend((Case(clock, 'paper_bidirectional', model, kappa,
                               'best_bid_ask_0ms', 0, 'best_bid_ask', config),
                          Case(clock, 'paper_bidirectional', model, kappa,
                               'delayed_500ms', 500, 'best_bid_ask', config)))
    return cases


def _case_run(case: Case, frame: pd.DataFrame, book: pd.DataFrame,
              timeline: pd.DataFrame, state, account):
    costs = (ExecutionCostConfig() if case.mode == 'ashare_t1_base'
             else ExecutionCostConfig.paper(case.price_mode))
    return run_execution_day(frame, book, timeline, case.config, costs,
                             ExecutionSettings(case.latency_ms), account=account,
                             previous_state=state, allow_holdout=True)


def run_stock_day(frame: pd.DataFrame, book: pd.DataFrame,
                  timeline: pd.DataFrame, cases: list[Case],
                  accounts: dict, states: dict, window: str) -> list[dict]:
    """Fan out one already-loaded market day to every locked configuration."""
    rows = []
    for case in cases:
        if window == 'oos_full_12d' and case.mode != 'ashare_t1_base':
            continue
        key = case.key
        prior_account = accounts.get(key)
        if case.mode == 'paper_bidirectional' and prior_account is not None and prior_account.pos:
            rows.append({'symbol': str(frame.symbol.iloc[0]), 'date': str(frame.date.iloc[0]),
                         'split_slice': str(frame.split_slice.iloc[0]), 'model': case.model,
                         'mode': case.mode, 'latency_ms': case.latency_ms,
                         'price_mode': case.price_mode, 'clock': case.clock,
                         'window': window, 'variant': case.variant, 'kappa': case.kappa,
                         'end_pos': prior_account.pos, 'unflattened': True,
                         'invalid_reason': 'UNFLATTENED_PREVIOUS_DAY',
                         'daily_cash_pnl': np.nan, 'daily_return': np.nan,
                         'sum_daily_return': np.nan, 'compounding_valid': False,
                         'realized_spread_cost': 0.0, 'fills': 0,
                         'rules_sha256': states.get('rules_sha256'),
                         'source_sha256': states.get('source_sha256')})
            continue
        # Prior active difference is measured at the previous close and carried
        # explicitly, not reconstructed using today's opening price.
        previous = states.get((key, 'last_result'))
        _, new_state, new_account, result = _case_run(
            case, frame, book, timeline, states.get(key), prior_account)
        states[key], accounts[key] = new_state, new_account
        if case.mode == 'ashare_t1_base':
            close = result['close_midquote']
            gross_strategy = (new_account.gross_cash + new_account.total_qty * close
                              - new_account.initial_equity)
            passive_gross = new_account.base_qty * (close - new_account.p0)
            gross_active = gross_strategy - passive_gross
            net_active = result['active_excess_pnl']
            prior_gross = 0.0 if previous is None else previous['cum_gross_active_pnl']
            prior_net = 0.0 if previous is None else previous['cum_active_net_pnl']
            prior_fees = 0.0 if previous is None else previous['cum_total_fees']
            result.update({'gross_strategy_pnl': gross_strategy,
                           'passive_gross_pnl': passive_gross,
                           'cum_gross_active_pnl': gross_active,
                           'cum_active_net_pnl': net_active,
                           'daily_gross_active_pnl': gross_active - prior_gross,
                           'daily_active_net_pnl': net_active - prior_net,
                           'daily_fees': new_account.total_fees - prior_fees,
                           'active_excess_bp': net_active / new_account.initial_equity * 1e4,
                           'daily_active_bp': (net_active - prior_net) /
                           new_account.initial_equity * 1e4})
            if abs(net_active - (gross_active - new_account.total_fees)) >= 1e-6:
                raise AssertionError('Active attribution fails')
            states[(key, 'last_result')] = {'cum_gross_active_pnl': gross_active,
                                            'cum_active_net_pnl': net_active,
                                            'cum_total_fees': new_account.total_fees}
        else:
            result['sum_daily_return'] = new_account.cumulative_additive_return
            result['compounding_valid'] = new_account.compounding_valid and new_account.pos == 0
            result['invalid_reason'] = 'UNFLATTENED_TODAY' if new_account.pos else ''
        result.update({'clock': case.clock, 'window': window, 'variant': case.variant,
                       'kappa': case.kappa, 'rules_sha256': states.get('rules_sha256'),
                       'source_sha256': states.get('source_sha256')})
        rows.append(result)
    return rows


def _portfolio(frame: pd.DataFrame, subset: tuple[str, ...]) -> dict:
    frame = frame.loc[frame.symbol.isin(subset)].copy()
    if frame.symbol.nunique() != len(subset):
        raise AssertionError('Missing stock in portfolio')
    last = frame.sort_values('date').groupby('symbol', sort=False).tail(1)
    capital = float(last.initial_equity.sum())
    if capital <= 0:
        raise AssertionError('Nonpositive capital')
    daily = frame.groupby('date', sort=True).agg(
        daily_active_net_pnl=('daily_active_net_pnl', 'sum'))
    daily_bp = daily.daily_active_net_pnl.to_numpy() / capital * 1e4
    path = np.r_[0.0, np.cumsum(daily_bp)]
    result = {'stocks': len(subset), 'capital_yuan': capital,
              'gross_active_pnl_yuan': float(last.cum_gross_active_pnl.sum()),
              'strategy_gross_pnl_yuan': float(last.gross_strategy_pnl.sum()),
              'passive_gross_pnl_yuan': float(last.passive_gross_pnl.sum()),
              'total_fees_yuan': float(last.total_fees.sum()),
              'commission_yuan': float(last.total_commission.sum()),
              'stamp_duty_yuan': float(last.total_stamp_duty.sum()),
              'transfer_fee_yuan': float(last.total_transfer_fee.sum()),
              'spread_cost_yuan': float(frame.realized_spread_cost.sum()),
              'extra_slippage_cost_yuan': float(frame.realized_extra_slippage_cost.sum()),
              'active_net_pnl_yuan': float(last.cum_active_net_pnl.sum()),
              'active_excess_bp': float(last.cum_active_net_pnl.sum() / capital * 1e4),
              'daily_win_rate': float(np.mean(daily_bp > 0)),
              'daily_mean_bp_unannualized': float(np.mean(daily_bp)),
              'daily_sd_bp_unannualized': float(np.std(daily_bp, ddof=1)) if len(daily_bp) > 1 else np.nan,
              'max_daily_active_drawdown_bp': float(np.min(path - np.maximum.accumulate(path))),
              'intents': int(frame.intents.sum()), 'fills': int(frame.fills.sum()),
              'fill_rate': float(frame.fills.sum() / frame.intents.sum()) if frame.intents.sum() else 0.0,
              'max_ledger_error': float(frame.max_ledger_error.max())}
    for col in frame.columns:
        if col.startswith(('REJECTED_', 'BLOCKED_')):
            result[col] = int(frame[col].fillna(0).sum())
    if abs(result['gross_active_pnl_yuan'] - result['total_fees_yuan']
           - result['active_net_pnl_yuan']) >= 1e-6:
        raise AssertionError('Portfolio attribution fails')
    return result


def summarize_ashare(stock_days: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ['window', 'clock', 'model', 'variant']
    for values, frame in stock_days.groupby(keys, sort=True):
        symbols = tuple(sorted(frame.symbol.unique()))
        for subset in (symbols, tuple(s for s in symbols if not s.endswith('600010'))):
            rows.append(dict(zip(keys, values)) | _portfolio(frame, subset))
    return pd.DataFrame(rows)


def ashare_incremental(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for values, group in summary.groupby(['window', 'clock', 'variant', 'stocks']):
        by_model = group.set_index('model')
        for name, newer, older in (('M2-M1', 'M2_near', 'M1_baseline'),
                                   ('M3-M2', 'M3_near_far', 'M2_near')):
            a, b = by_model.loc[newer], by_model.loc[older]
            if not np.isclose(a.capital_yuan, b.capital_yuan, rtol=0, atol=1e-8):
                raise AssertionError('Model capital mismatch')
            rows.append(dict(zip(['window', 'clock', 'variant', 'stocks'], values)) |
                        {'comparison': name,
                         'incremental_active_bp': float(a.active_excess_bp - b.active_excess_bp),
                         'incremental_active_yuan': float(a.active_net_pnl_yuan - b.active_net_pnl_yuan)})
    return pd.DataFrame(rows)


def summarize_paper(stock_days: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    absolute = []
    for keys, group in stock_days.groupby(['clock', 'model', 'variant', 'kappa', 'symbol']):
        if len(group) != len(HOLDOUT_DATES) or group.date.nunique() != len(HOLDOUT_DATES):
            raise AssertionError('Incomplete paper holdout')
        returns = group.sort_values('date').daily_return.to_numpy(dtype=float)
        complete = bool(np.isfinite(returns).all() and group.end_pos.eq(0).all())
        valid = bool(complete and np.all(returns > -1))
        cash = float(group.daily_cash_pnl.sum()) if complete else np.nan
        additive = float(np.sum(returns) * 1e4) if complete else np.nan
        absolute.append(dict(zip(['clock', 'model', 'variant', 'kappa', 'symbol'], keys)) |
                        {'cash_flow_yuan': cash,
                         'sum_daily_return_bp': additive,
                         'compound_return_bp': float((np.prod(1 + returns) - 1) * 1e4) if valid else np.nan,
                         'complete_cash_flow': complete, 'compounding_valid': valid,
                         'invalid_days': int((~np.isfinite(returns)).sum()),
                         'spread_cost_yuan': float(group.realized_spread_cost.sum()),
                         'fills': int(group.fills.sum()), 'unflattened_days': int(group.unflattened.eq(True).sum())
                         if 'unflattened' in group else 0})
    absolute = pd.DataFrame(absolute)
    relative = []
    for (clock, variant, kappa), frame in absolute.groupby(['clock', 'variant', 'kappa']):
        wide_cash = frame.pivot(index='symbol', columns='model', values='cash_flow_yuan')
        wide_return = frame.pivot(index='symbol', columns='model', values='sum_daily_return_bp')
        for comparator in COMPARATORS:
            cash = wide_cash['M3_near_far'] - wide_cash[comparator]
            bp = wide_return['M3_near_far'] - wide_return[comparator]
            eligible = cash.notna() & bp.notna()
            cash, bp = cash[eligible], bp[eligible]
            p = (float(stats.ttest_1samp(bp.to_numpy(), 0).pvalue)
                 if len(bp) >= 2 and bp.std(ddof=1) > 0 else
                 (1.0 if len(bp) >= 2 and np.all(bp == 0) else np.nan))
            relative.append({'clock': clock, 'variant': variant, 'kappa': kappa,
                             'comparison': f'M3-{comparator}', 'n_stocks': len(bp),
                             'n_stocks_total': len(wide_cash),
                             'mean_cash_flow_diff_yuan': float(cash.mean()),
                             'total_cash_flow_diff_yuan': float(cash.sum()),
                             'mean_sum_daily_return_diff_bp': float(bp.mean()),
                             'median_sum_daily_return_diff_bp': float(bp.median()),
                             'nb_positive': int((bp > 0).sum()),
                             'paired_t_p': p, 'bonferroni_p': min(1.0, p * len(COMPARATORS))
                             if np.isfinite(p) else np.nan})
    return absolute, pd.DataFrame(relative)
