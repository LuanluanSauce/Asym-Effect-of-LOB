"""Validation-gated Day 6 intent -> quote -> fill -> ledger engine."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from src.paper_data import clock_ms
from .accounting import (AShareAccount, ExecutionCostConfig,
                         PaperBidirectionalAccount, PassiveHoldBenchmark)
from .config import SignalRuleConfig, StrategyMode
from .quotes import lookup_delayed_quote, quote_from_snapshot, valid_quote
from .signals import (apply_fill, decide_intent, open_day, raw_signal,
                      record_intent, select_causal_input)


def require_execution_slice(frame: pd.DataFrame, allow_holdout: bool = False):
    if frame.empty or not frame.split_slice.eq('validation').all():
        if not (allow_holdout and not frame.empty and frame.split_slice.eq('holdout').all()):
            raise ValueError('Day 6 execution permits validation only')


@dataclass(frozen=True)
class ExecutionSettings:
    latency_ms: int = 0
    max_l1_participation: float = 1.0

    def __post_init__(self):
        if self.latency_ms < 0 or not 0 < self.max_l1_participation <= 1:
            raise ValueError('Invalid execution settings')


def fill_intent(intent, quote: dict, config: SignalRuleConfig,
                costs: ExecutionCostConfig, account, settings: ExecutionSettings):
    if quote['status'] == 'OUT_OF_SESSION':
        return 0, None, 'REJECTED_OUT_OF_SESSION'
    if quote['status'] != 'OK' or not valid_quote(quote):
        return 0, None, 'REJECTED_INVALID_QUOTE'
    lot = config.lot_size if config.mode == StrategyMode.ASHARE else 1
    level_qty = float(quote['ask_qty_1'] if intent.side == 'BUY' else quote['bid_qty_1'])
    qty = math.floor(min(intent.qty, level_qty * settings.max_l1_participation) / lot) * lot
    if qty <= 0:
        return 0, None, 'REJECTED_INSUFFICIENT_L1_QTY'
    price = costs.price(quote, intent.side)
    if config.mode == StrategyMode.ASHARE:
        if intent.side == 'BUY':
            while qty and qty * price + costs.fees('BUY', qty, price)['total'] > account.cash + 1e-9:
                qty -= lot
            if not qty:
                return 0, None, 'REJECTED_INSUFFICIENT_CASH'
        else:
            qty = min(qty, (account.sellable_qty // lot) * lot)
            if not qty:
                return 0, None, 'REJECTED_T1_SELLABLE_LIMIT'
    return qty, price, 'FILLED' if qty == intent.qty else 'PARTIAL_FILL'


def run_execution_day(frame: pd.DataFrame, snapshots: pd.DataFrame,
                      timeline: pd.DataFrame, config: SignalRuleConfig,
                      costs: ExecutionCostConfig, settings: ExecutionSettings,
                      account=None, previous_state=None,
                      allow_holdout: bool = False):
    """One symbol/date only; returns detail, state, account, daily audit.

    `snapshots` is the matching clock's original L1 book keyed by trade_seq.
    At 0ms no millisecond aggregation is permitted.
    """
    require_execution_slice(frame, allow_holdout)
    data = select_causal_input(frame, config.model)
    if data.symbol.nunique() != 1 or data.date.nunique() != 1:
        raise ValueError('Expected exactly one symbol/day')
    if not data.timestamp.is_monotonic_increasing:
        raise ValueError('Prediction rows out of exchange order')
    book = snapshots.set_index('trade_seq', verify_integrity=True)
    if not set(data.trade_seq).issubset(book.index):
        raise ValueError('0ms snapshot keys missing')
    # Match time as well as sequence; this detects a wrong clock or symbol/day.
    indexed = book.loc[data.trade_seq.to_numpy()]
    source_times = pd.to_datetime(indexed.timestamp, format='%Y%m%d %H:%M:%S.%f')
    prediction_times = pd.to_datetime(data.timestamp)
    if not np.array_equal(source_times.to_numpy(), prediction_times.to_numpy()):
        raise ValueError('0ms snapshot time mismatch')
    price_array = book[['bid_price_1', 'bid_qty_1', 'ask_price_1', 'ask_qty_1']].to_numpy(dtype=float)
    valid = (np.isfinite(price_array).all(axis=1) & (price_array[:, 0] > 0) &
             (price_array[:, 0] < price_array[:, 2]) &
             (price_array[:, 1] > 0) & (price_array[:, 3] > 0))
    if not valid.any():
        raise ValueError('No valid opening L1 quote')
    p0 = float((price_array[np.flatnonzero(valid)[0], 0] +
                price_array[np.flatnonzero(valid)[0], 2]) / 2)
    last_valid_mid = float((price_array[np.flatnonzero(valid)[-1], 0] +
                            price_array[np.flatnonzero(valid)[-1], 2]) / 2)
    state = open_day(config, previous_state)
    if config.mode == StrategyMode.ASHARE:
        if account is None:
            account = AShareAccount.initialize(p0, config.base_qty, config.max_position_qty)
        else:
            account.roll_new_day()
        if account.total_qty != state.total_qty:
            raise AssertionError('Signal and account inventory diverged at open')
        passive = PassiveHoldBenchmark.from_account(account)
    else:
        if account is None:
            account = PaperBidirectionalAccount()
        account.open_day(p0)
        passive = None
    ms = clock_ms(data.timestamp)
    absolute_ms = pd.to_datetime(data.timestamp).to_numpy(dtype='datetime64[ms]').astype('int64')
    eod_text = config.ashare_eod_time if config.mode == StrategyMode.ASHARE else config.eod_flat_time
    h, m, s = map(int, eod_text.split(':'))
    eod_ms = ((h * 60 + m) * 60 + s) * 1000
    afternoon = data.session.to_numpy() == 'afternoon'
    last_afternoon = int(np.flatnonzero(afternoon)[-1]) if afternoon.any() else -1
    pred = data[f'pred_{config.model}'].to_numpy(dtype=float)
    std = data.train_target_std.to_numpy(dtype=float)
    time_values = data.timestamp.to_numpy()
    seq_values = data.trade_seq.to_numpy(dtype=np.int64)
    session_values = data.session.to_numpy()
    symbol_value, date_value, split_value = (data.symbol.iloc[0], data.date.iloc[0],
                                             data.split_slice.iloc[0])
    immediate_l1 = indexed[['bid_price_1', 'bid_qty_1', 'ask_price_1', 'ask_qty_1']].to_numpy(dtype=float)
    details, counts = [], Counter()
    max_error = 0.0
    spread_cost = extra_slippage_cost = 0.0
    # Zero predictions with no EOD duty cannot emit an intent. Preserve their
    # original event indices for cooldown_events and audit row conservation.
    threshold_all = np.maximum(config.min_abs_threshold,
                               config.kappa * std if config.kappa else 0.0)
    candidate = np.flatnonzero((~np.isfinite(pred)) |
                               (config.kappa > 0 and (~np.isfinite(std) | (std <= 0))) |
                               (np.isfinite(pred) & (np.abs(pred) > threshold_all)) |
                               (afternoon & (ms >= eod_ms)))
    if config.force_eod_on_last_row and last_afternoon >= 0:
        candidate = np.union1d(candidate, [last_afternoon])
    counts['HOLD_NO_SIGNAL'] = len(data) - len(candidate)
    signal_vector = np.where(pred > threshold_all, 1, np.where(pred < -threshold_all, -1, 0))
    sign_changes = np.flatnonzero(np.diff(signal_vector) != 0) + 1
    zero_signals = np.flatnonzero(signal_vector == 0)
    first_eod = int(np.flatnonzero(afternoon & (ms >= eod_ms))[0]) if np.any(afternoon & (ms >= eod_ms)) else len(data)
    if config.force_eod_on_last_row and last_afternoon >= 0:
        first_eod = min(first_eod, last_afternoon)
    cursor = 0
    while cursor < len(candidate):
        i = int(candidate[cursor])
        if (config.mode == StrategyMode.ASHARE and i < first_eod and signal_vector[i] != 0 and
                (state.daily_trades >= config.max_daily_trades or
                 state.daily_turnover_qty + config.order_qty > config.max_daily_turnover_qty)):
            zero_pos = np.searchsorted(zero_signals, i, side='right')
            next_zero = int(zero_signals[zero_pos]) if zero_pos < len(zero_signals) else len(data)
            stop = min(next_zero, first_eod)
            next_cursor = int(np.searchsorted(candidate, stop, side='left'))
            counts['BLOCKED_DAILY_CAP'] += next_cursor - cursor
            cursor = next_cursor
            continue
        if (config.mode == StrategyMode.PAPER and i < first_eod and
                signal_vector[i] != 0 and state.pos == signal_vector[i] * config.unit_shares):
            next_change = int(sign_changes[np.searchsorted(sign_changes, i, side='right')]) if np.searchsorted(sign_changes, i, side='right') < len(sign_changes) else len(data)
            stop = min(next_change, first_eod)
            next_cursor = int(np.searchsorted(candidate, stop, side='left'))
            counts['BLOCKED_ALREADY_AT_TARGET'] += next_cursor - cursor
            cursor = next_cursor
            continue
        cursor += 1
        values = immediate_l1[i]
        immediate = quote_from_snapshot(dict(zip(('bid_price_1', 'bid_qty_1',
                                                   'ask_price_1', 'ask_qty_1'), values)))
        signal, threshold, missing = raw_signal(float(pred[i]), float(std[i]), config)
        eod = bool(afternoon[i] and (ms[i] >= eod_ms or
                    (config.force_eod_on_last_row and i == last_afternoon)))
        intent = decide_intent(state, None if missing else signal, config,
                               int(absolute_ms[i]), i, eod)
        fill_qty = 0
        price = None
        fees = {'commission': 0.0, 'transfer_fee': 0.0, 'stamp_duty': 0.0, 'total': 0.0}
        fill_spread_cost = fill_extra_cost = 0.0
        status = intent.status
        if intent.qty:
            state = record_intent(state, intent, config, int(absolute_ms[i]), i)
            quote = (immediate if settings.latency_ms == 0 else
                     lookup_delayed_quote(timeline, int(ms[i]), session_values[i], settings.latency_ms))
            fill_qty, price, status = fill_intent(intent, quote, config, costs, account, settings)
            if fill_qty:
                sign = 1 if intent.side == 'BUY' else -1
                reference = (quote['midquote'] if costs.price_mode == 'midquote' else
                             quote['ask_price_1'] if intent.side == 'BUY' else quote['bid_price_1'])
                fill_spread_cost = sign * (reference - quote['midquote']) * fill_qty
                fill_extra_cost = sign * (price - reference) * fill_qty
                spread_cost += fill_spread_cost
                extra_slippage_cost += fill_extra_cost
                if config.mode == StrategyMode.ASHARE:
                    fees = account.fill(intent.side, fill_qty, price, costs)
                    max_error = max(max_error, abs(account.assert_ledger(quote['midquote'])))
                else:
                    account.fill(intent.side, fill_qty, price)
                state = apply_fill(state, fill_qty, intent.side, config)
                if config.mode == StrategyMode.ASHARE and state.total_qty != account.total_qty:
                    raise AssertionError('Account/signal fill mismatch')
        counts[status] += 1
        if intent.qty:
            details.append({'symbol': symbol_value, 'date': date_value, 'timestamp': time_values[i],
                            'trade_seq': int(seq_values[i]), 'split_slice': split_value,
                            'intent_status': intent.status, 'execution_status': status,
                            'side': intent.side, 'intent_qty': intent.qty, 'fill_qty': fill_qty,
                            'fill_price': price, 'realized_spread_cost': fill_spread_cost,
                            'realized_extra_slippage_cost': fill_extra_cost, **fees})
    result = {'symbol': data.symbol.iloc[0], 'date': data.date.iloc[0],
              'split_slice': data.split_slice.iloc[0], 'model': config.model,
              'mode': config.mode.value, 'latency_ms': settings.latency_ms,
              'price_mode': costs.price_mode, 'signals_checked': len(data),
              'intents': len(details), 'fills': sum(d['fill_qty'] > 0 for d in details),
              'partial_fills': counts['PARTIAL_FILL'],
              'fill_rate': (sum(d['fill_qty'] > 0 for d in details) / len(details) if details else 0.0),
              'max_ledger_error': max_error, 'open_midquote': p0,
              'close_midquote': last_valid_mid,
              'realized_spread_cost': spread_cost,
              'realized_extra_slippage_cost': extra_slippage_cost,
              **dict(counts)}
    if config.mode == StrategyMode.ASHARE:
        max_error = max(max_error, abs(account.assert_ledger(last_valid_mid)))
        result.update(passive.compare(account, last_valid_mid))
        result.update({'max_ledger_error': max_error, 'cash': account.cash,
                       'sellable_qty': account.sellable_qty,
                       'bought_today_qty': account.bought_today_qty,
                       'total_fees': account.total_fees, 'total_commission': account.total_commission,
                       'total_transfer_fee': account.total_transfer_fee,
                       'total_stamp_duty': account.total_stamp_duty,
                       'turnover_notional': account.turnover_notional,
                       'realized_pnl': account.realized_pnl,
                       'inventory_cost_basis': account.cost_basis,
                       'initial_cash': account.initial_cash, 'initial_equity': account.initial_equity,
                       'base_qty': account.base_qty, 'cash_buffer': 1.20})
        if not account.trade_count and result['active_excess_pnl'] != 0.0:
            raise AssertionError('Zero-trade benchmark mismatch')
    else:
        result['end_pos'] = account.pos
        if account.pos == 0:
            result.update(account.close_day())
        else:
            result.update({'daily_cash_pnl': float('nan'), 'daily_return': float('nan'),
                           'unflattened': True})
    return pd.DataFrame(details), state, account, result
