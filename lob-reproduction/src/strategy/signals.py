"""Causal prediction-to-signal-to-intent state machine.

Only CAUSAL_COLUMNS may reach the decision layer. Retrospective labels are read
separately by the validation-only audit caller, never by this module.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import SignalRuleConfig, StrategyMode

MODELS = ('M1_baseline', 'M2_near', 'M3_near_far', 'R_H1a', 'R_H1b', 'R_H2a', 'R_H2b')
CAUSAL_COLUMNS = ('symbol', 'date', 'session', 'timestamp', 'trade_seq',
                  'split_slice', 'train_target_std',
                  'train_start_date', 'train_end_date',
                  *(f'pred_{m}' for m in MODELS))
FUTURE_COLUMNS = ('actual_return', 'evaluation_eligible', 'target_timestamp',
                  'target_deadline', 'target_staleness_ms')
STATUSES = frozenset(('EMITTED_BUY', 'EMITTED_SELL', 'EMITTED_EOD_FLAT',
    'EMITTED_EOD_RESTORE_BUY', 'EMITTED_EOD_RESTORE_SELL', 'HOLD_NO_SIGNAL',
    'BLOCKED_MISSING_PREDICTION', 'BLOCKED_ALREADY_AT_TARGET',
    'BLOCKED_POSITION_CAP', 'BLOCKED_T1_SELLABLE_LIMIT',
    'BLOCKED_T1_EOD_RESTORE_LIMIT', 'BLOCKED_COOLDOWN', 'BLOCKED_DAILY_CAP',
    'BLOCKED_EOD_NO_NEW_ENTRY'))


@dataclass(frozen=True)
class InventoryState:
    pos: int = 0
    sellable_qty: int = 0
    bought_today_qty: int = 0
    daily_trades: int = 0
    daily_turnover_qty: int = 0
    last_action_ms: int | None = None
    last_action_event: int | None = None

    @property
    def total_qty(self) -> int:
        return self.sellable_qty + self.bought_today_qty


@dataclass(frozen=True)
class OrderIntent:
    side: str | None
    qty: int
    status: str
    restore_shortfall_qty: int = 0

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError('Unknown action status')
        if self.qty < 0 or (self.qty and self.side not in ('BUY', 'SELL')):
            raise ValueError('Invalid order intent')


def open_day(config: SignalRuleConfig, previous: InventoryState | None = None) -> InventoryState:
    if config.mode == StrategyMode.PAPER:
        return InventoryState()
    quantity = config.base_qty if previous is None else previous.total_qty
    if not 0 <= quantity <= config.max_position_qty:
        raise ValueError('Invalid carried inventory')
    return InventoryState(sellable_qty=quantity)


def select_causal_input(frame: pd.DataFrame, model: str | None = None) -> pd.DataFrame:
    names = list(CAUSAL_COLUMNS if model is None else CAUSAL_COLUMNS[:-len(MODELS)] + (f'pred_{model}',))
    missing = set(names) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing causal columns: {sorted(missing)}')
    return frame.loc[:, names].copy()


def raw_signal(prediction: float, train_std: float, config: SignalRuleConfig) -> tuple[int, float, str | None]:
    if not math.isfinite(prediction) or (config.kappa > 0 and
                                         (not math.isfinite(train_std) or train_std <= 0)):
        return 0, math.nan, 'BLOCKED_MISSING_PREDICTION'
    threshold = max(config.kappa * train_std if config.kappa else 0.0,
                    config.min_abs_threshold)
    return (1 if prediction > threshold else -1 if prediction < -threshold else 0,
            threshold, None)


def _blocked(state: InventoryState, config: SignalRuleConfig, qty: int,
             timestamp_ms: int, event_index: int, eod: bool) -> str | None:
    if not eod or not config.eod_bypass_daily_cap:
        if (state.daily_trades >= config.max_daily_trades or
                state.daily_turnover_qty + qty > config.max_daily_turnover_qty):
            return 'BLOCKED_DAILY_CAP'
    if not eod:
        if (config.cooldown_ms and state.last_action_ms is not None and
                timestamp_ms - state.last_action_ms < config.cooldown_ms):
            return 'BLOCKED_COOLDOWN'
        if (config.cooldown_events and state.last_action_event is not None and
                event_index - state.last_action_event < config.cooldown_events):
            return 'BLOCKED_COOLDOWN'
    return None


def decide_intent(state: InventoryState, signal: int | None, config: SignalRuleConfig,
                  timestamp_ms: int, event_index: int, eod: bool = False) -> OrderIntent:
    """Pure decision: no state changes and no look at future returns or fills."""
    if signal not in (-1, 0, 1, None):
        raise ValueError('Signal must be -1, 0, +1 or missing')
    if config.mode == StrategyMode.PAPER:
        if eod:
            if state.pos:
                side = 'SELL' if state.pos > 0 else 'BUY'
                return OrderIntent(side, abs(state.pos), 'EMITTED_EOD_FLAT')
            return OrderIntent(None, 0, 'BLOCKED_EOD_NO_NEW_ENTRY' if signal in (-1, 1)
                               else 'BLOCKED_MISSING_PREDICTION' if signal is None else 'HOLD_NO_SIGNAL')
        if signal is None:
            return OrderIntent(None, 0, 'BLOCKED_MISSING_PREDICTION')
        if signal == 0:
            return OrderIntent(None, 0, 'HOLD_NO_SIGNAL')
        target = signal * config.unit_shares
        quantity = abs(target - state.pos)
        if not quantity:
            return OrderIntent(None, 0, 'BLOCKED_ALREADY_AT_TARGET')
        blocked = _blocked(state, config, quantity, timestamp_ms, event_index, False)
        return (OrderIntent(None, 0, blocked) if blocked else
                OrderIntent('BUY' if target > state.pos else 'SELL', quantity,
                            'EMITTED_BUY' if target > state.pos else 'EMITTED_SELL'))

    if eod:
        delta = config.base_qty - state.total_qty
        if delta > 0:
            qty = min(delta, config.max_position_qty - state.total_qty)
            qty = (qty // config.lot_size) * config.lot_size
            if not qty:
                return OrderIntent(None, 0, 'BLOCKED_T1_EOD_RESTORE_LIMIT', delta)
            blocked = _blocked(state, config, qty, timestamp_ms, event_index, True)
            return (OrderIntent(None, 0, blocked) if blocked else
                    OrderIntent('BUY', qty, 'EMITTED_EOD_RESTORE_BUY', delta - qty))
        if delta < 0:
            qty = min(-delta, state.sellable_qty)
            qty = (qty // config.lot_size) * config.lot_size
            if not qty:
                return OrderIntent(None, 0, 'BLOCKED_T1_EOD_RESTORE_LIMIT', -delta)
            blocked = _blocked(state, config, qty, timestamp_ms, event_index, True)
            return (OrderIntent(None, 0, blocked) if blocked else
                    OrderIntent('SELL', qty, 'EMITTED_EOD_RESTORE_SELL', -delta - qty))
        return OrderIntent(None, 0, 'BLOCKED_EOD_NO_NEW_ENTRY' if signal in (-1, 1)
                           else 'BLOCKED_MISSING_PREDICTION' if signal is None else 'HOLD_NO_SIGNAL')
    if signal is None:
        return OrderIntent(None, 0, 'BLOCKED_MISSING_PREDICTION')
    if signal == 0:
        return OrderIntent(None, 0, 'HOLD_NO_SIGNAL')
    qty = config.order_qty
    blocked = _blocked(state, config, qty, timestamp_ms, event_index, False)
    if blocked:
        return OrderIntent(None, 0, blocked)
    if signal > 0:
        if state.total_qty + qty > config.max_position_qty:
            return OrderIntent(None, 0, 'BLOCKED_POSITION_CAP')
        return OrderIntent('BUY', qty, 'EMITTED_BUY')
    if state.sellable_qty < qty:
        return OrderIntent(None, 0, 'BLOCKED_T1_SELLABLE_LIMIT')
    return OrderIntent('SELL', qty, 'EMITTED_SELL')


def record_intent(state: InventoryState, intent: OrderIntent,
                  config: SignalRuleConfig, timestamp_ms: int,
                  event_index: int) -> InventoryState:
    """Count an emitted order once, even if it later fills in several pieces."""
    if not intent.qty:
        return state
    if config.mode == StrategyMode.ASHARE and intent.qty % config.lot_size:
        raise ValueError('A-share order must be a whole lot')
    return replace(state, daily_trades=state.daily_trades + 1,
                   daily_turnover_qty=state.daily_turnover_qty + intent.qty,
                   last_action_ms=timestamp_ms, last_action_event=event_index)


def apply_fill(state: InventoryState, fill_qty: int, side: str,
               config: SignalRuleConfig, timestamp_ms: int | None = None,
               event_index: int | None = None) -> InventoryState:
    """Advance inventory only on actual fills; partial lots are possible."""
    if not isinstance(fill_qty, int) or fill_qty < 0 or side not in ('BUY', 'SELL'):
        raise ValueError('Invalid fill')
    if not fill_qty:
        return state
    if config.mode == StrategyMode.PAPER:
        pos = state.pos + fill_qty * (1 if side == 'BUY' else -1)
        if abs(pos) > config.unit_shares:
            raise ValueError('Paper position limit exceeded')
        result = replace(state, pos=pos)
    else:
        if side == 'BUY':
            if state.total_qty + fill_qty > config.max_position_qty:
                raise ValueError('A-share position cap exceeded')
            result = replace(state, bought_today_qty=state.bought_today_qty + fill_qty)
        else:
            if fill_qty > state.sellable_qty:
                raise ValueError("Cannot sell today's buys")
            result = replace(state, sellable_qty=state.sellable_qty - fill_qty)
    return result


def run_day(frame: pd.DataFrame, config: SignalRuleConfig,
            previous: InventoryState | None = None) -> tuple[pd.DataFrame, InventoryState]:
    """Process one symbol/day; simulated immediate full fills are Day 5 only."""
    data = select_causal_input(frame, config.model)
    if data.empty:
        return pd.DataFrame(), open_day(config, previous)
    if data['date'].nunique() != 1 or data['symbol'].nunique() != 1:
        raise ValueError('run_day requires one symbol/date')
    if not data['timestamp'].is_monotonic_increasing:
        raise ValueError('Rows must be in exchange-time order')
    state = open_day(config, previous)
    times = pd.to_datetime(data.timestamp).to_numpy(dtype='datetime64[ms]').astype('int64')
    dates = pd.to_datetime(data.date).to_numpy(dtype='datetime64[ms]').astype('int64')
    day_ms = times - dates
    eod_start = config.eod_flat_time if config.mode == StrategyMode.PAPER else config.ashare_eod_time
    h, m, s = map(int, eod_start.split(':'))
    cutoff = ((h * 60 + m) * 60 + s) * 1000
    afternoon = data.session.to_numpy() == 'afternoon'
    last_afternoon = int(np.flatnonzero(afternoon)[-1]) if afternoon.any() else -1
    prediction = data[f'pred_{config.model}'].to_numpy(dtype=float)
    train_std = data.train_target_std.to_numpy(dtype=float)
    status, side, quantity, raw, threshold, position, sellable, bought, shortfall = ([] for _ in range(9))
    for i in range(len(data)):
        signal, tau, missing = raw_signal(float(prediction[i]), float(train_std[i]), config)
        end = bool(afternoon[i] and (day_ms[i] >= cutoff or
                   (config.force_eod_on_last_row and i == last_afternoon)))
        intent = decide_intent(state, None if missing else signal, config,
                               int(times[i]), i, end)
        if intent.qty:
            state = record_intent(state, intent, config, int(times[i]), i)
            state = apply_fill(state, intent.qty, intent.side, config, int(times[i]), i)
        status.append(intent.status); side.append(intent.side); quantity.append(intent.qty)
        raw.append(signal); threshold.append(tau); position.append(state.pos)
        sellable.append(state.sellable_qty); bought.append(state.bought_today_qty)
        shortfall.append(intent.restore_shortfall_qty)
    out = data.loc[:, ['symbol', 'date', 'session', 'timestamp', 'trade_seq', 'split_slice']].copy()
    out['raw_signal'] = raw; out['threshold'] = threshold
    out['action_status'] = status; out['intent_side'] = side; out['intent_qty'] = quantity
    out['position'] = position; out['sellable_qty'] = sellable
    out['bought_today_qty'] = bought; out['restore_shortfall_qty'] = shortfall
    if len(out) != sum(out.action_status.value_counts().to_dict().values()):
        raise AssertionError('Status conservation failed')
    return out, state


def iter_prediction_days(path: Path, split: str, validation_labels: bool = False):
    """One row group/day. Holdout reads only whitelisted causal columns."""
    if split not in ('validation', 'holdout') or (split == 'holdout' and validation_labels):
        raise ValueError('Labels are only allowed for validation')
    parquet = pq.ParquetFile(path)
    names = set(parquet.schema_arrow.names)
    if not set(CAUSAL_COLUMNS).issubset(names):
        raise ValueError('Prediction schema lacks causal fields')
    for group in range(parquet.num_row_groups):
        key = parquet.read_row_group(group, columns=['split_slice', 'date']).to_pandas()
        if key.empty or key.split_slice.nunique() != 1 or key.date.nunique() != 1:
            raise ValueError('Row group must contain exactly one date and split')
        if key.split_slice.iloc[0] != split:
            continue
        columns = list(CAUSAL_COLUMNS) + (['actual_return'] if validation_labels else [])
        frame = parquet.read_row_group(group, columns=columns).to_pandas()
        yield frame


def require_validation(frame: pd.DataFrame) -> None:
    if frame.empty or not frame.split_slice.eq('validation').all():
        raise ValueError('Calibration accepts validation rows only')
