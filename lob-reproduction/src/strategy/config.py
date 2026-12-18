"""Validated, serializable Day 5 signal rule configuration."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import json
import math


class StrategyMode(str, Enum):
    PAPER = 'paper_bidirectional'
    ASHARE = 'ashare_t1_base'


@dataclass(frozen=True)
class SignalRuleConfig:
    mode: StrategyMode
    model: str = 'M1_baseline'
    kappa: float = 0.0
    min_abs_threshold: float = 0.0
    cooldown_ms: int = 0
    cooldown_events: int = 0
    max_daily_trades: int = 1_000_000
    max_daily_turnover_qty: int = 100_000_000
    unit_shares: int = 1
    lot_size: int = 100
    order_qty: int = 100
    base_qty: int = 1000
    max_position_qty: int = 2000
    eod_flat_time: str = '14:56:00'
    ashare_eod_time: str = '14:55:00'
    eod_action: str = 'restore_base'
    force_eod_on_last_row: bool = True
    eod_bypass_daily_cap: bool = True

    def __post_init__(self):
        object.__setattr__(self, 'mode', StrategyMode(self.mode))
        if self.model not in ('M1_baseline', 'M2_near', 'M3_near_far',
                              'R_H1a', 'R_H1b', 'R_H2a', 'R_H2b'):
            raise ValueError('Unknown forecast model')
        if not math.isfinite(self.kappa) or self.kappa < 0:
            raise ValueError('kappa must be finite and nonnegative')
        if not math.isfinite(self.min_abs_threshold) or self.min_abs_threshold < 0:
            raise ValueError('min_abs_threshold must be finite and nonnegative')
        for field in ('cooldown_ms', 'cooldown_events', 'max_daily_trades',
                      'max_daily_turnover_qty', 'unit_shares', 'lot_size',
                      'order_qty', 'base_qty', 'max_position_qty'):
            value = getattr(self, field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f'{field} must be a nonnegative integer')
        if not self.unit_shares or not self.lot_size or not self.order_qty:
            raise ValueError('Trade sizes must be positive')
        if self.mode == StrategyMode.ASHARE:
            if self.eod_action != 'restore_base':
                raise ValueError('Only restore_base is supported')
            if any(q % self.lot_size for q in (self.order_qty, self.base_qty,
                                               self.max_position_qty, self.max_daily_turnover_qty)):
                raise ValueError('A-share quantities must be whole lots')
            if self.base_qty > self.max_position_qty:
                raise ValueError('base_qty exceeds max_position_qty')
        for field in ('eod_flat_time', 'ashare_eod_time'):
            value = getattr(self, field)
            try:
                hour, minute, second = map(int, value.split(':'))
            except (ValueError, AttributeError):
                raise ValueError(f'{field} must be HH:MM:SS') from None
            if not (13 <= hour <= 14 and 0 <= minute < 60 and 0 <= second < 60):
                raise ValueError(f'{field} outside afternoon session')

    def to_dict(self) -> dict:
        result = asdict(self)
        result['mode'] = self.mode.value
        return result

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_dict(cls, payload: dict) -> 'SignalRuleConfig':
        if set(payload) != set(cls.__dataclass_fields__):
            raise ValueError('Rule fields differ from the locked schema')
        return cls(**payload)

    @classmethod
    def from_json(cls, payload: str) -> 'SignalRuleConfig':
        return cls.from_dict(json.loads(payload))
