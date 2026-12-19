"""Day 6 execution prices, fee ledger and comparable passive account."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ExecutionCostConfig:
    price_mode: str = 'best_bid_ask'
    extra_slippage_bps: float = 0.0
    commission_rate: float = 0.0001
    min_commission: float = 0.0
    transfer_fee_rate: float = 0.00001
    stamp_duty_rate: float = 0.0005

    def __post_init__(self):
        if self.price_mode not in ('midquote', 'best_bid_ask'):
            raise ValueError('Invalid price mode')
        for name in ('extra_slippage_bps', 'commission_rate', 'min_commission',
                     'transfer_fee_rate', 'stamp_duty_rate'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'Invalid {name}')

    @classmethod
    def paper(cls, price_mode='midquote', extra_slippage_bps=0.0):
        return cls(price_mode, extra_slippage_bps, 0.0, 0.0, 0.0, 0.0)

    def price(self, quote: dict, side: str) -> float:
        if side not in ('BUY', 'SELL'):
            raise ValueError('Invalid side')
        p = float(quote['midquote'] if self.price_mode == 'midquote' else
                  quote['ask_price_1'] if side == 'BUY' else quote['bid_price_1'])
        p *= 1 + (1 if side == 'BUY' else -1) * self.extra_slippage_bps / 10_000
        if not math.isfinite(p) or p <= 0:
            raise ValueError('Invalid execution price')
        return p

    def fees(self, side: str, qty: int, price: float) -> dict[str, float]:
        notional = qty * price
        commission = max(self.min_commission, notional * self.commission_rate) if qty else 0.0
        transfer = notional * self.transfer_fee_rate
        stamp = notional * self.stamp_duty_rate if side == 'SELL' else 0.0
        return {'commission': commission, 'transfer_fee': transfer,
                'stamp_duty': stamp, 'total': commission + transfer + stamp}


@dataclass
class AShareAccount:
    cash: float
    sellable_qty: int
    bought_today_qty: int
    initial_cash: float
    initial_equity: float
    p0: float
    base_qty: int
    gross_cash: float
    cost_basis: float
    realized_pnl: float = 0.0
    total_fees: float = 0.0
    total_commission: float = 0.0
    total_stamp_duty: float = 0.0
    total_transfer_fee: float = 0.0
    trade_count: int = 0
    turnover_notional: float = 0.0

    @classmethod
    def initialize(cls, p0: float, base_qty: int, max_position_qty: int,
                   cash_buffer: float = 1.20):
        if not (p0 > 0 and base_qty >= 0 and max_position_qty >= base_qty and cash_buffer >= 1):
            raise ValueError('Invalid opening capital')
        cash = (max_position_qty - base_qty) * p0 * cash_buffer
        return cls(cash, base_qty, 0, cash, cash + base_qty * p0,
                   p0, base_qty, cash, base_qty * p0)

    @property
    def total_qty(self):
        return self.sellable_qty + self.bought_today_qty

    def roll_new_day(self):
        self.sellable_qty += self.bought_today_qty
        self.bought_today_qty = 0

    def fill(self, side: str, qty: int, price: float, costs: ExecutionCostConfig):
        if qty <= 0:
            raise ValueError('Fill must be positive')
        fees = costs.fees(side, qty, price)
        notional = qty * price
        if side == 'BUY':
            if self.cash + 1e-9 < notional + fees['total']:
                raise ValueError('Insufficient cash')
            self.cash -= notional + fees['total']
            self.gross_cash -= notional
            self.bought_today_qty += qty
            self.cost_basis += notional
        elif side == 'SELL':
            if self.sellable_qty < qty:
                raise ValueError('T+1 sellable limit')
            self.cash += notional - fees['total']
            self.gross_cash += notional
            average_cost = self.cost_basis / self.total_qty
            self.realized_pnl += (price - average_cost) * qty
            self.cost_basis -= average_cost * qty
            self.sellable_qty -= qty
        else:
            raise ValueError('Invalid side')
        self.total_commission += fees['commission']
        self.total_transfer_fee += fees['transfer_fee']
        self.total_stamp_duty += fees['stamp_duty']
        self.total_fees += fees['total']
        self.trade_count += 1
        self.turnover_notional += notional
        self.assert_ledger(price)
        return fees

    def equity(self, midquote: float) -> float:
        return self.cash + self.total_qty * midquote

    def assert_ledger(self, midquote: float) -> float:
        gross_pnl = self.gross_cash + self.total_qty * midquote - self.initial_equity
        error = (self.equity(midquote) - self.initial_equity) - (gross_pnl - self.total_fees)
        if abs(error) >= 1e-6 or self.cash < -1e-9 or min(self.sellable_qty, self.bought_today_qty) < 0:
            raise AssertionError(f'Account conservation error: {error}')
        return error


@dataclass(frozen=True)
class PassiveHoldBenchmark:
    initial_cash: float
    base_qty: int
    p0: float

    @classmethod
    def from_account(cls, account: AShareAccount):
        return cls(account.initial_cash, account.base_qty, account.p0)

    @property
    def initial_equity(self):
        return self.initial_cash + self.base_qty * self.p0

    def equity(self, close_midquote: float):
        return self.initial_cash + self.base_qty * close_midquote

    def compare(self, account: AShareAccount, close_midquote: float):
        active_equity = account.equity(close_midquote)
        passive_equity = self.equity(close_midquote)
        return {'strategy_return': active_equity / self.initial_equity - 1,
                'passive_return': passive_equity / self.initial_equity - 1,
                'active_excess_return': (active_equity - passive_equity) / self.initial_equity,
                'active_excess_pnl': active_equity - passive_equity,
                't0_turnover_efficiency': ((active_equity - passive_equity) / account.turnover_notional
                                           if account.turnover_notional else 0.0)}


@dataclass
class PaperBidirectionalAccount:
    pos: int = 0
    daily_cash_pnl: float = 0.0
    open_midquote: float = 0.0
    cumulative_additive_return: float = 0.0
    cumulative_compound_factor: float = 1.0
    compounding_valid: bool = True
    trade_count: int = 0

    def open_day(self, p0: float):
        if self.pos:
            raise AssertionError('Previous paper day did not flatten')
        self.daily_cash_pnl = 0.0
        self.open_midquote = p0
        self.trade_count = 0

    def fill(self, side: str, qty: int, price: float):
        self.pos += qty if side == 'BUY' else -qty
        if abs(self.pos) > 1:
            raise ValueError('Paper position limit')
        self.daily_cash_pnl += (-1 if side == 'BUY' else 1) * qty * price
        self.trade_count += 1

    def close_day(self):
        if self.pos:
            raise AssertionError('Unflattened paper position; daily return undefined')
        daily_return = self.daily_cash_pnl / self.open_midquote
        self.cumulative_additive_return += daily_return
        if self.compounding_valid and daily_return > -1:
            self.cumulative_compound_factor *= 1 + daily_return
        else:
            self.compounding_valid = False
            self.cumulative_compound_factor = math.nan
        return {'daily_cash_pnl': self.daily_cash_pnl, 'daily_return': daily_return,
                'cumulative_additive_return': self.cumulative_additive_return,
                'cumulative_compound_return': self.cumulative_compound_factor - 1,
                'compounding_valid': self.compounding_valid}
