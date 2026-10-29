"""Deterministic legal post-trade 20-level LOB snapshots for code validation."""

from __future__ import annotations
import numpy as np
import pandas as pd


def generate_synthetic_snapshots(n_trades: int = 500,
                                 symbols: tuple[str, ...] = ("SYN_A", "SYN_B"),  # symbol是股票代码
                                 dates: tuple[str, ...] = ("2026-01-05", "2026-01-06"),
                                 seed: int = 2026,) -> pd.DataFrame:
    """Generate internally consistent data, not evidence for paper conclusions."""
    if n_trades < 10:
        raise ValueError("n_trades must be at least 10 per symbol/day")
    rng = np.random.default_rng(seed)
    records = []

    for symbol_number, symbol in enumerate(symbols):
        for day_number, date in enumerate(dates):
            # mid是股票的初始中间价，生成的数据每只股票每天不一样
            mid = 100.0 + 7.0 * symbol_number + 0.25 * day_number
            direction = int(rng.choice([-1, 1]))
            base_time = pd.Timestamp(f"{date} 09:00:00")    # 每天的初始时间
            elapsed_ms = 0  # 初始化经过的毫秒数，之后会累加
            for seq in range(1, n_trades + 1):
                if rng.random() > 0.75:
                    direction *= -1
                innovation = rng.normal(0.0, 0.00008)
                mid *= np.exp(0.000025 * direction + innovation)
                spread = 0.010 + rng.uniform(0.001, 0.006)
                ask_step = rng.uniform(0.006, 0.018)
                bid_step = rng.uniform(0.006, 0.018)
                elapsed_ms += int(rng.integers(0, 8))  # 时间间隔增量取值，0ms指两笔交易可能同时发生

                row = {
                    "symbol": symbol,
                    "date": date,
                    "timestamp": base_time + pd.Timedelta(milliseconds=elapsed_ms),
                    "trade_seq": seq,
                    "trade_direction": direction,
                }

                for level in range(1, 21):
                    row[f"ask_price_{level}"] = mid + spread / 2 + (level - 1) * ask_step
                    row[f"bid_price_{level}"] = mid - spread / 2 - (level - 1) * bid_step
                    # Positive, heterogeneous depth creates independently varying slopes.
                    row[f"ask_qty_{level}"] = int(rng.integers(50, 1500))
                    row[f"bid_qty_{level}"] = int(rng.integers(50, 1500))
                records.append(row)
    return pd.DataFrame.from_records(records)   # from_records()方法将记录列表转换为DataFrame对象
