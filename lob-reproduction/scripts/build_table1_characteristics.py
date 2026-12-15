"""Stream stock/days into an A-share, continuous-session adaptation of Table 1."""
from __future__ import annotations

import argparse
from collections.abc import Iterable
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(name, '1')

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.chunking import iter_symbol_days
from src.data_processing import assign_trading_sessions
from src.streaming_pipeline import peak_working_set_mb
from src.variables import compute_variables

SESSIONS = [{'name': 'morning', 'start': '09:30:00', 'end': '11:30:00'},
            {'name': 'afternoon', 'start': '13:00:00', 'end': '14:57:00'}]
TABLE_COLUMNS = [
    'symbol', 'trading_days', 'avg_midquote_cny', 'avg_daily_trades',
    'avg_daily_volume_shares', 'avg_daily_amount_cny', 'avg_intraday_return_pct',
    'std_intraday_return_pct', 'avg_spread_cny', 'avg_relative_spread_bps',
    'avg_relative_tick_bps', 'zero_return_rate', 'incomplete_20lvl_rate',
]


def continuous_snapshots(frame: pd.DataFrame) -> pd.DataFrame:
    """Filter first, then use the shared strict half-open session assigner."""
    timestamp = pd.to_datetime(frame['timestamp'])
    seconds = (timestamp.dt.hour * 3600 + timestamp.dt.minute * 60
               + timestamp.dt.second + timestamp.dt.microsecond / 1e6)
    mask = (seconds.ge(34200) & seconds.lt(41400)) | (seconds.ge(46800) & seconds.lt(53820))
    return assign_trading_sessions(frame.loc[mask], SESSIONS)


def _complete_sum(values: pd.Series | None, *, positive: bool = False) -> float:
    if values is None:
        return float('nan')
    numeric = pd.to_numeric(values, errors='coerce').to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric <= 0 if positive else numeric < 0).any():
        return float('nan')
    return float(numeric.sum())


def _sum_or_nan(series: pd.Series) -> float:
    return float(series.sum(min_count=len(series)))


def aggregate_characteristics(
    chunks: Iterable[tuple[str, str, pd.DataFrame]],
    *, baseline_compute=None, progress: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Keep only per-day scalar summaries; never concatenate monthly snapshots.

    Prices/spreads/ticks are transaction-snapshot weighted within each stock;
    daily volume/trade counts and first-to-last returns are equal-day weighted.
    Final Mean/Median/Min/Max summarize stock rows, never pooled transactions.
    """
    daily, seen = [], set()
    rows_in = excluded = largest_chunk = compared_rows = compared_days = 0
    missing_volume_days = missing_amount_days = best_bad = 0
    for symbol, date, raw in chunks:
        key = str(symbol), str(date)
        if key in seen:
            raise ValueError(f'Duplicate stock/day chunk: {key}')
        seen.add(key)
        rows_in += len(raw)
        largest_chunk = max(largest_chunk, len(raw))
        if raw.empty:
            continue
        if raw['symbol'].astype(str).nunique() != 1 or raw['date'].astype(str).nunique() != 1:
            raise ValueError('Each chunk must contain exactly one stock/day')
        if str(raw['symbol'].iloc[0]) != str(symbol) or str(raw['date'].iloc[0]) != str(date):
            raise ValueError('Chunk key differs from its snapshot identifiers')
        prepared = continuous_snapshots(raw)
        excluded += len(raw) - len(prepared)
        del raw
        if prepared.empty:
            continue
        data = compute_variables(prepared)
        if baseline_compute is not None:
            old = baseline_compute(prepared)
            # Exact, dtype-aware equality, including masks, returns and all old
            # raw/log slopes. The new columns are intentionally not compared.
            pd.testing.assert_frame_equal(data[list(old.columns)], old, check_exact=True)
            compared_rows += len(old)
            compared_days += 1
            del old
        del prepared
        valid = data['best_quote_valid']
        quote_mid = ((data['bid_price_1'] + data['ask_price_1']) / 2).where(valid)
        available = quote_mid.dropna()
        intraday = (float((np.log(available.iloc[-1]) - np.log(available.iloc[0])) * 100)
                    if len(available) else float('nan'))
        quantity = _complete_sum(data.get('trade_quantity'))
        amount = (_complete_sum(data.get('trade_amount'))
                  if {'trade_price', 'trade_quantity'}.issubset(data) else float('nan'))
        missing_volume_days += int(not np.isfinite(quantity))
        missing_amount_days += int(not np.isfinite(amount))
        best_bad += int((~valid).sum())
        daily.append({
            'symbol': str(symbol), 'date': str(data['date'].iloc[0]), 'trades': len(data),
            'volume_shares': quantity, 'amount_cny': amount,
            'intraday_return_pct': intraday, 'best_quote_observations': int(valid.sum()),
            'midquote_sum': float(quote_mid.sum()),
            'spread_sum': float(data['bid_ask_spread'].sum()),
            'relative_spread_bps_sum': float(data['relative_spread'].sum() * 10000),
            'relative_tick_bps_sum': float((0.01 / quote_mid * 10000).sum()),
            'valid_20lvl': int(data['book_valid'].sum()),
            'usable_returns': int(data['return'].notna().sum()),
            'zero_returns': int(data['return'].eq(0).sum()),
        })
        if progress and len(daily) % 10 == 0:
            print(f'Table 1 {len(daily)} stock/days; {rows_in:,} input snapshots', flush=True)
        del data
    if not daily:
        raise ValueError('No continuous-session snapshots in the input')
    day_table = pd.DataFrame(daily).sort_values(['symbol', 'date']).reset_index(drop=True)
    records = []
    for symbol, days in day_table.groupby('symbol', sort=True):
        count = len(days)
        quote_n = int(days['best_quote_observations'].sum())
        n = int(days['trades'].sum())
        return_n = int(days['usable_returns'].sum())
        records.append({
            'symbol': symbol, 'trading_days': count,
            'avg_midquote_cny': days['midquote_sum'].sum() / quote_n if quote_n else np.nan,
            'avg_daily_trades': days['trades'].mean(),
            'avg_daily_volume_shares': _sum_or_nan(days['volume_shares']) / count,
            'avg_daily_amount_cny': _sum_or_nan(days['amount_cny']) / count,
            'avg_intraday_return_pct': days['intraday_return_pct'].mean(),
            'std_intraday_return_pct': days['intraday_return_pct'].std(ddof=1),
            'avg_spread_cny': days['spread_sum'].sum() / quote_n if quote_n else np.nan,
            'avg_relative_spread_bps': days['relative_spread_bps_sum'].sum() / quote_n if quote_n else np.nan,
            'avg_relative_tick_bps': days['relative_tick_bps_sum'].sum() / quote_n if quote_n else np.nan,
            'zero_return_rate': days['zero_returns'].sum() / return_n if return_n else np.nan,
            'incomplete_20lvl_rate': 1 - days['valid_20lvl'].sum() / n,
        })
    stocks = pd.DataFrame(records, columns=TABLE_COLUMNS)
    numeric = stocks.drop(columns='symbol')
    summaries = []
    for label, operation in [('Mean', 'mean'), ('Median', 'median'), ('Min', 'min'), ('Max', 'max')]:
        summaries.append({'symbol': label, **getattr(numeric, operation)().to_dict()})
    table = pd.concat([stocks, pd.DataFrame(summaries, columns=TABLE_COLUMNS)], ignore_index=True)
    audit = {'stock_days': len(day_table), 'stocks': len(stocks), 'input_rows': rows_in,
             'continuous_rows': int(day_table['trades'].sum()), 'excluded_outside_sessions': excluded,
             'max_chunk_rows': largest_chunk, 'invalid_best_quotes': best_bad,
             'invalid_20lvl': int((day_table['trades'] - day_table['valid_20lvl']).sum()),
             'usable_returns': int(day_table['usable_returns'].sum()),
             'zero_returns': int(day_table['zero_returns'].sum()),
             'missing_or_invalid_volume_stock_days': missing_volume_days,
             'missing_or_invalid_amount_stock_days': missing_amount_days,
             'raw_month_loaded_at_once': False,
             'baseline_default_equivalence': {'enabled': baseline_compute is not None,
                                              'stock_days': compared_days, 'rows': compared_rows,
                                              'exact_all_old_columns': baseline_compute is not None}}
    return table, day_table, audit


def load_frozen_compute(path: Path):
    specification = importlib.util.spec_from_file_location('src._day1_frozen_variables', path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module.compute_variables


def table_notes() -> str:
    return '''# A 股简版 Table 1：统计口径与限制

- 仅使用原逐笔成交后快照；一行对应一笔成交，不以 bar 行数冒充交易笔数。
- 时段：[09:30,11:30)、[13:00,14:57)，先过滤再调用共享 session 规则。
- 每股价格、买卖一档价差、相对价差和相对最小跳动：按有效最优报价的逐笔快照等权，不是时间加权；远端缺档不删除合法一档报价。
- 日均笔数/股数/成交额：先每日计数或求和，再对观测到的交易日等权；缺整日文件不能被本表自动识别成零交易日。
- 日内收益：每日首个到末个有效最优报价中间价的自然对数差乘 100；标准差为跨日样本标准差（ddof=1），不是 5 分钟已实现波动率，也不是含隔夜的收盘到收盘收益。
- 相对价差 = (卖一−买一)/中间价×10000；相对最小跳动 = 0.01/中间价×10000，逐快照算比值后平均，单位 bp（基点）。0.01 元是本轮样本明确采用的报价单位假设，不外推至其他品种。
- 零收益率：沿用原完整 20 档有效、会话内相邻对数收益定义，先保留无效行再差分，不跨午休/隔夜/缺档；分母不是所有快照。
- incomplete_20lvl_rate 表示完整盘口无效占比（包括缺档、非法价量、交叉、斜率异常），不把所有无效都自动归因为物理缺档；本轮归因需与既有质量审计对账。
- 若任一股票日成交量/金额缺列或存在无效值，该股对应月度日均值保留 NaN，不把缺失当零。
- Mean/Median/Min/Max 对股票行等权；不将汇总行再次参与统计，NaN 的有效覆盖需结合审计文件解释。
- 市值、流通股本、换手率和前收盘主数据缺失：不推测、不填造。本表是 A 股适配补充，不是原文 Compustat 市值/换手率/日收益 Table 1 的完整复刻。
- 后续策略还需信号后的延迟报价；本表和新保存的一档报价不等于已经实现延迟成交查询或策略回测。
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('data/raw/backtest_lob_20_month.parquet'))
    parser.add_argument('--output', type=Path, default=Path('outputs/day1_audit/table1_stock_characteristics.csv'))
    parser.add_argument('--baseline-variables', type=Path, help='Optional frozen variables.py for exact per-stock/day default equivalence')
    args = parser.parse_args()
    input_path = (ROOT / args.input).resolve()
    output_path = (ROOT / args.output).resolve()
    # Day 1 must not accidentally overwrite any completed experiment.
    if not output_path.is_relative_to((ROOT / 'outputs/day1_audit').resolve()):
        raise ValueError('Day 1 outputs must stay under outputs/day1_audit')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    baseline = load_frozen_compute(args.baseline_variables.resolve()) if args.baseline_variables else None
    table, daily, audit = aggregate_characteristics(iter_symbol_days(input_path), baseline_compute=baseline, progress=True)
    partial = output_path.with_suffix('.csv.partial')
    table.to_csv(partial, index=False)
    partial.replace(output_path)
    daily.to_csv(output_path.with_name(output_path.stem + '_by_day.csv'), index=False)
    output_path.with_name(output_path.stem + '_notes.md').write_text(table_notes(), encoding='utf-8')
    audit.update({'created_utc': datetime.now(timezone.utc).isoformat(), 'input': str(input_path),
                  'elapsed_seconds': time.perf_counter() - started,
                  'peak_working_set_mb': peak_working_set_mb(),
                  'unavailable_master_data': ['market_capitalization', 'shares_outstanding', 'turnover_rate', 'previous_close']})
    output_path.with_name(output_path.stem + '_audit.json').write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print(table.to_string(index=False), flush=True)
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    print('Market cap / shares outstanding / turnover / prior close unavailable; no fabricated values.', flush=True)


if __name__ == '__main__':
    main()
