"""Day 8 bounded friction stress test; all artifacts remain under Day 8 output."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.audit_day1_baseline import fingerprint
from scripts.run_day6_execution import CLOCK_RAW, snapshot_index
from scripts.run_day7_backtest import prediction_groups
from src.strategy.backtest import ASHARE_MODELS, HOLDOUT_DATES, load_locked_rules, sha256
from src.strategy.config import SignalRuleConfig
from src.strategy.stress_audit import (AUDIT_SCENARIOS, BUCKETS, SCENARIOS,
                                       current_state, daily_fill_attribution,
                                       run_stress_day, summarize_stress, waterfall)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT = ROOT / 'outputs/day8_stress_audit'
MANIFEST = OUT / 'frozen_pre_day8_manifest.json'
FROZEN_SOURCES = ('src/strategy/signals.py', 'src/paper_data.py',
                  'src/strategy/quotes.py', 'src/strategy/accounting.py',
                  'src/strategy/execution.py', 'src/strategy/backtest.py',
                  'scripts/run_day7_backtest.py',
                  'outputs/day5_signals/locked_strategy_rules.json')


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
                'scope': 'Pre-Day8 data and outputs, excluding outputs/day8_stress_audit',
                'files': [fingerprint(p) for p in paths],
                'frozen_source_sha256': {name: sha256(ROOT / name) for name in FROZEN_SOURCES}}
    write_json(MANIFEST, manifest)
    return manifest


def verify_integrity(manifest: dict) -> dict:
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
    write_json(OUT / 'historical_integrity.json', result)
    if not result['passed']:
        raise AssertionError(result)
    return result


def _checkpoint(clock: str, symbol: str, kind: str) -> Path:
    folder = OUT / 'checkpoints' / clock
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f'{symbol}_{kind}.csv'


def run_all(lock: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One stock-day read, fanout to 30 frozen-signal execution cases."""
    all_days, all_buckets, all_stats = [], [], []
    for clock, filename in CLOCK_RAW.items():
        source, index = snapshot_index(ROOT / 'data/raw' / filename)
        paths = sorted((ROOT / 'outputs/day4_forecast/predictions' / clock).glob('*.parquet'))
        if len(paths) != 10:
            raise AssertionError(f'Expected ten prediction files for {clock}')
        configs = {model: SignalRuleConfig.from_dict(lock['ashare_t1_base_primary'][clock][model])
                   for model in ASHARE_MODELS}
        for number, prediction_path in enumerate(paths, 1):
            symbol = prediction_path.stem
            checkpoints = [_checkpoint(clock, symbol, kind)
                           for kind in ('stock_days', 'buckets', 'market_stats')]
            if all(path.exists() for path in checkpoints):
                days, buckets, stats = (pd.read_csv(path) for path in checkpoints)
                if len(days) == 8 * len(SCENARIOS) * len(ASHARE_MODELS):
                    all_days.append(days)
                    all_buckets.append(buckets)
                    all_stats.append(stats)
                    print(f'Day8 reused {clock} {number}/10 {symbol}', flush=True)
                    continue
            accounts, states, previous = {}, {}, {}
            day_rows, bucket_rows, market_rows = [], [], []
            pooled_predictions = {model: [] for model in ASHARE_MODELS}
            for frame in prediction_groups(prediction_path):
                if frame.split_slice.iloc[0] != 'holdout':
                    continue
                date = str(frame.date.iloc[0])[:10]
                if date not in HOLDOUT_DATES:
                    raise AssertionError(f'Unexpected Holdout date: {date}')
                key = (symbol, date.replace('-', ''))
                book = source.read_row_group(index[key], columns=[
                    'symbol', 'date', 'timestamp', 'trade_seq',
                    'bid_price_1', 'bid_qty_1', 'ask_price_1', 'ask_qty_1']).to_pandas()
                timeline = pd.read_parquet(ROOT / 'outputs/day6_execution/l1_quote_timelines'
                                           / symbol / f'{date}.parquet')
                l1 = book.set_index('trade_seq').loc[frame.trade_seq.to_numpy()]
                bid = l1.bid_price_1.to_numpy(dtype=float)
                ask = l1.ask_price_1.to_numpy(dtype=float)
                good = np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (bid < ask)
                spread = (ask[good] - bid[good]) / ((ask[good] + bid[good]) / 2) * 1e4
                for model in ASHARE_MODELS:
                    prediction = np.abs(frame[f'pred_{model}'].to_numpy(dtype=float)) * 1e4
                    prediction = prediction[np.isfinite(prediction)]
                    pooled_predictions[model].append(prediction)
                    market_rows.append({'clock': clock, 'symbol': symbol, 'date': date,
                                        'model': model, 'mean_relative_spread_bp': float(spread.mean()),
                                        'spread_n': len(spread),
                                        'p99_abs_prediction_bp': float(np.percentile(prediction, 99)),
                                        'pred_n': len(prediction)})
                    for scenario in SCENARIOS:
                        case = (scenario.name, model)
                        prior = previous.get(case)
                        detail, states[case], accounts[case], result = run_stress_day(
                            frame, book, timeline, configs[model], scenario,
                            accounts.get(case), states.get(case), prior)
                        result.update({'clock': clock, 'model': model, 'scenario': scenario.name,
                                       'window': 'holdout_8d'})
                        if scenario.name in AUDIT_SCENARIOS:
                            bucket_rows.extend(daily_fill_attribution(detail, result, prior))
                        previous[case] = current_state(result)
                        day_rows.append(result)
                del frame, book, timeline, l1
            if len(day_rows) != 8 * len(SCENARIOS) * len(ASHARE_MODELS):
                raise AssertionError(f'Incomplete Day8 stock: {clock} {symbol}')
            for row in market_rows:
                row['holdout_p99_abs_prediction_bp'] = float(np.percentile(
                    np.concatenate(pooled_predictions[row['model']]), 99))
            days, buckets, stats = map(pd.DataFrame, (day_rows, bucket_rows, market_rows))
            for path, table in zip(checkpoints, (days, buckets, stats)):
                table.to_csv(path, index=False)
            all_days.append(days)
            all_buckets.append(buckets)
            all_stats.append(stats)
            print(f'Day8 {clock} {number}/10 {symbol}', flush=True)
    return tuple(pd.concat(group, ignore_index=True) for group in
                 (all_days, all_buckets, all_stats))


def compare_day7(summary: pd.DataFrame):
    prior = pd.read_csv(ROOT / 'outputs/day7_backtest/holdout_ashare_summary.csv')
    differences = []
    for scenario, variant in (('S2_inst_0ms', '0ms'), ('S3_inst_100ms', '100ms'),
                              ('S4_inst_500ms', '500ms')):
        newer = summary[(summary.scenario == scenario) & (summary.stocks == 10)]
        older = prior[(prior.variant == variant) & (prior.stocks == 10)]
        merged = newer.merge(older, on=['clock', 'model', 'stocks'], suffixes=('_day8', '_day7'),
                             validate='one_to_one')
        if len(merged) != 9:
            raise AssertionError(f'Day7 comparison incomplete: {scenario}')
        for row in merged.itertuples(index=False):
            diff = abs(row.active_net_pnl_yuan_day8 - row.active_net_pnl_yuan_day7)
            bp = abs(row.active_excess_bp_day8 - row.active_excess_bp_day7)
            if diff >= 1e-10 or bp >= 1e-10 or row.fills_day8 != row.fills_day7:
                raise AssertionError(f'Day7 mismatch: {scenario} {row.clock} {row.model} {diff} {bp}')
            differences.append(max(diff, bp))
    return max(differences)


def stock_concentration(days: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scenario, clock, model), group in days[days.scenario.isin(
            ('S2_inst_0ms', 'S4_inst_500ms'))].groupby(['scenario', 'clock', 'model']):
        final = group.sort_values('date').groupby('symbol').tail(1)
        total_net = float(final.cum_active_net_pnl.sum())
        losses = float((-final.cum_active_net_pnl.clip(upper=0)).sum())
        for stock in final.itertuples(index=False):
            m = market[(market.clock == clock) & (market.model == model) &
                       (market.symbol == stock.symbol)]
            spread = float(np.average(m.mean_relative_spread_bp, weights=m.spread_n))
            rows.append({'scenario': scenario, 'clock': clock, 'model': model,
                         'symbol': stock.symbol, 'fills': int(group[group.symbol == stock.symbol].fills.sum()),
                         'turnover_yuan': float(stock.turnover_notional),
                         'gross_active_pnl_yuan': float(stock.cum_gross_active_pnl),
                         'fees_yuan': float(stock.total_fees),
                         'net_active_pnl_yuan': float(stock.cum_active_net_pnl),
                         'net_active_bp': float(stock.active_excess_bp),
                         'share_of_portfolio_net': float(stock.cum_active_net_pnl / total_net)
                         if total_net else np.nan,
                         'share_of_gross_losses': float(max(0, -stock.cum_active_net_pnl) / losses)
                         if losses else 0.,
                         'mean_relative_spread_bp': spread,
                         'holdout_p99_abs_prediction_bp': float(m.holdout_p99_abs_prediction_bp.iloc[0])})
    return pd.DataFrame(rows)


def daily_concentration(days: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scenario, clock, model), group in days[days.scenario.isin(
            ('S2_inst_0ms', 'S4_inst_500ms'))].groupby(['scenario', 'clock', 'model']):
        capital = float(group.sort_values('date').groupby('symbol').tail(1).initial_equity.sum())
        for date, part in group.groupby('date'):
            net = float(part.daily_active_net_pnl.sum())
            rows.append({'scenario': scenario, 'clock': clock, 'model': model,
                         'date': date, 'active_net_yuan': net,
                         'active_net_bp': net / capital * 1e4,
                         'fills': int(part.fills.sum()), 'fees_yuan': float(part.daily_fees.sum()),
                         'positive_day': net > 0})
    result = pd.DataFrame(rows).sort_values(['scenario', 'clock', 'model', 'date'])
    result['cumulative_active_bp'] = result.groupby(['scenario', 'clock', 'model']).active_net_bp.cumsum()
    result['drawdown_from_peak_bp'] = result.groupby(['scenario', 'clock', 'model']).cumulative_active_bp.transform(
        lambda value: value - np.maximum.accumulate(np.r_[0., value.to_numpy()])[1:])
    return result


def failure_modes(days: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = []
    selected = ('S2_inst_0ms', 'S3_inst_100ms', 'S5_inst_1000ms',
                'S8_retail_min5', 'S9_l1_part25')
    for (scenario, clock, model), group in days[days.scenario.isin(selected)].groupby(
            ['scenario', 'clock', 'model']):
        base = {'scenario': scenario, 'clock': clock, 'model': model,
                'intents': int(group.intents.sum()), 'fills': int(group.fills.sum()),
                'PARTIAL_FILL': int(group.partial_fills.sum())}
        for col in group.columns:
            if col.startswith('REJECTED_'):
                base[col] = int(group[col].fillna(0).sum())
        rows.append(base)
    paper = pd.read_csv(ROOT / 'outputs/day7_backtest/holdout_paper_stock_day.csv')
    bad = paper[(paper.symbol == 'SSE.STK.600010') & paper.end_pos.ne(0)]
    triggered = bad[bad.invalid_reason.eq('UNFLATTENED_TODAY')]
    propagated = bad[bad.invalid_reason.eq('UNFLATTENED_PREVIOUS_DAY')]
    rejection_cols = [col for col in triggered.columns if col.startswith('REJECTED_')]
    details = triggered.groupby(['clock', 'date'], dropna=False).agg(
        trigger_count=('end_pos', 'size'), end_position_examples=('end_pos', 'first')).reset_index()
    for col in rejection_cols:
        counts = triggered.groupby(['clock', 'date'])[col].sum(min_count=1).fillna(0)
        details[col] = [int(counts.loc[row.clock, row.date]) for row in details.itertuples()]
    coverage = {}
    for clock in CLOCK_RAW:
        path = ROOT / 'outputs/day4_forecast/predictions' / clock / 'SSE.STK.600010.parquet'
        f = next(frame for frame in prediction_groups(path)
                 if str(frame.date.iloc[0])[:10] == '2026-09-11')
        coverage[clock] = {'rows': len(f), 'last_prediction_timestamp': str(f.timestamp.iloc[-1]),
                           'afternoon_rows': int(f.session.eq('afternoon').sum())}
    for row in details.itertuples(index=False):
        rows.append({'scenario': 'PAPER_600010', 'clock': row.clock,
                     'model': 'all_locked_paper_cases', 'date': row.date,
                     'failure_mode': 'NO_AFTERNOON_PREDICTION_TO_TRIGGER_EOD_FLAT',
                     'trigger_count': int(row.trigger_count),
                     'last_prediction_timestamp': coverage[row.clock]['last_prediction_timestamp'],
                     'afternoon_prediction_rows': coverage[row.clock]['afternoon_rows']})
    payload = {'paper_600010_unflattened_by_clock_date': details.to_dict('records'),
               'paper_600010_trigger_total': len(triggered),
               'paper_600010_propagated_invalid_total': len(propagated),
               'paper_600010_affected_total': len(bad),
               'day4_prediction_coverage_2026_09_11': coverage,
               'interpretation': 'All three clocks stop near 09:35:30 on 2026-09-11 and have zero afternoon predictions; the frozen EOD rule cannot trigger. 09-14/15 are propagated invalid cases, not new failures.',
               'root_cause_limit': 'The existing summaries do not identify why the upstream prediction day ends at 09:35; do not infer an L1 rejection or repair data in this audit.'}
    return pd.DataFrame(rows), payload


def make_figures(summary: pd.DataFrame, stock: pd.DataFrame,
                 session: pd.DataFrame, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    scenarios = [s.name for s in SCENARIOS]
    fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True)
    for ax, clock in zip(axes, CLOCK_RAW):
        for model, color in (('M1_baseline', '#3564a1'), ('M3_near_far', '#d76b32')):
            part = summary[(summary.clock == clock) & (summary.model == model) &
                           (summary.stocks == 10)].set_index('scenario')
            ax.plot(range(10), part.loc[scenarios, 'active_excess_bp'],
                    marker='o', color=color, label=model.split('_')[0])
        ax.axhline(0, color='black', linewidth=.8, linestyle='--')
        ax.axvspan(5.5, 8.5, color='#f1dfd0', alpha=.3)
        ax.set_ylabel(f'{clock}\nActive excess (bp)')
        ax.grid(axis='y', alpha=.2)
        ax.legend()
    axes[-1].set_xticks(range(10), [s.split('_')[0] for s in scenarios])
    axes[-1].set_xlabel('Predeclared friction scenario S0–S9 (S6/7: +2/+5bp; S8: retail min ¥5)')
    fig.suptitle('Locked A-share Holdout friction ladder | 10 stocks | execution paths may differ')
    fig.tight_layout()
    fig.savefig(folder / 'fig1_stress_friction_ladder.png', dpi=300)
    plt.close(fig)

    chosen = stock[(stock.scenario == 'S2_inst_0ms') & (stock.clock == 'tick') &
                   (stock.model == 'M3_near_far')].sort_values('symbol')
    buckets = session[(session.scenario == 'S2_inst_0ms') & (session.clock == 'tick') &
                      (session.model == 'M3_near_far')].set_index('bucket').loc[list(BUCKETS)]
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    x = np.arange(len(chosen))
    axes[0].bar(x, chosen.gross_active_pnl_yuan, color='#3564a1', label='Gross active P&L')
    axes[0].bar(x, -chosen.fees_yuan, bottom=chosen.gross_active_pnl_yuan,
                color='#d76b32', label='Fees (deducted)')
    axes[0].scatter(x, chosen.net_active_pnl_yuan, color='black', marker='_',
                    s=80, label='Net active P&L')
    axes[0].set_xticks(x, chosen.symbol.str[-6:], rotation=45)
    axes[0].set_title('S2 tick M3 | stock net active P&L and fees (CNY)')
    axes[0].legend(fontsize=8)
    axes[0].axhline(0, color='black', linewidth=.8)
    axes[0].annotate('600010', xy=(list(chosen.symbol.str[-6:]).index('600010'),
                                 chosen.loc[chosen.symbol.str.endswith('600010'),
                                            'net_active_pnl_yuan'].iloc[0]),
                     xytext=(.5, .9), textcoords='axes fraction',
                     arrowprops={'arrowstyle': '->'})
    axes[1].bar(range(5), buckets.net_contribution_yuan, color='#70a88e')
    twin = axes[1].twinx()
    twin.plot(range(5), buckets.fills, color='#d76b32', marker='o', label='Fills')
    axes[1].set_xticks(range(5), ['09:30', '10:30', '13:00', '13:57', 'EOD'], rotation=35)
    axes[1].set_ylabel('Net contribution to daily-close mark (CNY)')
    twin.set_ylabel('Filled orders')
    axes[1].set_title('S2 tick M3 | intraday attribution incl. EOD restore')
    fig.tight_layout()
    fig.savefig(folder / 'fig2_stock_and_session_attribution.png', dpi=300)
    plt.close(fig)


def write_report(summary: pd.DataFrame, waterfall_table: pd.DataFrame,
                 stock: pd.DataFrame, daily: pd.DataFrame, session: pd.DataFrame,
                 failure: pd.DataFrame, paper_failure: dict, comparison_error: float):
    lines = ['# Day 8：锁定 A 股 Holdout 的摩擦压力与失效审计', '',
             'Day 5 信号规则不变；仅改变事先列出的执行摩擦。S0–S9 共 10 种情景，三时钟、三模型；不是再次调参。',
             '全部主动超额相对同本金同底仓的零交易被动持有。情景间成交路径可能不同，瀑布差值是情景差而非严格的同路径因果成本。',
             f'Day 7 S2/S3/S4 逐位对账最大误差 {comparison_error:.3g}（元或 bp），成交数一致。', '',
             '## 摩擦阶梯（十股，bp）', '',
             '| 时钟 | 模型 | S0 中间价 | S1 零费买卖价 | S2 机构基准 | S5 1 秒 | S7 +5bp | S8 散户 ¥5 | S9 L1 25% |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for clock in CLOCK_RAW:
        for model in ASHARE_MODELS:
            part = summary[(summary.clock == clock) & (summary.model == model) &
                           (summary.stocks == 10)].set_index('scenario')
            names = ('S0_mid_zero_fee', 'S1_bba_zero_fee', 'S2_inst_0ms',
                     'S5_inst_1000ms', 'S7_inst_slip5bp', 'S8_retail_min5', 'S9_l1_part25')
            vals = [part.loc[name, 'active_excess_bp'] for name in names]
            lines.append(f'| {clock} | {model} | ' + ' | '.join(f'{v:.3f}' for v in vals) + ' |')
    zero_fee = waterfall_table[waterfall_table.stocks == 10]
    lines += ['', f"即使只取消显式费用、仍按买一/卖一成交（S1），{int(zero_fee.s1_zero_fee_still_negative.sum())}/9 个时钟×模型仍跑输被动持有；中间价 S0 是不可直接成交的零摩擦参照，路径变化时不是严格数学上界。",
              '真实价差、机构税费、延迟与额外滑点、5 元最低佣金的各层情景差值见 `friction_waterfall_decomposition.csv`。',
              '延迟或 L1 截断可能改变整条库存路径，因此净超额不保证逐情景单调；不得选表现较好的压力情景当策略优化。', '',
              '## 集中度与尾盘还原', '']
    main = stock[(stock.scenario == 'S2_inst_0ms') & (stock.clock == 'tick') &
                 (stock.model == 'M3_near_far')]
    loss_rank = main.sort_values('net_active_pnl_yuan')
    losers = int((main.net_active_pnl_yuan < 0).sum())
    no_trade = int(main.fills.eq(0).sum())
    lines.append(f"逐笔 M3 机构基准下 {losers}/10 只股票净主动盈亏为负、{no_trade}/10 只零成交；最大亏损股 {loss_rank.iloc[0].symbol[-6:]} 为 {loss_rank.iloc[0].net_active_pnl_yuan:.2f} 元，"
                 f"其在所有亏损股亏损总额中的占比 {loss_rank.iloc[0].share_of_gross_losses:.1%}；前二亏损股合计 {loss_rank.head(2).share_of_gross_losses.sum():.1%}。")
    spread_dominant = int((main.holdout_p99_abs_prediction_bp < main.mean_relative_spread_bp).sum())
    lines.append(f'逐股比较 Holdout |预测值| P99 与平均相对买卖价差，逐笔 M3 有 {spread_dominant}/10 只股票的前者更小；两者并非同一收益期限，故仅为执行难度诊断。')
    d = daily[(daily.scenario == 'S2_inst_0ms') & (daily.clock == 'tick') &
              (daily.model == 'M3_near_far')]
    worst = d.loc[d.active_net_yuan.idxmin()]
    lines.append(f"八日中 {int(d.positive_day.sum())} 日主动超额为正；最差单日 {worst.date} 为 {worst.active_net_yuan:.2f} 元 ({worst.active_net_bp:.3f} bp)，累计主动超额路径最大回撤 {d.drawdown_from_peak_bp.min():.3f} bp。")
    b = session[(session.scenario == 'S2_inst_0ms') & (session.clock == 'tick') &
                (session.model == 'M3_near_far')].set_index('bucket')
    eod = b.loc['EOD_RESTORE']
    lines.append(f"尾盘底仓还原贡献 {int(eod.fills)} 笔模拟成交、{eod.fees_yuan:.2f} 元费用、{eod.net_contribution_yuan:.2f} 元按当日收盘中间价盯市的净贡献；"
                 '五桶含隔夜主动库存的开盘持有盯市项，合计与日主动净超额严格对账。')
    lines += ['', '## 执行失效与边界', '']
    for scenario in ('S3_inst_100ms', 'S9_l1_part25'):
        f = failure[failure.scenario == scenario]
        l1 = int(f.get('REJECTED_INSUFFICIENT_L1_QTY', pd.Series(dtype=float)).sum())
        partial = int(f.PARTIAL_FILL.sum())
        lines.append(f'- {scenario}：一档量不足拒单 {l1} 次，部分成交 {partial} 次（各配置重复使用市场数据，计数不可视作独立真实委托）。')
    lines.append(f"- 600010 论文双向模式在 2026-09-11 当日首次未平仓 {paper_failure['paper_600010_trigger_total']} 个配置×股票日；"
                 f"09-14/15 另有 {paper_failure['paper_600010_propagated_invalid_total']} 条因前日未平仓而冻结，合计受影响 {paper_failure['paper_600010_affected_total']} 条。"
                 '三个时钟的 09-11 预测数据都只到上午约 09:35:30、下午预测行数为 0，冻结的尾盘平仓逻辑无机会触发；这不是已经证明的 L1 拒单。具体覆盖与拒单计数见 `failure_modes_audit.json`；未重跑论文 168 组。')
    lines += ['', '逐股平均相对价差与 Holdout |预测值| P99、完整 10/9 股对照、全部压力情景详见 CSV。',
              '本报告是已观察月份的探索性执行压力审计，不是新月份盲测，也不证明真实可交易性。', '']
    (OUT / 'day8_stress_and_failure_report.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    manifest = freeze_existing()
    day7 = json.loads((ROOT / 'outputs/day7_backtest/day7_acceptance.json').read_text(encoding='utf-8'))
    if not day7['passed']:
        raise AssertionError('Day7 acceptance not passed')
    lock, lock_hash = load_locked_rules(ROOT / 'outputs/day5_signals/locked_strategy_rules.json')
    if lock_hash != day7['rules_sha256']:
        raise AssertionError('Day7 rule lock differs')
    days, buckets, market = run_all(lock)
    if len(days) != 10 * 3 * 3 * 10 * 8:
        raise AssertionError('Day8 matrix incomplete')
    if days.max_ledger_error.max() >= 1e-6 or (days.cash < -1e-9).any():
        raise AssertionError('Execution ledger invalid')
    summary = summarize_stress(days)
    if len(summary) != 10 * 3 * 3 * 2:
        raise AssertionError('Missing 10/9 stock summaries')
    comparison_error = compare_day7(summary)
    waterfalls = waterfall(summary)
    stock = stock_concentration(days, market)
    daily = daily_concentration(days)
    session = buckets.groupby(['scenario', 'clock', 'model', 'bucket'], as_index=False).agg(
        fills=('fills', 'sum'), turnover_yuan=('turnover_yuan', 'sum'),
        gross_mark_to_close_yuan=('gross_mark_to_close_yuan', 'sum'),
        carry_mark_yuan=('carry_mark_yuan', 'sum'), fees_yuan=('fees_yuan', 'sum'),
        net_contribution_yuan=('net_contribution_yuan', 'sum'))
    for (scenario, clock, model), group in buckets.groupby(['scenario', 'clock', 'model']):
        matching = days[(days.scenario == scenario) & (days.clock == clock) & (days.model == model)]
        if abs(group.net_contribution_yuan.sum() - matching.daily_active_net_pnl.sum()) >= 1e-6:
            raise AssertionError('Portfolio bucket P&L not conserved')
    failure, paper_failure = failure_modes(days)
    for name, table in (('stress_test_summary.csv', summary),
                        ('friction_waterfall_decomposition.csv', waterfalls),
                        ('stock_concentration_audit.csv', stock),
                        ('daily_concentration_audit.csv', daily),
                        ('session_and_eod_attribution.csv', session),
                        ('failure_modes_audit.csv', failure)):
        table.to_csv(OUT / name, index=False)
    write_json(OUT / 'failure_modes_audit.json', paper_failure)
    make_figures(summary, stock, session, OUT / 'figures')
    tests = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover',
                            '-s', 'tests', '-q'], cwd=ROOT, capture_output=True, text=True)
    (OUT / 'unit_tests.log').write_text(tests.stdout + tests.stderr, encoding='utf-8')
    write_report(summary, waterfalls, stock, daily, session, failure,
                 paper_failure, comparison_error)
    integrity = verify_integrity(manifest)
    acceptance = {'created_utc': datetime.now(timezone.utc).isoformat(),
                  'passed': tests.returncode == 0 and integrity['passed'],
                  'rules_sha256': lock_hash, 'scenarios': len(SCENARIOS),
                  'clocks': list(CLOCK_RAW), 'models': list(ASHARE_MODELS),
                  'stock_day_rows': len(days), 'summary_rows': len(summary),
                  'day7_max_reconciliation_error': comparison_error,
                  'max_ledger_error': float(days.max_ledger_error.max()),
                  'unit_test_exit_code': tests.returncode,
                  'historical_files_verified': integrity['files_verified'],
                  'baseline_files_verified': integrity['baseline_files_verified']}
    write_json(OUT / 'day8_acceptance.json', acceptance)
    if not acceptance['passed']:
        raise AssertionError(acceptance)
    print(json.dumps(acceptance, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze-only', action='store_true')
    args = parser.parse_args()
    if args.freeze_only:
        manifest = freeze_existing()
        print(f"Frozen {len(manifest['files'])} pre-Day8 files")
    else:
        main()
