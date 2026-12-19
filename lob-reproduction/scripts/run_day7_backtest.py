"""One-time locked Holdout evaluation. All generated files stay in Day 7 output."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.audit_day1_baseline import fingerprint
from scripts.run_day6_execution import CLOCK_RAW, snapshot_index
from src.strategy.backtest import (ASHARE_MODELS, HOLDOUT_DATES, ashare_incremental,
                                   load_locked_rules, locked_cases, run_stock_day,
                                   sha256, summarize_ashare, summarize_paper)
from src.strategy.signals import CAUSAL_COLUMNS

OUT = ROOT / 'outputs/day7_backtest'
LOCK = ROOT / 'outputs/day5_signals/locked_strategy_rules.json'
SOURCE = ('src/strategy/quotes.py', 'src/strategy/accounting.py',
          'src/strategy/execution.py', 'src/strategy/config.py',
          'src/strategy/signals.py', 'src/paper_data.py')


def write_json(name: str, data: dict):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                       allow_nan=False), encoding='utf-8')


def freeze_existing() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / 'frozen_pre_day7_manifest.json'
    if target.exists():
        manifest = json.loads(target.read_text(encoding='utf-8'))
        if not manifest.get('files'):
            raise AssertionError('Empty Day 7 freeze')
        return manifest
    paths = sorted(p for stem in ('data/raw', 'data/processed', 'outputs')
                   for p in (ROOT / stem).rglob('*') if p.is_file()
                   and not p.is_relative_to(OUT))
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
                'scope': 'Pre-Day7 data and outputs, excluding outputs/day7_backtest',
                'files': [fingerprint(p) for p in paths],
                'frozen_source_sha256': {name: sha256(ROOT / name) for name in SOURCE}}
    write_json(target.name, manifest)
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
    source_changed = [name for name, expected in manifest['frozen_source_sha256'].items()
                      if sha256(ROOT / name) != expected]
    baseline = json.loads((ROOT / 'outputs/day1_audit/frozen_baseline_manifest.json').read_text(encoding='utf-8'))
    baseline_changed = []
    for entry in baseline['protected_artifacts']:
        p = ROOT / entry['path']
        if not p.exists() or fingerprint(p) != entry:
            baseline_changed.append(entry['path'])
    result = {'passed': not (changed or missing or current or source_changed or baseline_changed),
              'files_verified': len(manifest['files']), 'baseline_files_verified': len(baseline['protected_artifacts']),
              'changed': changed, 'missing': missing, 'unexpected_new': sorted(current),
              'frozen_source_changed': source_changed, 'day1_baseline_changed': baseline_changed}
    write_json('historical_integrity.json', result)
    if not result['passed']:
        raise AssertionError(result)
    return result


def prediction_groups(path: Path):
    source = pq.ParquetFile(path)
    if not set(CAUSAL_COLUMNS).issubset(source.schema_arrow.names):
        raise ValueError(f'Missing causal columns: {path}')
    for number in range(source.num_row_groups):
        frame = source.read_row_group(number, columns=list(CAUSAL_COLUMNS)).to_pandas()
        if frame.empty or frame.date.nunique() != 1 or frame.split_slice.nunique() != 1:
            raise ValueError('Prediction group is not a single stock/day')
        if frame.split_slice.iloc[0] not in ('validation', 'holdout'):
            raise ValueError('Unexpected split in OOS predictions')
        yield frame


def run_all(lock: dict, rules_sha256: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    def recover(name):
        path = OUT / name
        return pd.read_csv(path).to_dict('records') if path.exists() else []

    holdout_ashare = recover('holdout_ashare_stock_day.csv')
    full_ashare = recover('oos_full_12d_ashare_stock_day.csv')
    holdout_paper = recover('holdout_paper_stock_day.csv')
    source_sha = {name: sha256(ROOT / name) for name in SOURCE}
    for clock, filename in CLOCK_RAW.items():
        source, index = snapshot_index(ROOT / 'data/raw' / filename)
        cases = locked_cases(lock, clock)
        symbols = sorted((ROOT / 'outputs/day4_forecast/predictions' / clock).glob('*.parquet'))
        if len(symbols) != 10:
            raise AssertionError(f'Expected ten symbols for {clock}')
        for number, pred_path in enumerate(symbols, 1):
            symbol_name = pred_path.stem
            paper_cases = sum(c.mode == 'paper_bidirectional' for c in cases)
            completed = (sum(r['clock'] == clock and r['symbol'] == symbol_name
                             for r in holdout_ashare) == 8 * 9 and
                         sum(r['clock'] == clock and r['symbol'] == symbol_name
                             for r in full_ashare) == 12 * 9 and
                         sum(r['clock'] == clock and r['symbol'] == symbol_name
                             for r in holdout_paper) == 8 * paper_cases)
            if completed:
                print(f'Day7 reused {clock} {number}/10 {symbol_name}', flush=True)
                continue
            hold_accounts, hold_states, full_accounts, full_states = {}, {}, {}, {}
            for state in (hold_states, full_states):
                state.update({'rules_sha256': rules_sha256, 'source_sha256': source_sha})
            a_rows, f_rows, p_rows = [], [], []
            for frame in prediction_groups(pred_path):
                symbol = str(frame.symbol.iloc[0])
                date = str(frame.date.iloc[0])[:10]
                if frame.split_slice.iloc[0] == 'holdout' and date not in HOLDOUT_DATES:
                    raise AssertionError(f'Unexpected Holdout day: {date}')
                key = (symbol, date.replace('-', ''))
                if key not in index:
                    raise ValueError(f'Missing matching snapshot: {clock} {key}')
                book = source.read_row_group(index[key], columns=[
                    'symbol', 'date', 'timestamp', 'trade_seq',
                    'bid_price_1', 'bid_qty_1', 'ask_price_1', 'ask_qty_1']).to_pandas()
                timeline_path = (ROOT / 'outputs/day6_execution/l1_quote_timelines'
                                 / symbol / f'{date}.parquet')
                timeline = pd.read_parquet(timeline_path)
                f_rows.extend(run_stock_day(frame, book, timeline, cases,
                                            full_accounts, full_states, 'oos_full_12d'))
                if date in HOLDOUT_DATES:
                    day_rows = run_stock_day(frame, book, timeline, cases,
                                             hold_accounts, hold_states, 'holdout_8d')
                    a_rows.extend(r for r in day_rows if r['mode'] == 'ashare_t1_base')
                    p_rows.extend(r for r in day_rows if r['mode'] == 'paper_bidirectional')
                del frame, book, timeline
            if len({r['date'] for r in a_rows}) != 8 or len({r['date'] for r in f_rows}) != 12:
                raise AssertionError('Incomplete date window')
            holdout_ashare.extend(a_rows)
            full_ashare.extend(f_rows)
            holdout_paper.extend(p_rows)
            print(f'Day7 {clock} {number}/10 {pred_path.stem}', flush=True)
            # Checkpoints are strictly Day7-local; completed stock/days do not
            # require rereading any Parquet within this run.
            pd.DataFrame(holdout_ashare).to_csv(OUT / 'holdout_ashare_stock_day.csv', index=False)
            pd.DataFrame(full_ashare).to_csv(OUT / 'oos_full_12d_ashare_stock_day.csv', index=False)
            pd.DataFrame(holdout_paper).to_csv(OUT / 'holdout_paper_stock_day.csv', index=False)
    return pd.DataFrame(holdout_ashare), pd.DataFrame(full_ashare), pd.DataFrame(holdout_paper)


def _style(ax):
    ax.axhline(0, color='black', linewidth=.8, linestyle='--')
    ax.grid(axis='y', alpha=.2)


def make_figures(summary: pd.DataFrame, stock_days: pd.DataFrame,
                 paper_absolute: pd.DataFrame, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    main = summary[(summary.window == 'holdout_8d') & (summary.stocks == 10)]
    clocks = ('tick', 'time_3s', 'volume_20000')
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    for ax, clock in zip(axes, clocks):
        part = main[main.clock == clock]
        x = np.arange(3)
        for offset, variant in enumerate(('0ms', '100ms', '500ms')):
            bars = [float(part[(part.model == model) & (part.variant == variant)].active_excess_bp.iloc[0])
                    for model in ASHARE_MODELS]
            ax.bar(x + (offset - 1) * .25, bars, width=.24, label=variant)
        ax.set_ylabel(f'{clock}\nActive excess (bp)')
        _style(ax)
        ax.legend(ncol=3)
    axes[-1].set_xticks(np.arange(3), ('M1', 'M2', 'M3'))
    fig.suptitle('A-share T+1 active excess | Holdout 2026-09-04..09-15 | 10 stocks')
    fig.tight_layout()
    fig.savefig(folder / 'fig1_holdout_ashare_active_excess.png', dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, clock in zip(axes, clocks):
        part = paper_absolute[(paper_absolute.clock == clock) & (paper_absolute.kappa == 0) &
                              paper_absolute.model.isin(ASHARE_MODELS) &
                              paper_absolute.variant.isin(('midquote_0ms', 'best_bid_ask_0ms', 'delayed_500ms'))]
        common = part[part.complete_cash_flow].groupby('symbol').size()
        common = set(common[common.eq(9)].index)
        if not common:
            raise AssertionError(f'No comparable paper friction cohort: {clock}')
        part = part[part.symbol.isin(common)]
        x = np.arange(3)
        for offset, variant in enumerate(('midquote_0ms', 'best_bid_ask_0ms', 'delayed_500ms')):
            vals = [float(part[(part.model == model) & (part.variant == variant)].cash_flow_yuan.sum(min_count=len(common)))
                    for model in ASHARE_MODELS]
            ax.bar(x + (offset - 1) * .25, vals, width=.24, label=variant)
        ax.set_title(f'{clock} | complete common stocks n={len(common)}')
        ax.set_xticks(x, ('M1', 'M2', 'M3'))
        _style(ax)
    axes[0].set_ylabel('Theoretical cash flow (CNY, 10 stocks)')
    axes[-1].legend(fontsize=7)
    fig.suptitle('Paper mode friction erosion | Holdout 2026-09-04..09-15 | kappa=0 | incomplete stocks excluded')
    fig.tight_layout()
    fig.savefig(folder / 'fig2_holdout_paper_friction_erosion.png', dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True)
    dates = list(HOLDOUT_DATES)
    for i, clock in enumerate(clocks):
        for j, variant in enumerate(('0ms', '500ms')):
            ax = axes[i, j]
            frame = stock_days[(stock_days.window == 'holdout_8d') &
                               (stock_days.clock == clock) & (stock_days.variant == variant)]
            capital = float(frame[frame.model == ASHARE_MODELS[0]].groupby('symbol').first().initial_equity.sum())
            for model in ASHARE_MODELS:
                daily = frame[frame.model == model].groupby('date').daily_active_net_pnl.sum().reindex(dates)
                ax.plot(dates, daily.cumsum() / capital * 1e4, marker='.', label=model.split('_')[0])
            _style(ax)
            ax.set_title(f'{clock} | {variant}')
            ax.tick_params(axis='x', rotation=35)
            if j == 0:
                ax.set_ylabel('Cumulative active excess (bp)')
            if i == 0 and j == 1:
                ax.legend()
    fig.suptitle('A-share vs passive hold (zero line) | Holdout 2026-09-04..09-15')
    fig.tight_layout()
    fig.savefig(folder / 'fig3_holdout_cumulative_excess_curve.png', dpi=300)
    plt.close(fig)


def write_report(summary: pd.DataFrame, incremental: pd.DataFrame,
                 relative: pd.DataFrame, paper: pd.DataFrame, integrity: dict):
    main = summary[(summary.window == 'holdout_8d') & (summary.stocks == 10)]
    text = ['# Day 7 锁定配置 Holdout 总回测', '',
            '本报告只评估预先锁定的 2026-09-04 至 09-15 八个交易日。',
            '此前月份已被研究者观察，因此这是探索性一次性 Holdout，不是全新月份盲测。',
            'A 股账户与同本金、同底仓的零交易被动持有比较；论文模式允许双向 1 股，',
            '仅衡量非对称信息的相对理论价值，不等同于 A 股可实现 ROI。', '',
            '## A 股主档（十股资本加权）', '',
            '| 时钟 | 模型 | 0ms bp | 100ms bp | 500ms bp |',
            '|---|---|---:|---:|---:|']
    for clock in ('tick', 'time_3s', 'volume_20000'):
        for model in ASHARE_MODELS:
            part = main[(main.clock == clock) & (main.model == model)].set_index('variant')
            text.append(f'| {clock} | {model} | ' + ' | '.join(
                f"{part.loc[v, 'active_excess_bp']:.3f}" for v in ('0ms', '100ms', '500ms')) + ' |')
    text += ['', '负值是跑输被动持有；零交易是零主动超额，不包装为盈利策略。',
             '经济增量 M2−M1 与 M3−M2 的元/bp、十股与剔除 600010 的九股口径见 CSV。',
             '完整 12 日连续账户仅为辅助对照，绝不与独立重置的八日 Holdout 混用。', '',
             '## 论文模式与摩擦', '']
    for clock in ('tick', 'time_3s', 'volume_20000'):
        cohort = paper[(paper.clock == clock) & (paper.kappa == 0) &
                       paper.model.isin(ASHARE_MODELS) &
                       paper.variant.isin(('midquote_0ms', 'best_bid_ask_0ms', 'delayed_500ms'))]
        common = cohort[cohort.complete_cash_flow].groupby('symbol').size()
        common = set(common[common.eq(9)].index)
        if not common:
            raise AssertionError(f'No comparable paper report cohort: {clock}')
        vals = {}
        for variant in ('midquote_0ms', 'best_bid_ask_0ms', 'delayed_500ms'):
            vals[variant] = cohort[(cohort.symbol.isin(common)) &
                                   (cohort.model == 'M3_near_far') &
                                   (cohort.variant == variant)].cash_flow_yuan.sum(min_count=len(common))
        text.append(f"- {clock} M3 κ=0 有效共同 {len(common)} 股现金流：中间价 {vals['midquote_0ms']:.2f} 元；"
                    f"买一卖一 {vals['best_bid_ask_0ms']:.2f} 元；延迟 500ms {vals['delayed_500ms']:.2f} 元。")
    if paper.invalid_days.sum():
        text += ['', f"论文模式存在 {int(paper.invalid_days.sum())} 条无效配置×股票日记录："
                 '此前日末未能平仓时，冻结引擎禁止次日继续持仓。',
                 '相关完整八日现金流和收益一律置空；配对表显式报告有效股票数，绝不假设尾盘成交。']
    text += ['', '日现金流、开盘价归一化日收益之和及复利是三种不同口径。',
             '任何单日归一化收益≤−100% 时，复利无经济意义并置空；并非实盘净资产亏损率。',
             'Table 7–10 是结构性对照，不是德国原论文数值复现。逐股配对检验原定十股、实际有效九股，且仅八日，',
             'Bonferroni 后 p 值仅作探索，不宣称稳健显著。', '',
             '## 与 Day 4 和局限', '',
             'Day 4 的样本外预测误差改善不等于扣成本交易收益；本表直接检验经济增量。',
             '三种时钟对应不同经济期限，横向比较不能解释为同一持有期策略优劣。',
             '盘口成交假设使用 L1 可见量及买一卖一，未模拟排队、冲击与真实报单；不执行真实交易。',
             f"冻结前文件复核：{integrity['files_verified']} 项；Day 1 基线：{integrity['baseline_files_verified']} 项；均无改动。", '']
    (OUT / 'day7_backtest_report.md').write_text('\n'.join(text), encoding='utf-8')


def main():
    manifest = freeze_existing()
    lock, rules_hash = load_locked_rules(LOCK)
    ashare, full, paper = run_all(lock, rules_hash)
    if len(ashare) != 8 * 10 * 27 or len(full) != 12 * 10 * 27:
        raise AssertionError('A-share matrix incomplete')
    expected_paper_cases = sum(len([c for c in locked_cases(lock, clock)
                                    if c.mode == 'paper_bidirectional'])
                               for clock in CLOCK_RAW)
    if len(paper) != 8 * 10 * expected_paper_cases:
        raise AssertionError('Paper matrix incomplete')
    if ashare.max_ledger_error.max() >= 1e-6 or full.max_ledger_error.max() >= 1e-6:
        raise AssertionError('Ledger conservation fails')
    if (ashare.cash < -1e-9).any() or (full.cash < -1e-9).any() or \
       (ashare.sellable_qty < 0).any() or (full.sellable_qty < 0).any():
        raise AssertionError('Negative account balance')
    # A real quote/liquidity rejection can leave the frozen paper engine unflat.
    # Such paths are marked invalid and excluded from complete-day comparisons.
    summary = summarize_ashare(pd.concat([ashare, full], ignore_index=True))
    incremental = ashare_incremental(summary)
    absolute, relative = summarize_paper(paper)
    relative['table'] = np.select([
        (relative.variant == 'midquote_0ms') & (relative.kappa == 0),
        relative.variant == 'midquote_0ms',
        relative.variant == 'best_bid_ask_0ms',
        relative.variant == 'delayed_500ms'],
        ['Table 7', 'Table 8', 'Table 9', 'Table 10'], default='unknown')
    # Table 8 includes kappa=0 too; Table 7 is its named baseline subset.
    table8_zero = relative[(relative.variant == 'midquote_0ms') &
                           (relative.kappa == 0)].copy()
    table8_zero['table'] = 'Table 8'
    relative = pd.concat([relative, table8_zero], ignore_index=True)
    summary[summary.window == 'holdout_8d'].to_csv(OUT / 'holdout_ashare_summary.csv', index=False)
    summary[summary.window == 'oos_full_12d'].to_csv(OUT / 'oos_full_12d_ashare_summary.csv', index=False)
    incremental[incremental.window == 'holdout_8d'].to_csv(
        OUT / 'holdout_ashare_incremental_value.csv', index=False)
    relative['bonferroni_min_p_within_variant'] = relative.groupby(
        ['clock', 'variant', 'kappa']).bonferroni_p.transform('min')
    relative.to_csv(OUT / 'holdout_paper_table7_to_10.csv', index=False)
    absolute.to_csv(OUT / 'holdout_paper_absolute_summary.csv', index=False)
    make_figures(summary, ashare, absolute, OUT / 'figures')
    test = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover',
                           '-s', 'tests', '-q'], cwd=ROOT, capture_output=True, text=True)
    (OUT / 'unit_tests.log').write_text(test.stdout + test.stderr, encoding='utf-8')
    integrity = verify_integrity(manifest)
    write_report(summary, incremental, relative, absolute, integrity)
    acceptance = {'created_utc': datetime.now(timezone.utc).isoformat(),
                  'passed': test.returncode == 0 and integrity['passed'],
                  'rules_sha256': rules_hash,
                  'frozen_source_sha256': manifest['frozen_source_sha256'],
                  'day7_implementation_sha256': {
                      name: sha256(ROOT / name) for name in (
                          'src/strategy/backtest.py',
                          'scripts/run_day7_backtest.py',
                          'tests/test_day7_backtest.py')},
                  'holdout_ashare_rows': len(ashare), 'oos_full_12d_ashare_rows': len(full),
                  'holdout_paper_rows': len(paper),
                  'holdout_ashare_combinations': 27,
                  'holdout_paper_combinations': expected_paper_cases,
                  'max_ledger_error': float(max(ashare.max_ledger_error.max(), full.max_ledger_error.max())),
                  'paper_unflattened_rows': int(paper.end_pos.ne(0).sum()),
                  'paper_incomplete_stock_cases': int((~absolute.complete_cash_flow).sum()),
                  'unit_test_exit_code': test.returncode,
                  'historical_files_verified': integrity['files_verified'],
                  'baseline_files_verified': integrity['baseline_files_verified']}
    write_json('day7_acceptance.json', acceptance)
    if not acceptance['passed']:
        raise AssertionError(acceptance)
    print(json.dumps(acceptance, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
