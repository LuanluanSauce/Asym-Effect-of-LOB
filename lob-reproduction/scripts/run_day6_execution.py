"""Build pure-market OOS L1 caches; execute strategies on validation only."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.audit_day1_baseline import fingerprint
from scripts.extract_backtest_lob import discover_pairs
from src.paper_data import clock_ms
from src.strategy.accounting import ExecutionCostConfig
from src.strategy.config import SignalRuleConfig, StrategyMode
from src.strategy.execution import ExecutionSettings, run_execution_day
from src.strategy.quotes import build_l1_timeline, lookup_delayed_quote, valid_quote
from src.strategy.signals import CAUSAL_COLUMNS

OUT = ROOT / 'outputs/day6_execution'
RAW = ROOT / 'data/raw'
CLOCK_RAW = {'tick': 'backtest_lob_20_month.parquet',
             'time_3s': 'backtest_lob_month_time_3s.parquet',
             'volume_20000': 'backtest_lob_month_volume_20000.parquet'}
LOCKED = ROOT / 'outputs/day5_signals/locked_strategy_rules.json'


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                       allow_nan=False), encoding='utf-8')


def replace_retry(source: Path, destination: Path):
    """Windows readers can briefly lock a CSV while a checkpoint is replaced."""
    for attempt in range(20):
        try:
            source.replace(destination)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.25)


def freeze_existing():
    """Create a one-time immutable pre-Day6 inventory before any replay/output."""
    manifest = OUT / 'frozen_pre_day6_manifest.json'
    if manifest.exists():
        return len(json.loads(manifest.read_text(encoding='utf-8'))['files'])
    files = sorted(p for stem in ('data/raw', 'data/processed', 'outputs')
                   for p in (ROOT / stem).rglob('*') if p.is_file() and not p.is_relative_to(OUT))
    dump(manifest.name, {'created_utc': datetime.now(timezone.utc).isoformat(),
                         'scope': 'All pre-Day6 raw/processed/output files; excludes outputs/day6_execution only',
                         'files': [fingerprint(p) for p in files]})
    return len(files)


def verify_freeze():
    manifest = OUT / 'frozen_pre_day6_manifest.json'
    if not manifest.exists():
        raise FileNotFoundError('Run freeze before Day 6 work')
    baseline = json.loads(manifest.read_text(encoding='utf-8'))['files']
    current = {p.relative_to(ROOT).as_posix(): p for stem in ('data/raw', 'data/processed', 'outputs')
               for p in (ROOT / stem).rglob('*') if p.is_file() and not p.is_relative_to(OUT)}
    changed, missing = [], []
    for entry in baseline:
        p = current.pop(entry['path'], None)
        if p is None:
            missing.append(entry['path'])
        elif fingerprint(p) != entry:
            changed.append(entry['path'])
    result = {'passed': not (changed or missing or current), 'files_verified': len(baseline),
              'changed': changed, 'missing': missing, 'unexpected_new': sorted(current)}
    dump('historical_integrity.json', result)
    if not result['passed']:
        raise AssertionError(result)
    historical = json.loads((ROOT / 'outputs/day1_audit/frozen_baseline_manifest.json').read_text(encoding='utf-8'))
    changed, missing = [], []
    for entry in historical['protected_artifacts']:
        p = ROOT / entry['path']
        if not p.exists():
            missing.append(entry['path'])
        elif fingerprint(p) != entry:
            changed.append(entry['path'])
    day1 = {'passed': not changed and not missing, 'files_verified': len(historical['protected_artifacts']),
            'changed': changed, 'missing': missing}
    dump('day1_baseline_verification.json', day1)
    if not day1['passed']:
        raise AssertionError(day1)
    return result, day1


def key_from_pair(order: Path):
    date = order.parent.name
    symbol = order.name.split('_order_')[0]
    return symbol, f'{date[:4]}-{date[4:6]}-{date[6:]}'


def snapshot_index(path: Path):
    source = pq.ParquetFile(path)
    index = {}
    for i in range(source.num_row_groups):
        key = source.read_row_group(i, columns=['symbol', 'date']).to_pandas()
        if key.symbol.nunique() != 1 or key.date.nunique() != 1:
            raise ValueError('Snapshot row group must be one stock/day')
        symbol = str(key.symbol.iloc[0])
        date = str(key.date.iloc[0]).replace('-', '')
        index[(symbol, date)] = i
    return source, index


def prediction_days(path: Path):
    source = pq.ParquetFile(path)
    for i in range(source.num_row_groups):
        key = source.read_row_group(i, columns=['split_slice', 'date']).to_pandas()
        if key.empty or key.split_slice.nunique() != 1 or key.date.nunique() != 1:
            raise ValueError('Prediction row group not single day')
        if key.split_slice.iloc[0] != 'validation':
            continue
        frame = source.read_row_group(i, columns=list(CAUSAL_COLUMNS)).to_pandas()
        yield frame


def build_caches(pairs, snapshot_source, snapshot_keys):
    rows = []
    for number, (order, trade) in enumerate(pairs, 1):
        symbol, date = key_from_pair(order)
        target = OUT / 'l1_quote_timelines' / symbol / f'{date}.parquet'
        key = (symbol, date.replace('-', ''))
        if key not in snapshot_keys:
            raise ValueError(f'Historical snapshot missing {key}')
        book = snapshot_source.read_row_group(snapshot_keys[key], columns=[
            'timestamp', 'trade_seq', 'bid_price_1', 'bid_qty_1', 'ask_price_1', 'ask_qty_1']).to_pandas()
        sample = book.iloc[np.unique(np.linspace(0, len(book) - 1, 8, dtype=int))]
        timeline, audit = build_l1_timeline(order, trade, sample.trade_seq.to_list())
        target.parent.mkdir(parents=True, exist_ok=True)
        timeline.to_parquet(target, index=False, compression='zstd')
        mismatches = 0
        for row in sample.itertuples(index=False):
            actual = audit['sampled_immediate'].get(row.trade_seq)
            expected = (row.bid_price_1, row.bid_qty_1, row.ask_price_1, row.ask_qty_1)
            if actual is None or any(not np.isclose(a, b, equal_nan=True)
                                     for a, b in zip(actual, expected)):
                mismatches += 1
        if mismatches:
            raise AssertionError(f'L1 timeline/snapshot mismatch: {symbol} {date} {mismatches}')
        audit.pop('sampled_immediate')
        rows.append({'symbol': symbol, 'date': date, **audit,
                     'snapshot_l1_checked': len(sample), 'snapshot_l1_mismatches': mismatches})
        if number % 10 == 0:
            pd.DataFrame(rows).to_csv(OUT / 'l1_timeline_audit.csv', index=False)
            print(f'L1 cache {number}/{len(pairs)}', flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'l1_timeline_audit.csv', index=False)
    return rows


def locked_configs(lock):
    for clock in CLOCK_RAW:
        for raw in lock['ashare_t1_base_primary'][clock].values():
            yield clock, 'primary', SignalRuleConfig.from_dict(raw)
        # Prelocked validation-only liquidity stress. Do not select by PnL.
        for raw in lock['ashare_sensitivity'][:1]:
            if raw['model'] in ('M1_baseline', 'M2_near', 'M3_near_far'):
                yield clock, 'active_sensitivity', SignalRuleConfig.from_dict(raw)
        for model in ('M1_baseline', 'M2_near', 'M3_near_far', 'R_H1a', 'R_H1b', 'R_H2a', 'R_H2b'):
            for raw in lock['paper_bidirectional'][clock][model]:
                if raw['kappa'] in (0.0, 0.3):
                    yield clock, f"paper_kappa_{raw['kappa']}", SignalRuleConfig.from_dict(raw)


def run_validation(lock, snapshots):
    results = {}
    for mode in ('ashare', 'paper'):
        path = OUT / f'validation_{mode}_execution_summary.csv'
        results[mode] = pd.read_csv(path).to_dict('records') if path.exists() else []
    combinations = list(locked_configs(lock))
    for clock, tier, config in combinations:
        prediction_path = ROOT / 'outputs/day4_forecast/predictions' / clock
        source, key_index = snapshots[clock]
        latencies = (0, 100, 500) if config.mode == StrategyMode.ASHARE else (0, 0, 500)
        price_modes = ('best_bid_ask',) * 3 if config.mode == StrategyMode.ASHARE else (
            'midquote', 'best_bid_ask', 'best_bid_ask')
        for variant, (latency, price_mode) in enumerate(zip(latencies, price_modes)):
            mode_key = 'ashare' if config.mode == StrategyMode.ASHARE else 'paper'
            def same(row):
                return (row['clock'] == clock and row['tier'] == tier and
                        row['model'] == config.model and float(row['kappa']) == config.kappa and
                        int(row['variant']) == variant)
            existing = sum(same(row) for row in results[mode_key])
            required = ('realized_spread_cost', 'realized_pnl') if mode_key == 'ashare' else ('realized_spread_cost',)
            if existing == 40 and all(all(pd.notna(row.get(field)) for field in required)
                                      for row in results[mode_key] if same(row)):
                print(f'reused validation {clock} {tier} {config.model} variant={variant}', flush=True)
                continue
            results[mode_key] = [row for row in results[mode_key] if not same(row)]
            states, accounts = {}, {}
            for path in sorted(prediction_path.glob('*.parquet')):
                for frame in prediction_days(path):
                    symbol = str(frame.symbol.iloc[0])
                    date = str(frame.date.iloc[0]).replace('-', '')
                    key = (symbol, date)
                    if key not in key_index:
                        raise ValueError(f'Missing source snapshot {clock} {key}')
                    book = source.read_row_group(key_index[key], columns=[
                        'symbol', 'date', 'timestamp', 'trade_seq',
                        'bid_price_1', 'bid_qty_1', 'ask_price_1', 'ask_qty_1']).to_pandas()
                    timeline_path = OUT / 'l1_quote_timelines' / symbol / f'{date[:4]}-{date[4:6]}-{date[6:]}.parquet'
                    timeline = pd.read_parquet(timeline_path) if latency else pd.DataFrame()
                    account = accounts.get(symbol)
                    state = states.get(symbol)
                    costs = (ExecutionCostConfig(price_mode=price_mode) if config.mode == StrategyMode.ASHARE
                             else ExecutionCostConfig.paper(price_mode=price_mode))
                    detail, state, account, result = run_execution_day(
                        frame, book, timeline, config, costs, ExecutionSettings(latency),
                        account=account, previous_state=state)
                    states[symbol], accounts[symbol] = state, account
                    result.update({'clock': clock, 'tier': tier, 'variant': variant,
                                   'kappa': config.kappa, 'min_abs_threshold': config.min_abs_threshold})
                    results['ashare' if config.mode == StrategyMode.ASHARE else 'paper'].append(result)
            frame = pd.DataFrame(results[mode_key])
            temporary = OUT / f'validation_{mode_key}_execution_summary.csv.partial'
            frame.to_csv(temporary, index=False)
            replace_retry(temporary, OUT / f'validation_{mode_key}_execution_summary.csv')
            print(f'validation {clock} {tier} {config.model} variant={variant}', flush=True)
    pd.DataFrame(results['ashare']).to_csv(OUT / 'validation_ashare_execution_summary.csv', index=False)
    pd.DataFrame(results['paper']).to_csv(OUT / 'validation_paper_execution_summary.csv', index=False)
    return results


def postprocess_validation(results):
    ashare = pd.DataFrame(results['ashare'])
    paper = pd.DataFrame(results['paper'])
    if len(ashare) != 1440 or len(paper) != 5040:
        raise AssertionError(f'Incomplete validation grid: A={len(ashare)}, paper={len(paper)}')
    if not ashare.split_slice.eq('validation').all() or not paper.split_slice.eq('validation').all():
        raise AssertionError('Holdout execution leaked into Day 6')
    keys = ['clock', 'tier', 'model', 'kappa', 'variant', 'symbol']
    ashare = ashare.sort_values(keys + ['date']).reset_index(drop=True)
    for name in ('total_fees', 'total_commission', 'total_transfer_fee',
                 'total_stamp_duty', 'turnover_notional'):
        ashare['daily_' + name] = ashare.groupby(keys, sort=False)[name].diff().fillna(ashare[name])
    ashare.to_csv(OUT / 'validation_ashare_execution_summary.csv', index=False)
    paper_keys = ['clock', 'tier', 'model', 'kappa', 'variant', 'symbol']
    paper = paper.sort_values(paper_keys + ['date']).reset_index(drop=True)
    factors = 1 + paper.daily_return
    paper['compounding_valid'] = factors.gt(0).groupby(
        [paper[k] for k in paper_keys], sort=False).cummin().astype(bool)
    compounded = factors.groupby([paper[k] for k in paper_keys], sort=False).cumprod() - 1
    paper['cumulative_compound_return'] = compounded.where(paper.compounding_valid)
    paper.to_csv(OUT / 'validation_paper_execution_summary.csv', index=False)
    final = ashare.groupby(keys, sort=False).tail(1)
    group = ['clock', 'tier', 'model', 'kappa', 'variant', 'latency_ms', 'price_mode']
    totals = ashare.groupby(group, dropna=False)[['intents', 'fills', 'partial_fills',
        'realized_spread_cost', 'realized_extra_slippage_cost']].sum().reset_index()
    capital = final.assign(strategy_pnl=lambda x: x.strategy_return * x.initial_equity,
                           passive_pnl=lambda x: x.passive_return * x.initial_equity)
    capital = capital.groupby(group, dropna=False)[['strategy_pnl', 'passive_pnl',
        'active_excess_pnl', 'initial_equity', 'total_fees', 'total_commission',
        'total_transfer_fee', 'total_stamp_duty', 'turnover_notional']].sum().reset_index()
    overall = totals.merge(capital, on=group, validate='one_to_one')
    overall['strategy_return'] = overall.strategy_pnl / overall.initial_equity
    overall['passive_return'] = overall.passive_pnl / overall.initial_equity
    overall['active_excess_return'] = overall.active_excess_pnl / overall.initial_equity
    overall.to_csv(OUT / 'validation_ashare_execution_overall.csv', index=False)
    return overall


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    freeze_existing()
    lock = json.loads(LOCKED.read_text(encoding='utf-8'))
    for relative, expected in lock['source_sha256'].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise AssertionError(f'Locked Day 5 source changed: {relative}')
    pairs, _ = discover_pairs(ROOT.parent / 'backtest_data_NEW')
    allowed = set(lock['validation_dates']) | set(lock['holdout_dates_sealed'])
    pairs = [(o, t) for o, t in pairs if key_from_pair(o)[1] in allowed]
    if len(pairs) != 120:
        raise AssertionError(f'Expected 120 OOS stock/days, got {len(pairs)}')
    snapshots = {clock: snapshot_index(RAW / name) for clock, name in CLOCK_RAW.items()}
    audit_path = OUT / 'l1_timeline_audit.csv'
    if audit_path.exists():
        previous = pd.read_csv(audit_path)
        complete = (len(previous) == 120 and
                    previous[['symbol', 'date']].drop_duplicates().shape[0] == 120 and
                    all((OUT / 'l1_quote_timelines' / symbol / f'{date}.parquet').exists()
                        for symbol, date in zip(previous.symbol, previous.date)))
    else:
        complete = False
    cache_audit = previous.to_dict('records') if complete else build_caches(pairs, *snapshots['tick'])
    assert all(row['snapshot_l1_mismatches'] == 0 for row in cache_audit)
    results = run_validation(lock, snapshots)
    overall = postprocess_validation(results)
    ashare_detail = pd.read_csv(OUT / 'validation_ashare_execution_summary.csv')
    paper_detail = pd.read_csv(OUT / 'validation_paper_execution_summary.csv')
    snapshot_mismatches = sum(int(row['snapshot_l1_mismatches']) for row in cache_audit)
    paper_unflattened = int(paper_detail.end_pos.ne(0).sum())
    max_ledger_error = float(ashare_detail.max_ledger_error.max())
    no_trade = ashare_detail.loc[ashare_detail.turnover_notional.eq(0)]
    no_trade_mismatches = int(no_trade.active_excess_pnl.ne(0).sum())
    if snapshot_mismatches or paper_unflattened or max_ledger_error >= 1e-6 or no_trade_mismatches:
        raise AssertionError('Day 6 quote/account invariants failed')
    test = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-q'],
                          cwd=ROOT, capture_output=True, text=True)
    (OUT / 'unit_tests.log').write_text(test.stdout + test.stderr, encoding='utf-8')
    integrity, baseline = verify_freeze()
    acceptance = {'created_utc': datetime.now(timezone.utc).isoformat(),
                  'passed': test.returncode == 0 and integrity['passed'] and baseline['passed'],
                  'cache_stock_days': len(cache_audit),
                  'validation_ashare_rows': len(results['ashare']),
                  'validation_paper_rows': len(results['paper']),
                  'validation_ashare_combinations': len(overall),
                  'validation_paper_combinations': len(paper_detail[
                      ['clock', 'tier', 'model', 'kappa', 'variant']].drop_duplicates()),
                  'snapshot_l1_mismatches': snapshot_mismatches,
                  'paper_unflattened_rows': paper_unflattened,
                  'paper_compounding_invalid_rows': int((~paper_detail.compounding_valid).sum()),
                  'ashare_max_ledger_error': max_ledger_error,
                  'zero_trade_passive_mismatches': no_trade_mismatches,
                  'unit_test_exit_code': test.returncode,
                  'historical_files_verified': integrity['files_verified'],
                  'baseline_files_verified': baseline['files_verified'],
                  'holdout_execution_rows': 0}
    dump('day6_acceptance.json', acceptance)
    if not acceptance['passed']:
        raise AssertionError(acceptance)
    print(json.dumps(acceptance, indent=2))


if __name__ == '__main__':
    main()
