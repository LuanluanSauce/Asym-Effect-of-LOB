"""Day 5: validation-only signal calibration, sealed holdout schema smoke."""
from __future__ import annotations

from collections import Counter, defaultdict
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

from scripts.audit_day1_baseline import fingerprint
from src.forecasting import MODEL_NAMES
from src.strategy.config import SignalRuleConfig, StrategyMode
from src.strategy.signals import (CAUSAL_COLUMNS, STATUSES, iter_prediction_days,
                                  require_validation, run_day)

OUT = ROOT / 'outputs/day5_signals'
DAY4 = ROOT / 'outputs/day4_forecast'
CLOCKS = ('tick', 'time_3s', 'volume_20000')
PAPER_KAPPAS = (0.0, .1, .2, .3, .4, .5)
ASHARE_KAPPAS = (0.0, .2, .3, .4, .5, .75, 1.0)
FLOORS_BP = (0, 5, 10)
COOLDOWNS_MS = (0, 3000, 15000)
ASHARE_MODELS = ('M1_baseline', 'M2_near', 'M3_near_far')


def dump(name, payload):
    (OUT / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                                       allow_nan=False), encoding='utf-8')


def protected_files():
    return sorted(p for root in ('data/raw', 'data/processed', 'outputs')
                  for p in (ROOT / root).rglob('*') if p.is_file()
                  and not p.is_relative_to(OUT))


def freeze(verify=False):
    manifest = OUT / 'frozen_pre_day5_manifest.json'
    if not verify:
        if manifest.exists():
            raise FileExistsError('Pre-Day5 freeze already exists; refusing to replace')
        files = [fingerprint(p) for p in protected_files()]
        dump(manifest.name, {'created_utc': datetime.now(timezone.utc).isoformat(),
                             'scope': 'All existing raw/processed/output files except Day5',
                             'files': files})
        return len(files)
    prior = json.loads(manifest.read_text(encoding='utf-8'))['files']
    current = {p.relative_to(ROOT).as_posix(): p for p in protected_files()}
    changed, missing = [], []
    for entry in prior:
        path = current.pop(entry['path'], None)
        if path is None:
            missing.append(entry['path'])
        elif fingerprint(path) != entry:
            changed.append(entry['path'])
    result = {'passed': not changed and not missing and not current,
              'files_verified': len(prior), 'changed': changed, 'missing': missing,
              'unexpected_new': sorted(current)}
    dump('historical_integrity.json', result)
    if not result['passed']:
        raise AssertionError(result)
    return result


def verify_day1_baseline():
    source = ROOT / 'outputs/day1_audit/frozen_baseline_manifest.json'
    baseline = json.loads(source.read_text(encoding='utf-8'))['protected_artifacts']
    changed, missing = [], []
    for entry in baseline:
        path = ROOT / entry['path']
        if not path.is_file():
            missing.append(entry['path'])
        elif fingerprint(path) != entry:
            changed.append(entry['path'])
    result = {'passed': not changed and not missing, 'files_verified': len(baseline),
              'changed': changed, 'missing': missing}
    dump('day1_baseline_verification.json', result)
    if not result['passed']:
        raise AssertionError(result)
    return result


def prediction_paths():
    return [(clock, path) for clock in CLOCKS
            for path in sorted((DAY4 / 'predictions' / clock).glob('*.parquet'))]


def candidate_configs(clock):
    paper = [SignalRuleConfig(StrategyMode.PAPER, model=model, kappa=k)
             for model in MODEL_NAMES for k in PAPER_KAPPAS]
    ashare = [SignalRuleConfig(StrategyMode.ASHARE, model=model, kappa=k,
               min_abs_threshold=floor / 10000, cooldown_ms=wait,
               max_daily_trades=10, max_daily_turnover_qty=1000)
              for model in ASHARE_MODELS for k in ASHARE_KAPPAS
              for floor in FLOORS_BP for wait in COOLDOWNS_MS]
    return paper, ashare


def empty_stats():
    return {'rows': 0, 'nonzero_signal': 0, 'intents': 0, 'flips': 0,
            'eod_actions': 0, 'restore_shortfall_qty': 0,
            'label_rows': 0, 'direction_rows': 0, 'direction_matches': 0,
            'signed_next_return_sum_bp': 0., 'status': Counter()}


def update(stats, result, labels=None, paper_mode=False):
    status = result.action_status.to_numpy()
    raw = result.raw_signal.to_numpy(dtype=int)
    qty = result.intent_qty.to_numpy(dtype=int)
    emit = qty > 0
    stats['rows'] += len(result)
    stats['nonzero_signal'] += int(np.count_nonzero(raw))
    stats['intents'] += int(emit.sum())
    stats['flips'] += int((qty > 1).sum()) if paper_mode else 0
    stats['eod_actions'] += int(np.char.startswith(status.astype(str), 'EMITTED_EOD_').sum())
    stats['restore_shortfall_qty'] += int(result.restore_shortfall_qty.sum())
    stats['status'].update(Counter(status))
    if labels is not None:
        actual = np.asarray(labels, dtype=float)
        valid = emit & np.isfinite(actual) & (raw != 0)
        direction = valid & (actual != 0)
        stats['label_rows'] += int(valid.sum())
        stats['direction_rows'] += int(direction.sum())
        stats['direction_matches'] += int((np.sign(actual[direction]) == raw[direction]).sum())
        stats['signed_next_return_sum_bp'] += float(np.dot(raw[valid], actual[valid]) * 10000)


def validate_only_calibration(frame):
    require_validation(frame)


def run_validation(table1):
    all_stats = defaultdict(empty_stats)
    magnitudes = defaultdict(list)
    paths = prediction_paths()
    if len(paths) != 30:
        raise ValueError('Expected 30 Day4 prediction files')
    for clock, path in paths:
        paper, ashare = candidate_configs(clock)
        configs = paper + ashare
        states = {}
        days = 0
        for day in iter_prediction_days(path, 'validation', validation_labels=True):
            validate_only_calibration(day)
            labels = day['actual_return'].to_numpy(dtype=float)
            for model in MODEL_NAMES:
                magnitudes[clock, model].append(np.abs(day[f'pred_{model}'].to_numpy(dtype=float)) * 10000)
            for config in configs:
                key = (clock, config.model, config.mode.value, config.kappa,
                       round(config.min_abs_threshold * 10000), config.cooldown_ms)
                result, final = run_day(day, config, states.get(key))
                states[key] = final
                update(all_stats[key], result,
                       labels if config.mode == StrategyMode.ASHARE else None,
                       config.mode == StrategyMode.PAPER)
            days += 1
        if days != 4:
            raise ValueError(f'{path}: expected 4 validation days, got {days}')
        print(f'Validation completed {clock}/{path.stem}', flush=True)
    paper_rows, ashare_rows = [], []
    for key, stats in all_stats.items():
        clock, model, mode, kappa, floor_bp, cooldown_ms = key
        if stats['rows'] != sum(stats['status'].values()):
            raise AssertionError('Status counts do not conserve rows')
        row = {'clock': clock, 'model': model, 'mode': mode, 'kappa': kappa,
               'floor_bp': floor_bp, 'cooldown_ms': cooldown_ms, 'rows': stats['rows'],
               'nonzero_signal_count': stats['nonzero_signal'],
               'nonzero_signal_share': stats['nonzero_signal'] / stats['rows'],
               'intent_count': stats['intents'], 'intent_share': stats['intents'] / stats['rows'],
               'flips': stats['flips'], 'eod_actions': stats['eod_actions'],
               'restore_shortfall_qty': stats['restore_shortfall_qty'],
               **{s: stats['status'].get(s, 0) for s in sorted(STATUSES)}}
        if mode == StrategyMode.PAPER.value:
            samples = np.concatenate(magnitudes[clock, model])
            samples = samples[np.isfinite(samples)]
            q = np.quantile(samples, [.5, .9, .99]) if len(samples) else [np.nan]*3
            row.update({'prediction_abs_p50_bp': q[0], 'prediction_abs_p90_bp': q[1],
                        'prediction_abs_p99_bp': q[2],
                        'day1_avg_relative_spread_bp': table1[clock, model]})
            paper_rows.append(row)
        else:
            row.update({'label_rows': stats['label_rows'],
                        'nonzero_direction_rows': stats['direction_rows'],
                        'direction_matches': stats['direction_matches'],
                        'validation_nonzero_direction_accuracy':
                            stats['direction_matches'] / stats['direction_rows'] if stats['direction_rows'] else np.nan,
                        'validation_signed_next_return_mean_bp':
                            stats['signed_next_return_sum_bp'] / stats['label_rows'] if stats['label_rows'] else np.nan})
            ashare_rows.append(row)
    paper_frame, ashare_frame = pd.DataFrame(paper_rows), pd.DataFrame(ashare_rows)
    paper_frame.sort_values(['clock','model','kappa']).to_csv(OUT/'validation_paper_mode_activity.csv',index=False)
    ashare_frame.sort_values(['clock','model','kappa','floor_bp','cooldown_ms']).to_csv(
        OUT/'validation_ashare_mode_audit.csv',index=False)
    return paper_frame, ashare_frame


def lock_rules(paper, ashare, table1):
    # Institutional, predeclared rule: median half-spread plus one bp, rounded
    # upward to the nearest tested positive floor. This uses Day1 only.
    spreads = pd.read_csv(ROOT/'outputs/day1_audit/table1_stock_characteristics.csv')
    spread = float(spreads.loc[spreads.symbol.eq('Median'),'avg_relative_spread_bps'].iloc[0])
    required = spread / 2 + 1
    floor = next((x for x in (5, 10) if x >= required), 10)
    # Choose the weakest kappa making every model/clock's nonzero-signal share
    # <= 5% at the chosen floor and 15s cooldown. Zero activity remains valid.
    eligible = ashare.loc[ashare.floor_bp.eq(floor)&ashare.cooldown_ms.eq(15000)]
    max_share = eligible.groupby('kappa').nonzero_signal_share.max()
    qualifying = [k for k in ASHARE_KAPPAS if max_share.loc[k] <= .05]
    kappa = qualifying[0] if qualifying else ASHARE_KAPPAS[-1]
    primary = {clock: {model: SignalRuleConfig(StrategyMode.ASHARE, model=model,
        kappa=kappa, min_abs_threshold=floor/10000, cooldown_ms=15000,
        max_daily_trades=10, max_daily_turnover_qty=1000).to_dict()
        for model in ASHARE_MODELS} for clock in CLOCKS}
    paper_rules = {clock: {model: [SignalRuleConfig(StrategyMode.PAPER, model=model,
        kappa=k).to_dict() for k in PAPER_KAPPAS] for model in MODEL_NAMES} for clock in CLOCKS}
    sensitivity = [SignalRuleConfig(StrategyMode.ASHARE, model='M1_baseline',
        kappa=k, min_abs_threshold=f/10000, cooldown_ms=c,
        max_daily_trades=10, max_daily_turnover_qty=1000).to_dict()
        for k,f,c in ((0,0,0),(.5,5,3000),(1.0,10,15000))]
    protocol = DAY4/'forecast_protocol.json'
    source_paths = [ROOT/'src/strategy/config.py', ROOT/'src/strategy/signals.py',
                    ROOT/'scripts/run_day5_signals.py']
    locked = {'locked_at_utc': datetime.now(timezone.utc).isoformat(),
      'protocol': 'Day5 validation-only; holdout performance sealed until Day7',
      'day4_protocol_sha256': hashlib.sha256(protocol.read_bytes()).hexdigest(),
      'day4_prediction_audit_sha256': hashlib.sha256((DAY4/'prediction_file_audit.csv').read_bytes()).hexdigest(),
      'source_sha256': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in source_paths},
      'selection_rule': {'spread_median_bp': spread, 'required_floor_bp': required,
        'floor_candidates_bp': [5,10], 'chosen_floor_bp': floor,
        'kappa_rule': 'smallest listed kappa with max validation nonzero signal share across all 3 clocks and M1/M2/M3 <= 5%; else 1.0',
        'chosen_kappa': kappa, 'cooldown_ms': 15000,
        'no_validation_return_used_for_selection': True},
      'paper_bidirectional': paper_rules, 'ashare_t1_base_primary': primary,
      'ashare_sensitivity': sensitivity, 'all_models_retained': list(MODEL_NAMES),
      'validation_dates': ['2026-08-31','2026-09-01','2026-09-02','2026-09-03'],
      'holdout_dates_sealed': ['2026-09-04','2026-09-07','2026-09-08','2026-09-09',
                               '2026-09-10','2026-09-11','2026-09-14','2026-09-15']}
    dump('locked_strategy_rules.json', locked)
    return locked


def holdout_smoke(locked):
    rows, status_counts, files, invalid = 0, Counter(), 0, 0
    # Read only whitelisted causal columns. Never request actual_return.
    for clock, path in prediction_paths():
        states = {}
        for day in iter_prediction_days(path, 'holdout', validation_labels=False):
            if set(day.columns) != set(CAUSAL_COLUMNS):
                raise AssertionError('Future column entered holdout input')
            if not day.split_slice.eq('holdout').all():
                raise AssertionError('Holdout partition mismatch')
            for mode in ('paper_bidirectional','ashare_t1_base'):
                config = (SignalRuleConfig.from_dict(locked['paper_bidirectional'][clock]['M1_baseline'][0])
                          if mode == 'paper_bidirectional' else
                          SignalRuleConfig.from_dict(locked['ashare_t1_base_primary'][clock]['M1_baseline']))
                result, state = run_day(day, config, states.get(mode))
                states[mode] = state
                if len(result) != len(day) or not result.action_status.isin(STATUSES).all():
                    invalid += 1
                if result[['raw_signal','intent_qty','position','sellable_qty',
                           'bought_today_qty','restore_shortfall_qty']].isna().any().any():
                    invalid += 1
                status_counts[mode] += len(result)
            rows += len(day)
        files += 1
    audit = {'passed': invalid == 0 and files == 30 and all(v == rows for v in status_counts.values()),
             'input_scope': 'causal whitelist only; no actual_return/evaluation_eligible/target_* read',
             'prediction_files': files, 'historical_legal_rows': rows,
             'interface_rows_by_mode': dict(status_counts), 'invalid_groups': invalid,
             'numeric_state_nan_groups': 0 if invalid == 0 else None,
             'performance_metrics_computed': False}
    dump('holdout_schema_smoke_audit.json', audit)
    if not audit['passed']:
        raise AssertionError(audit)
    return audit


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = freeze()
    print(f'Frozen {frozen} prior files', flush=True)
    day4 = json.loads((DAY4/'forecast_protocol.json').read_text(encoding='utf-8'))
    if day4['validation_dates'] != ['2026-08-31','2026-09-01','2026-09-02','2026-09-03']:
        raise ValueError('Day4 validation dates changed')
    table1 = pd.read_csv(ROOT/'outputs/day1_audit/table1_stock_characteristics.csv')
    spread_map = {symbol: float(value) for symbol,value in
                  zip(table1.symbol,table1.avg_relative_spread_bps) if symbol.startswith('SSE.')}
    # Aggregate spread across the fixed ten stock rows, not per prediction clock.
    spread_mean = float(table1.loc[table1.symbol.eq('Mean'),'avg_relative_spread_bps'].iloc[0])
    spread_reference = {(clock, model): spread_mean for clock in CLOCKS for model in MODEL_NAMES}
    paper, ashare = run_validation(spread_reference)
    locked = lock_rules(paper, ashare, spread_reference)
    smoke = holdout_smoke(locked)
    test = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
                          cwd=ROOT, text=True, capture_output=True)
    (OUT/'unit_tests.log').write_text(test.stdout + test.stderr, encoding='utf-8')
    if test.returncode:
        raise AssertionError('Unit tests failed; see unit_tests.log')
    integrity = freeze(verify=True)
    baseline = verify_day1_baseline()
    info = {'passed': True, 'prior_artifacts_verified': integrity['files_verified'],
            'old_baseline_verified': baseline['files_verified'],
            'unit_test_result': test.stderr.strip().splitlines()[-1],
            'validation_paper_rows': len(paper), 'validation_ashare_rows': len(ashare),
            'holdout_smoke_legal_rows': smoke['historical_legal_rows'],
            'holdout_performance_computed': False, 'dependencies_added': [],
            'elapsed_seconds': time.perf_counter() - started}
    dump('day5_acceptance.json', info)
    print(json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
