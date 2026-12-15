"""Read-only Day 2 diagnostics over frozen coefficients and stock/day features."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(name, '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy import stats
from src.chunking import read_feature_chunk
from src.design_matrix import STATE_VARIABLES
from src.diagnostics import (ACFAccumulator, ADFAccumulator, safe_system_blocks, series_runs,
                             split_dates, split_depth_days, structural_var_stability)
from src.estimation import OLSResult
from src.hypothesis_tests import effect_table
from src.streaming_estimation import StreamingOLS
from src.streaming_pipeline import peak_working_set_mb
from src.variables import SLOPE_VARIABLES
from scripts.audit_day1_baseline import fingerprint

OUT = ROOT / 'outputs/day2_diagnostics'
CLOCKS = {'tick': ('monthly', 'monthly_variables'),
          'time_3s': ('monthly_time_3s', 'monthly_time_3s_variables'),
          'volume_20000': ('monthly_volume_20000', 'monthly_volume_20000_variables'),
          'time_100ms': ('monthly_time_100ms', 'monthly_time_100ms_variables')}


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def prior_files():
    return sorted(p for base in ('data/raw', 'data/processed', 'outputs')
                  for p in (ROOT / base).rglob('*') if p.is_file() and not p.is_relative_to(OUT))


def freeze_or_verify(verify=False):
    destination = OUT / 'day2_frozen_inputs.json'
    if not verify:
        if destination.exists():
            return
        records = [fingerprint(p) for p in prior_files()]
        write_json(destination.name, {'created_utc': datetime.now(timezone.utc).isoformat(),
                                     'scope': 'All old outputs including Day 1, raw and processed; excludes only Day 2',
                                     'files': records})
        print(f'Day 2 froze {len(records)} prior artifacts, including Day 1', flush=True)
        return
    previous = json.loads(destination.read_text(encoding='utf-8'))['files']
    current = {p.relative_to(ROOT).as_posix(): p for p in prior_files()}
    changed, missing = [], []
    for record in previous:
        path = current.pop(record['path'], None)
        if path is None:
            missing.append(record['path'])
        elif fingerprint(path) != record:
            changed.append(record['path'])
    result = {'passed': not changed and not missing and not current, 'files_verified': len(previous),
              'changed': changed, 'missing': missing, 'unexpected_new': sorted(current)}
    write_json('historical_and_day1_integrity.json', result)
    if not result['passed']:
        raise AssertionError(result)
    return result


def read_manifest(clock):
    file = ROOT / 'data/processed' / CLOCKS[clock][1] / 'manifest.csv'
    manifest = pd.read_csv(file, dtype={'date': str, 'symbol': str}).sort_values(['symbol', 'date'])
    if manifest.duplicated(['symbol', 'date']).any() or manifest.empty:
        raise ValueError('Manifest must contain unique stock/days')
    return manifest


def read_day(entry):
    path = ROOT / entry['path'].replace('\\', '/')
    if not path.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError('Feature path escapes project')
    frame = read_feature_chunk(path)
    if len(frame) != entry['rows'] or set(frame.symbol) != {entry['symbol']} or set(frame.date.astype(str)) != {entry['date']}:
        raise ValueError('Feature manifest identifiers/row count differ')
    if not frame.index.equals(pd.RangeIndex(len(frame))):
        frame = frame.reset_index(drop=True)
    grouped = frame.groupby(['symbol', 'date', 'session'], sort=False)
    if not grouped['trade_seq'].diff().dropna().gt(0).all():
        raise ValueError('Nonincreasing trade sequence')
    if not grouped['timestamp'].diff().dropna().ge(pd.Timedelta(0)).all():
        raise ValueError('Timestamps out of order')
    return frame


def coefficient_table(clock, symbol, equation):
    path = ROOT / 'outputs' / CLOCKS[clock][0] / 'coefficients' / f'{symbol}_{equation}.csv'
    table = pd.read_csv(path, float_precision='round_trip').set_index('term')
    if table.index.duplicated().any() or not np.isfinite(table['coefficient']).all():
        raise ValueError('Invalid saved coefficient table')
    return table


def saved_result(clock, symbol):
    directory = ROOT / 'outputs' / CLOCKS[clock][0] / 'coefficients'
    table = coefficient_table(clock, symbol, 'return')
    covariance = pd.read_csv(directory / f'{symbol}_return_covariance.csv', index_col=0, float_precision='round_trip')
    covariance = covariance.loc[table.index, table.index]
    meta = pd.read_csv(directory / 'model_diagnostics.csv')
    row = meta.loc[meta.symbol.eq(symbol) & meta.equation.eq('return')].iloc[0]
    return OLSResult('return', symbol, table.coefficient, covariance, table.std_error_hac,
                     table.t_value, table.p_value, pd.Series(dtype=float), pd.Series(dtype=float),
                     int(row.nobs), float(row.r_squared), int(row.hac_bandwidth))


def stability_all():
    rows = []
    for clock in CLOCKS:
        summary = ROOT / 'outputs' / CLOCKS[clock][0] / 'run_summary.json'
        lags = json.loads(summary.read_text(encoding='utf-8'))['var_lags']
        for symbol in read_manifest(clock).symbol.unique():
            params = {state: coefficient_table(clock, symbol, state).coefficient for state in STATE_VARIABLES}
            rows.append({'clock': clock, 'symbol': symbol, 'var_lags': lags,
                         **structural_var_stability(params, lags)})
    pd.DataFrame(rows).to_csv(OUT / 'var_stability_all_clocks.csv', index=False)
    return pd.DataFrame(rows)


def alignment_check(frame, label, lags=5):
    grouped = frame.groupby(['symbol', 'date', 'session'], sort=False)
    first = grouped.head(1)
    seq_good = bool(grouped.trade_seq.diff().dropna().gt(0).all())
    first_nan = bool(first['return'].isna().all())
    invalid = ~frame.book_valid.to_numpy(dtype=bool)
    # The row after any invalid book cannot have a usable adjacent return.
    previous_bad = grouped.book_valid.shift(1).eq(False)
    return_holes = bool(frame.loc[previous_bad | invalid, 'return'].isna().all())
    blocks = list(safe_system_blocks(frame, lags))
    blocked = invalid.copy()
    for k in range(1, lags + 1):
        blocked |= grouped.book_valid.shift(k).eq(False).to_numpy()
    no_lag_bridge = all(not blocked[frame.index.get_indexer(x.index)].any() for _, x, _, _ in blocks)
    checks = {'strict_trade_seq': seq_good, 'session_first_return_nan': first_nan,
              'return_not_bridged': return_holes, 'lags_not_bridged': bool(no_lag_bridge)}
    if not all(checks.values()):
        raise AssertionError(f'Alignment spotcheck failed: {label}, {checks}')
    gap_idx = np.flatnonzero(invalid)
    samples = []
    if len(gap_idx):
        boundaries = gap_idx[np.r_[True, np.diff(gap_idx) != 1]]
        for idx in boundaries[:3]:
            select = frame.iloc[max(0, idx-1):min(len(frame), idx+3)]
            samples.append(select[['trade_seq', 'session', 'book_valid', 'return']].assign(
                **{'return': lambda x: x['return'].astype(object).where(x['return'].notna(), None)}).to_dict('records'))
    return {'label': label, 'symbol': str(frame.symbol.iloc[0]), 'date': str(frame.date.iloc[0]),
            'rows': len(frame), 'invalid_rows': int(invalid.sum()), 'checks': checks,
            'session_first_trade_seq': [int(v) for v in first.trade_seq],
            'first_gap_examples': samples,
            'scope': 'Feature-sequence and return/lag boundary checks; not a fresh raw Order/Trade reconstruction'}


def linear_effect(result, slope, cumulative):
    weights = np.zeros(len(result.params))
    for lag in (range(1, 6) if cumulative else (1,)):
        weights[result.params.index.get_loc(f'{slope}_lag{lag}')] = 1.
    estimate = float(weights @ result.params.to_numpy())
    variance = float(weights @ result.covariance.to_numpy() @ weights)
    se = float(np.sqrt(max(0., variance)))
    z = estimate / se if se else np.nan
    return estimate, se, z, float(2 * stats.norm.sf(abs(z)))


def compare_results(symbol, left, right, full, labels):
    rows = []
    for slope in SLOPE_VARIABLES:
        for cumulative in (False, True):
            a, sea, za, pa = linear_effect(left, slope, cumulative)
            b, seb, zb, pb = linear_effect(right, slope, cumulative)
            c, sec, zc, pc = linear_effect(full, slope, cumulative)
            se_delta = float(np.sqrt(sea ** 2 + seb ** 2))
            z = (b-a) / se_delta if se_delta else np.nan
            rows.append({'symbol': symbol, 'slope': slope, 'effect': 'cumulative' if cumulative else 'immediate',
                         'left_group': labels[0], 'right_group': labels[1],
                         'left_nobs': left.nobs, 'right_nobs': right.nobs,
                         'left_estimate': a, 'right_estimate': b, 'full_month_estimate': c,
                         'left_bps': a*10000, 'right_bps': b*10000, 'full_month_bps': c*10000,
                         'left_standard_error': sea, 'right_standard_error': seb, 'full_standard_error': sec,
                         'left_z': za, 'right_z': zb, 'full_z': zc,
                         'left_p': pa, 'right_p': pb, 'full_p': pc,
                         'difference_right_minus_left': b-a, 'difference_bps': (b-a)*10000,
                         'absolute_difference_bps': abs(b-a)*10000,
                         'same_sign_left_right': bool(np.sign(a) == np.sign(b)),
                         'same_sign_all_three': bool(np.sign(a) == np.sign(b) == np.sign(c)),
                         'difference_z_reference': z, 'difference_wald_reference': z*z,
                         'difference_p_reference': float(stats.chi2.sf(z*z, 1)),
                         'inference': 'independent groups approximation; ignores inter-day dependence; exploratory'})
    return rows


def save_fit(result, group):
    directory = OUT / 'split_coefficients' / group
    directory.mkdir(parents=True, exist_ok=True)
    result.coefficient_table().to_csv(directory / f'{result.symbol}_return.csv', index_label='term')
    result.covariance.to_csv(directory / f'{result.symbol}_return_covariance.csv')


def diagnose_tick_and_splits():
    manifest = read_manifest('tick')
    first, second = split_dates(manifest.date)
    quality = pd.read_csv(ROOT / 'outputs/monthly/data_quality_by_day.csv', dtype={'date': str})
    anomaly = 'SSE.STK.600010'
    missing, complete = split_depth_days(quality, anomaly)
    symbols = manifest.symbol.unique()
    adf = {s: {v: ADFAccumulator() for v in STATE_VARIABLES} for s in symbols}
    residual = {s: {v: ACFAccumulator() for v in STATE_VARIABLES} for s in symbols}
    parameters = {s: {v: coefficient_table('tick', s, v).coefficient for v in STATE_VARIABLES} for s in symbols}
    models = {(s, g): StreamingOLS(5) for s in symbols for g in ('first_half', 'second_half')}
    models.update({(anomaly, g): StreamingOLS(5) for g in ('depth_missing_days', 'depth_complete_days')})
    spot_dates = {(anomaly, missing[0]), (anomaly, complete[0]),
                  ('SSE.STK.600007', str(manifest.loc[manifest.symbol.eq('SSE.STK.600007'), 'date'].iloc[0]))}
    spots = []
    for number, entry in enumerate(manifest.to_dict('records'), 1):
        frame = read_day(entry)
        symbol, date = entry['symbol'], entry['date']
        for state in STATE_VARIABLES:
            values, runs = series_runs(frame, state)
            adf[symbol][state].update(values, runs)
        for kind, x, y, runs in safe_system_blocks(frame):
            values = np.column_stack([np.ones(len(x)), x.to_numpy()])
            names = ['const', *x.columns]
            for state in y.columns:
                beta = parameters[symbol][state].reindex(names).to_numpy()
                if not np.isfinite(beta).all():
                    raise ValueError('Saved coefficients do not match equation design')
                errors = y[state].to_numpy() - values @ beta
                residual[symbol][state].update(errors, runs)
            if kind == 'contemporaneous':
                group = 'first_half' if date in first else 'second_half'
                models[(symbol, group)].update_ols(x, y[['return']])
                if symbol == anomaly:
                    group = 'depth_missing_days' if date in missing else 'depth_complete_days'
                    models[(symbol, group)].update_ols(x, y[['return']])
        if (symbol, date) in spot_dates:
            spots.append(alignment_check(frame, 'missing_depth_day' if symbol == anomaly and date in missing
                                         else 'complete_depth_day' if symbol == anomaly else 'comparison_stock'))
        if number % 10 == 0:
            print(f'tick ADF/residual/QR {number}/{len(manifest)}', flush=True)
    stationarity = pd.DataFrame([{'clock': 'tick', 'symbol': s, 'variable': v, **model.result()}
                                for s, states in adf.items() for v, model in states.items()])
    stationarity.to_csv(OUT / 'stationarity_tick.csv', index=False)
    residual_table = pd.DataFrame([{'clock': 'tick', 'symbol': s, 'equation': v, **model.result()}
                                  for s, states in residual.items() for v, model in states.items()])
    frozen_nobs = pd.read_csv(ROOT / 'outputs/monthly/coefficients/model_diagnostics.csv')
    for row in residual_table.itertuples():
        expected = frozen_nobs.loc[frozen_nobs.symbol.eq(row.symbol) & frozen_nobs.equation.eq(row.equation), 'nobs'].iloc[0]
        if row.nobs != expected:
            raise AssertionError('Diagnostic residual sample differs from frozen regression')
    residual_table.to_csv(OUT / 'residual_autocorr_tick.csv', index=False)
    for model in models.values():
        model.solve()
    for number, entry in enumerate(manifest.to_dict('records'), 1):
        frame = read_day(entry)
        symbol, date = entry['symbol'], entry['date']
        _, x, y, runs = next(safe_system_blocks(frame))
        group = 'first_half' if date in first else 'second_half'
        models[(symbol, group)].update_hac(x, y[['return']], runs)
        if symbol == anomaly:
            group = 'depth_missing_days' if date in missing else 'depth_complete_days'
            models[(symbol, group)].update_hac(x, y[['return']], runs)
        if number % 20 == 0:
            print(f'split HAC {number}/{len(manifest)}', flush=True)
    results = {key: model.results(key[0])['return'] for key, model in models.items()}
    pd.DataFrame([{'symbol': symbol, 'group': group, 'nobs': model.nobs,
                   'parameters': len(model.names), 'rank': model.rank,
                   'scaled_condition_number': model.condition_number, 'hac_bandwidth': 5}
                  for (symbol, group), model in models.items()]).to_csv(
        OUT / 'split_model_diagnostics.csv', index=False)
    for (symbol, group), result in results.items():
        save_fit(result, group)
    comparison = []
    for symbol in symbols:
        if (results[(symbol, 'first_half')].nobs + results[(symbol, 'second_half')].nobs
                != saved_result('tick', symbol).nobs):
            raise AssertionError('Half-month samples do not partition the full regression sample')
        comparison += compare_results(symbol, results[(symbol, 'first_half')], results[(symbol, 'second_half')],
                                      saved_result('tick', symbol), ('first_half', 'second_half'))
    pd.DataFrame(comparison).to_csv(OUT / 'parameter_stability_split_half_tick.csv', index=False)
    depth_comparison = compare_results(anomaly, results[(anomaly, 'depth_missing_days')],
                                       results[(anomaly, 'depth_complete_days')], saved_result('tick', anomaly),
                                       ('depth_missing_days', 'depth_complete_days'))
    pd.DataFrame(depth_comparison).to_csv(OUT / 'anomaly_600010_day_groups.csv', index=False)
    if (results[(anomaly, 'depth_missing_days')].nobs + results[(anomaly, 'depth_complete_days')].nobs
            != saved_result('tick', anomaly).nobs):
        raise AssertionError('Depth-day groups do not partition the full regression sample')
    write_json('event_alignment_spotcheck.json', {'passed': len(spots) == 3, 'checks': spots})
    write_json('split_protocol.json', {'first_half': first, 'second_half': second,
                                     'depth_missing_days_600010': missing, 'depth_complete_days_600010': complete,
                                     'caution': 'Missing-day model uses only valid rows within those six dates, not invalid books. Group differences are descriptive, not causal.'})
    return stationarity, residual_table, pd.DataFrame(comparison), pd.DataFrame(depth_comparison)


def stationarity_3s():
    manifest = read_manifest('time_3s')
    models = {s: {v: ADFAccumulator() for v in STATE_VARIABLES} for s in manifest.symbol.unique()}
    for number, entry in enumerate(manifest.to_dict('records'), 1):
        frame = read_day(entry)
        for state in STATE_VARIABLES:
            values, runs = series_runs(frame, state)
            models[entry['symbol']][state].update(values, runs)
        if number % 40 == 0:
            print(f'3s ADF {number}/{len(manifest)}', flush=True)
    pd.DataFrame([{'clock': 'time_3s', 'symbol': s, 'variable': v, **model.result()}
                  for s, states in models.items() for v, model in states.items()]).to_csv(OUT / 'stationarity_time_3s.csv', index=False)


def anomaly_cross_stock():
    rows, details = [], []
    for clock in CLOCKS:
        for symbol in read_manifest(clock).symbol.unique():
            effects = effect_table(saved_result(clock, symbol))
            effects['clock'] = clock
            details += effects.to_dict('records')
    data = pd.DataFrame(details)
    data.to_csv(OUT / 'effects_all_stocks_all_clocks.csv', index=False)
    for (clock, slope), group in data.groupby(['clock', 'slope']):
        others = group.loc[group.symbol.ne('SSE.STK.600010')]
        unusual = group.loc[group.symbol.eq('SSE.STK.600010')].iloc[0]
        for effect in ('immediate', 'cumulative'):
            values = group[effect + '_effect']
            normal = others[effect + '_effect']
            rows.append({'clock': clock, 'slope': slope, 'effect': effect,
                         '600010_bps': unusual[effect + '_effect'] * 10000,
                         'all10_mean_bps': values.mean()*10000, 'other9_mean_bps': normal.mean()*10000,
                         'all10_median_bps': values.median()*10000, 'other9_median_bps': normal.median()*10000,
                         'mean_shift_including_600010_bps': (values.mean()-normal.mean())*10000,
                         'median_shift_including_600010_bps': (values.median()-normal.median())*10000,
                         'other9_min_bps': normal.min()*10000, 'other9_max_bps': normal.max()*10000})
    pd.DataFrame(rows).to_csv(OUT / 'anomaly_600010_audit.csv', index=False)


def acceptance(stability, adf, residual, split, depth, started):
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1')
    tests = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
                           cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8')
    log = tests.stdout + tests.stderr
    (OUT / 'unit_tests.log').write_text(log, encoding='utf-8')
    if tests.returncode:
        raise RuntimeError(log)
    integrity = freeze_or_verify(verify=True)
    command = [sys.executable, '-B', 'scripts/audit_day1_baseline.py', '--verify',
               '--verification-output', 'outputs/day2_diagnostics/day1_baseline_verification.json',
               '--allow-new-directory', 'outputs/day2_diagnostics']
    check = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8')
    if check.returncode:
        raise AssertionError(check.stdout + check.stderr)
    original_integrity = json.loads((OUT / 'day1_baseline_verification.json').read_text(encoding='utf-8'))
    names = ['var_stability_all_clocks.csv', 'stationarity_tick.csv', 'stationarity_time_3s.csv',
             'residual_autocorr_tick.csv', 'parameter_stability_split_half_tick.csv',
             'anomaly_600010_audit.csv', 'anomaly_600010_day_groups.csv', 'event_alignment_spotcheck.json']
    artifacts = {name: {'exists': (OUT/name).is_file(), 'bytes': (OUT/name).stat().st_size} for name in names}
    assert len(stability) == 40 and len(adf) == 60 and len(residual) == 60 and len(split) == 80 and len(depth) == 8
    assert all(value['bytes'] for value in artifacts.values())
    assert adf.status.eq('ok').all()
    ret = residual.loc[residual.equation.eq('return')]
    summary = {'stable_systems': int(stability.is_stable.sum()), 'systems': len(stability),
               'max_root_min': float(stability.max_eigenvalue_modulus.min()),
               'max_root_max': float(stability.max_eigenvalue_modulus.max()),
               'adf_5pct_reference_rejections': int(adf.reject_unit_root_5pct_reference.sum()),
               'return_residual_max_acf_after5': float(ret.max_abs_acf_after5.max()),
               'stocks_return_after5_acf_ge_0_01': int(ret.after5_exceeds_0_01.sum()),
               'split_effect_sign_disagreements': int((~split.same_sign_left_right).sum()),
               'split_reference_p_lt_0_05': int(split.difference_p_reference.lt(.05).sum())}
    write_json('day2_acceptance.json', {'passed': True, 'unit_tests': int(re.search(r'Ran (\d+) tests?', log).group(1)),
               'failures': 0, 'errors': 0, 'prior_artifacts_verified': integrity['files_verified'],
               'day1_frozen_historical_files_verified': original_integrity['baseline_files'],
               'artifacts': artifacts, 'summary': summary,
               'elapsed_seconds': time.perf_counter()-started, 'peak_working_set_mb': peak_working_set_mb(),
               'raw_month_loaded_at_once': False, 'dependencies_added': [],
               'caveats': ['Segmented pooled ADF uses ordinary DF critical values as reference only; no calibrated panel p value.',
                           'Ljung-Box chi2_m is an unadjusted reference in a fitted dynamic model and segmented sample.',
                           'Split z/Wald assumes independent groups; no correction for inter-day dependence or multiple comparisons.',
                           'Companion stability of estimated conditional dynamics is not proof of data stationarity or profitability.']})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def write_specification_and_summary(stability, adf, residual, split):
    rows = []
    for symbol in adf.symbol.unique():
        station = adf.loc[adf.symbol.eq(symbol)]
        slopes = station.loc[station.variable.isin(SLOPE_VARIABLES)]
        error = residual.loc[residual.symbol.eq(symbol) & residual.equation.eq('return')].iloc[0]
        drift = split.loc[split.symbol.eq(symbol)]
        root = stability.loc[stability.symbol.eq(symbol) & stability.clock.eq('tick')].iloc[0]
        rows.append({'symbol': symbol, 'tick_max_root': root.max_eigenvalue_modulus,
                     'tick_stability_margin': root.stability_margin,
                     'adf_5pct_reference_rejections': int(station.reject_unit_root_5pct_reference.sum()),
                     'slope_acf1_min': slopes.acf_lag1.min(), 'slope_acf1_max': slopes.acf_lag1.max(),
                     'return_residual_max_abs_acf_after5': error.max_abs_acf_after5,
                     'return_ljung_box_p20_reference': error.ljung_box_p20,
                     'half_month_sign_disagreements': int((~drift.same_sign_left_right).sum()),
                     'half_month_reference_p_lt_0_05': int(drift.difference_p_reference.lt(.05).sum()),
                     'half_month_max_abs_difference_bps': drift.absolute_difference_bps.max()})
    pd.DataFrame(rows).to_csv(OUT / 'diagnostics_summary.csv', index=False)
    source_names = ['src/diagnostics.py', 'scripts/run_day2_diagnostics.py',
                    'scripts/audit_day1_baseline.py', 'tests/test_day2_diagnostics.py', 'requirements.txt']
    write_json('diagnostic_specification.json', {
        'state_order': STATE_VARIABLES, 'var_lags': 5, 'adf_difference_lags': 5,
        'acf_max_lag': 20, 'ljung_box_orders': [5, 10, 20], 'split_hac_bandwidth': 5,
        'boundary_policy': 'stock/date/session/original trade_seq gap/invalid book or variable',
        'acf_definition': 'Globally demeaned, within-segment pair product sum divided by global centered sum of squares; actual pairs reported; no per-run demeaning.',
        'adf_reference': 'Constant only, no trend, fixed p=5; standard single-series asymptotic critical values -3.43/-2.86/-2.57 are diagnostic references for pooled segments, not calibrated panel significance.',
        'ljung_box_reference': 'n(n+2)*sum(rho_k^2/(n-k)); chi2_m unadjusted; dynamic-model estimation and segmentation limit calibration.',
        'rho_size_marker': 'abs(rho)>=0.01 is a prespecified descriptive marker, not a trading-economic significance threshold.',
        'split_inference': 'Difference / sqrt(var_left+var_right), assuming independent date groups; ignores inter-day dependence and multiple comparisons.',
        'market_scope': 'Feature-level alignment spotcheck, not new raw-event replay or identification of a missing-depth causal effect.',
        'source_sha256': {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in source_names},
        'method_references': ['https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4481.htm',
                              'https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html'],
        'external_estimator_used': False, 'dependencies_added': []})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-only', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    freeze_or_verify()
    if args.freeze_only:
        return
    started = time.perf_counter()
    stability = stability_all()
    print('40 structural VAR systems checked; starting stock/day streaming', flush=True)
    adf, residual, split, depth = diagnose_tick_and_splits()
    stationarity_3s()
    anomaly_cross_stock()
    write_specification_and_summary(stability, adf, residual, split)
    acceptance(stability, adf, residual, split, depth, started)


if __name__ == '__main__':
    main()
