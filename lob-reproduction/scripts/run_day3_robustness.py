"""Prespecified Day 3 sensitivities; every generated artifact stays in Day 3."""
from __future__ import annotations

import argparse
from dataclasses import asdict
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

from scripts.audit_day1_baseline import fingerprint
from src.chunking import iter_symbol_days, read_feature_chunk, save_feature_chunk
from src.data_processing import assign_trading_sessions
from src.robustness import RobustnessSpec, SESSIONS, estimate_return_spec, master_row, save_tables
from src.streaming_pipeline import peak_working_set_mb
from src.variables import compute_variables

OUT = ROOT/'outputs/day3_robustness'
CLOCKS = {'tick': ('monthly', 'monthly_variables'),
          'time_3s': ('monthly_time_3s', 'monthly_time_3s_variables'),
          'volume_20000': ('monthly_volume_20000', 'monthly_volume_20000_variables'),
          'time_100ms': ('monthly_time_100ms', 'monthly_time_100ms_variables')}
CONTROLS = ('bid_ask_spread', 'trade_amount', 'duration_ms')
CACHE_LEVELS = {'levels_1_2_20': ((1, 2), (2, 20)),
                'levels_2_5_20': ((2, 5), (5, 20)), 'extra_controls_tick': ((1, 5), (5, 20))}


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def protected_files():
    return sorted(p for base in ('data/raw', 'data/processed', 'outputs')
                  for p in (ROOT/base).rglob('*') if p.is_file() and not p.is_relative_to(OUT))


def freeze(verify=False):
    file = OUT/'frozen_pre_day3_manifest.json'
    if not verify:
        if not file.exists():
            dump(file, {'created_utc': datetime.now(timezone.utc).isoformat(),
                        'scope': 'All existing raw/processed/outputs including Day 1 and Day 2; excludes Day 3 only',
                        'files': [fingerprint(p) for p in protected_files()]})
        return
    expected = json.loads(file.read_text(encoding='utf-8'))['files']
    current = {p.relative_to(ROOT).as_posix(): p for p in protected_files()}
    changed, missing = [], []
    for entry in expected:
        path = current.pop(entry['path'], None)
        if path is None:
            missing.append(entry['path'])
        elif fingerprint(path) != entry:
            changed.append(entry['path'])
    result = {'passed': not changed and not missing and not current, 'files_verified': len(expected),
              'changed': changed, 'missing': missing, 'unexpected_new': sorted(current)}
    dump(OUT/'historical_day1_day2_integrity.json', result)
    if not result['passed']:
        raise AssertionError(result)
    return result


def manifest(clock='tick'):
    frame = pd.read_csv(ROOT/'data/processed'/CLOCKS[clock][1]/'manifest.csv', dtype={'symbol': str, 'date': str})
    if frame.empty or frame.duplicated(['symbol', 'date']).any():
        raise ValueError('Invalid feature manifest')
    return frame.sort_values(['symbol', 'date'])


def source_factory(entries):
    def source():
        for entry in entries.to_dict('records'):
            path = (ROOT/entry['path'].replace('\\', '/')).resolve()
            if not path.is_relative_to(ROOT.resolve()):
                raise ValueError('Feature path escapes project')
            data = read_feature_chunk(path)
            if (len(data) != entry['rows'] or set(data.symbol) != {entry['symbol']}
                    or set(data.date.astype(str)) != {entry['date']}):
                raise ValueError('Feature manifest identifiers/row count differ')
            yield entry['symbol'], entry['date'], data
    return source


def build_caches(resume=False):
    started = time.perf_counter()
    source_file = ROOT/'data/raw/backtest_lob_20_month.parquet'
    signatures = {'source': fingerprint(source_file),
                  'variables_sha256': hashlib.sha256((ROOT/'src/variables.py').read_bytes()).hexdigest()}
    entries = {name: [] for name in CACHE_LEVELS}
    if resume and all((OUT/'tmp_features'/name/'feature_metadata.json').exists() for name in CACHE_LEVELS):
        for name, levels in CACHE_LEVELS.items():
            directory = OUT/'tmp_features'/name
            metadata = json.loads((directory/'feature_metadata.json').read_text(encoding='utf-8'))
            if metadata['signatures'] != signatures or metadata['low_levels'] != list(levels[0]) or metadata['high_levels'] != list(levels[1]):
                raise ValueError('Feature cache signature/levels mismatch; do not silently reuse')
            saved = pd.read_csv(directory/'manifest.csv', dtype={'date': str})
            if len(saved) != 220 or not all((ROOT/p.replace('\\', '/')).is_file() for p in saved.path):
                raise ValueError('Incomplete Day 3 feature cache')
        print('Reusing complete, signature-matched Day 3 feature caches', flush=True)
        return
    rows, max_chunk = 0, 0
    for number, (symbol, date, raw) in enumerate(iter_symbol_days(source_file), 1):
        raw = assign_trading_sessions(raw, SESSIONS)
        rows += len(raw)
        max_chunk = max(max_chunk, len(raw))
        for name, (low, high) in CACHE_LEVELS.items():
            data = compute_variables(raw, low_levels=low, high_levels=high)
            directory = OUT/'tmp_features'/name
            file = save_feature_chunk(data, directory)
            entries[name].append({'symbol': symbol, 'date': str(data.date.iloc[0]),
                                  'path': file.relative_to(ROOT).as_posix(), 'rows': len(data)})
            del data
        del raw
        if number % 20 == 0:
            print(f'raw -> three isolated compact caches {number}/220 ({rows:,} snapshots)', flush=True)
    for name, levels in CACHE_LEVELS.items():
        directory = OUT/'tmp_features'/name
        pd.DataFrame(entries[name]).to_csv(directory/'manifest.csv', index=False)
        dump(directory/'feature_metadata.json', {'low_levels': levels[0], 'high_levels': levels[1],
              'signatures': signatures, 'rows': rows, 'stock_days': len(entries[name]),
              'control_timing': 'post-trade best quotes; CNY amount; ms duration',
              'canonical_names': 'Fixed low/high slots, not actual endpoint labels'})
    dump(OUT/'cache_generation_audit.json', {'input_rows': rows, 'stock_days': number,
         'max_chunk_rows': max_chunk, 'raw_month_loaded_at_once': False,
         'elapsed_seconds': time.perf_counter()-started, 'new_feature_root': 'outputs/day3_robustness/tmp_features'})


def frozen_case(spec, exclude=False):
    started = time.perf_counter()
    directory = ROOT/'outputs'/CLOCKS[spec.clock][0]
    effects = pd.read_csv(directory/'coefficients/slope_effects.csv', float_precision='round_trip')
    tests = pd.read_csv(directory/'hypothesis_tests/h1_h3.csv', float_precision='round_trip')
    diagnostics = pd.read_csv(directory/'coefficients/model_diagnostics.csv', float_precision='round_trip')
    diagnostics = diagnostics.loc[diagnostics.equation.eq('return')].copy()
    selected = manifest(spec.clock)
    if exclude:
        effects = effects.loc[effects.symbol.ne('SSE.STK.600010')]
        tests = tests.loc[tests.symbol.ne('SSE.STK.600010')]
        diagnostics = diagnostics.loc[diagnostics.symbol.ne('SSE.STK.600010')]
        selected = selected.loc[selected.symbol.ne('SSE.STK.600010')]
        if effects.symbol.nunique() != 9:
            raise AssertionError('Excluding 600010 must leave nine stocks')
    output = OUT/spec.spec_name
    save_tables(output, effects, tests, diagnostics)
    row = master_row(spec, effects, tests, diagnostics, selected.date.nunique(),
                     source='frozen_tables_reaggregated_no_refit', elapsed_seconds=time.perf_counter()-started)
    dump(output/'run_metadata.json', {**asdict(spec), 'summary': row,
         'source_directory': str(directory.relative_to(ROOT)), 'actual_bonferroni_N': row['n_stocks'],
         'frozen_source': True, 'specification_scope': 'Per-stock estimates unchanged; only cross-stock aggregation changes'})
    return row


def fit_case(spec, entries, resume=False):
    directory = OUT/spec.spec_name
    signature = hashlib.sha256((ROOT/'src/robustness.py').read_bytes()).hexdigest()
    marker = directory/'completed_specification.json'
    expected = json.loads(json.dumps(asdict(spec)))
    if resume and marker.exists():
        saved = json.loads(marker.read_text(encoding='utf-8'))
        if saved['specification'] != expected or saved['robustness_sha256'] != signature:
            raise ValueError(f'Completed {spec.spec_name} has different code/configuration; inspect before reuse')
        if all((directory/f'tables/table{i}_{suffix}.csv').is_file()
               for i, suffix in [(2, 'effects'), (3, 'h1'), (4, 'h2'), (5, 'h3')]):
            print(f'Reusing completed {spec.spec_name}', flush=True)
            return saved['summary']
        raise ValueError('Completed specification has missing tables')
    row = estimate_return_spec(source_factory(entries), directory, spec)
    dump(marker, {'specification': expected, 'robustness_sha256': signature, 'summary': row})
    return row


def verify_bandwidths():
    rows = []
    for symbol in manifest().symbol.unique():
        def read(spec):
            file = OUT/spec/'coefficients'/f'{symbol}_return.csv'
            return pd.read_csv(file, index_col='term', float_precision='round_trip')
        b5, b10, b20 = (read(name) for name in ('hac_b5', 'hac_b10', 'hac_b20'))
        old = pd.read_csv(ROOT/'outputs/monthly/coefficients'/f'{symbol}_return.csv',
                          index_col='term', float_precision='round_trip')
        if b5.index.tolist() != old.index.tolist():
            raise AssertionError('Baseline coefficient order changed')
        error = float(np.max(np.abs(b5.coefficient.to_numpy()-old.coefficient.to_numpy())))
        np.testing.assert_allclose(b5.coefficient, old.coefficient, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(b5.coefficient, b10.coefficient)
        np.testing.assert_array_equal(b5.coefficient, b20.coefficient)
        cov5 = pd.read_csv(OUT/'hac_b5/coefficients'/f'{symbol}_return_covariance.csv', index_col=0).to_numpy()
        frozen = pd.read_csv(ROOT/'outputs/monthly/coefficients'/f'{symbol}_return_covariance.csv', index_col=0).to_numpy()
        relative = float(np.linalg.norm(cov5-frozen)/np.linalg.norm(frozen))
        if relative > 1e-8:
            raise AssertionError('Recomputed B=5 HAC differs materially from frozen baseline')
        rows.append({'symbol': symbol, 'b5_vs_frozen_max_abs_coefficient_error': error,
                     'b5_vs_frozen_relative_covariance_error': relative,
                     'b5_b10_b20_coefficients_exactly_equal': True,
                     'b10_se_differs_from_b5': bool(not np.array_equal(b5.std_error_hac, b10.std_error_hac)),
                     'b20_se_differs_from_b5': bool(not np.array_equal(b5.std_error_hac, b20.std_error_hac))})
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'bandwidth_equivalence_check.csv', index=False)
    return result


def write_findings(master):
    lines = ['# Day 3 有边界的稳健性结果', '',
             '所有设定事先固定；逐笔 L=5、B=5 仍为主基准，不按拒绝率选优。表中为逐股票未调整 5% Wald 拒绝率，不是准确率或获利概率。', '',
             '| 设定 | N | H1 卖/买 | H2 卖/买 | H3 卖近/卖远/买近/买远 |',
             '|---|---:|---|---|---|']
    for r in master.to_dict('records'):
        pair = lambda keys: ' / '.join(f'{r[k]*100:.1f}%' for k in keys)
        lines.append(f"| {r['spec_name']} | {r['n_stocks']} | {pair(['h1_ask_rej_rate','h1_bid_rej_rate'])} | {pair(['h2_ask_rej_rate','h2_bid_rej_rate'])} | {pair(['h3_ask_low_rej_rate','h3_ask_high_rej_rate','h3_bid_low_rej_rate','h3_bid_high_rej_rate'])} |")
    h2_min = min(master.h2_ask_rej_rate.min(), master.h2_bid_rej_rate.min())
    h2_max = max(master.h2_ask_rej_rate.max(), master.h2_bid_rej_rate.max())
    lines += ['', '## 观察与分类', '',
              f'- H2 在本轮全部并列设定中的逐股拒绝率范围为 {h2_min:.1%}–{h2_max:.1%}；是否稳健应同时看侧别、N、Bonferroni 及各股方向，不预设所有设定都强。',
              '- 带宽实验的 OLS 点估计应逐位相同；拒绝率变化只来自 HAC 不确定性。B=5 重算与冻结系数/协方差的误差另见 bandwidth_equivalence_check.csv，不用浮点差异制造新结论。',
              '- H1/H3 与近端均值符号需逐项阅读主表；H3 拒绝不自动说明后续抵消或反转。L=3/8 的累计分别覆盖三/八步，不能当成相同期限的长期冲击响应。',
              '- 剔除 600010 的四口径只重汇总九股已冻结估计，Bonferroni 乘数严格为 9；不把剔除后更显著作为删股理由。共同16天则对所有10股同步删去相同6个日期并重估，不等同于只删无效行。',
              '- 两种替代档位保持规范列名作为低/高槽位；实际档位以 run_metadata 为准。完整20档样本规则不放宽，新特征只存本日 tmp_features。',
              '- extra_controls_tick 是收益方程增加成交后 spread、人民币成交额、毫秒间隔的滞后1–5阶（47参数）。原附录 spread 取成交前，且表述为扩展状态变量；本轮不能声称完整扩展状态系统或成交前价差的逐项等价复刻。',
              '', '## 接续 Day 4', '',
              '- 以上仍为解释性关系，H2 不等于远端预测增益。锁定按日期的预测协议，用同一日历目标和共同样本比较基线→近端→近远端。',
              '- 保留原基准和全部预定稳健性，不以本月显著性挑频率、股票、滞后或阈值；旧月已被反复查看，新月份才能提供更干净的独立检验。',
              '- 预测方程禁止未来/同期未知交易方向；Day 3 含当前方向的解释性收益方程不可直接冒充可交易预测。',
              '- 本轮不做策略收益、成本或库存回测；不同市场机制讨论不作因果结论。']
    (OUT/'robustness_findings.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def acceptance(master, started):
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1')
    tests = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
                           cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8')
    log = tests.stdout+tests.stderr
    (OUT/'unit_tests.log').write_text(log, encoding='utf-8')
    if tests.returncode:
        raise RuntimeError(log)
    integrity = freeze(verify=True)
    verification = subprocess.run([sys.executable, '-B', 'scripts/audit_day1_baseline.py', '--verify',
        '--verification-output', 'outputs/day3_robustness/day1_baseline_verification.json',
        '--allow-new-directory', 'outputs/day2_diagnostics', '--allow-new-directory', 'outputs/day3_robustness'],
        cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8')
    if verification.returncode:
        raise AssertionError(verification.stdout+verification.stderr)
    if len(master) != 14 or not master.all_full_rank.all():
        raise AssertionError('Expected 14 prespecified, full-rank summary rows')
    ex = master.loc[master.spec_name.str.startswith('ex_600010')]
    if len(ex) != 4 or not ex.n_stocks.eq(9).all():
        raise AssertionError('Nine-stock summaries missing')
    equivalence = verify_bandwidths()
    for name, count in [('lags_3',20),('lags_8',50),('extra_controls_tick',47)]:
        diag = pd.read_csv(OUT/name/'coefficients/model_diagnostics.csv')
        if not diag.parameters.eq(count).all():
            raise AssertionError('Parameter-count acceptance failed')
    for row in master.itertuples():
        case = OUT/row.spec_name
        if not all((case/'tables'/f'table{i}_{suffix}.csv').is_file() for i,suffix in [(2,'effects'),(3,'h1'),(4,'h2'),(5,'h3')]):
            raise AssertionError('Missing core tables')
        if row.spec_name.startswith('ex_600010'):
            table = pd.read_csv(case/'tables/table4_h2.csv')
            source = pd.read_csv(case/'hypothesis_tests/h1_h3.csv')
            for side in ('ask','bid'):
                expected = min(1., 9*source.loc[source.hypothesis.eq('H2') & source.side.eq(side),'p_value'].min())
                np.testing.assert_allclose(table.loc[table.side.eq(side),'bonferroni_min_p'], expected, rtol=1e-12, atol=1e-15)
    dump(OUT/'day3_acceptance.json', {'passed': True,
         'unit_tests': int(re.search(r'Ran (\d+) tests?',log).group(1)), 'failures':0,'errors':0,
         'prior_artifacts_verified': integrity['files_verified'], 'experiments': master.to_dict('records'),
         'all_experiments_full_rank': True, 'bandwidth_point_estimates_exactly_equal': True,
         'b5_max_abs_coefficient_error_vs_frozen': float(equivalence.b5_vs_frozen_max_abs_coefficient_error.max()),
         'elapsed_seconds': time.perf_counter()-started, 'peak_working_set_mb': peak_working_set_mb(),
         'dependencies_added': [], 'raw_month_loaded_at_once': False,
         'control_timing': 'post-trade spread sensitivity, CNY amount, milliseconds; not exact pre-trade appendix replication',
         'source_sha256': {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                           for name in ('src/robustness.py','scripts/run_day3_robustness.py','tests/test_day3_robustness.py','requirements.txt')}})
    print(master[['spec_name','n_stocks','n_days','total_nobs','h1_ask_rej_rate','h1_bid_rej_rate',
                  'h2_ask_rej_rate','h2_bid_rej_rate']].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    freeze()
    if args.freeze_only:
        return
    started = time.perf_counter()
    day2 = json.loads((ROOT/'outputs/day2_diagnostics/split_protocol.json').read_text(encoding='utf-8'))
    missing, complete = day2['depth_missing_days_600010'], day2['depth_complete_days_600010']
    if len(missing)!=6 or len(complete)!=16 or set(missing)&set(complete):
        raise AssertionError('Common date protocol differs from Day 2')
    quality = pd.read_csv(ROOT/'outputs/monthly/data_quality_by_day.csv',dtype={'date':str})
    if quality.loc[quality.date.isin(complete),'invalid_books'].sum()!=0:
        raise AssertionError('Common sixteen dates are not full-depth for all stocks')
    build_caches(args.resume)
    rows = [frozen_case(RobustnessSpec('frozen_tick_baseline'))]
    for clock in CLOCKS:
        rows.append(frozen_case(RobustnessSpec('ex_600010_'+clock, clock=clock), exclude=True))
    entries = manifest()
    compact_specs = [RobustnessSpec('hac_b5'), RobustnessSpec('hac_b10',hac_bandwidth=10),
                     RobustnessSpec('hac_b20',hac_bandwidth=20), RobustnessSpec('lags_3',lags=3),
                     RobustnessSpec('lags_8',lags=8), RobustnessSpec('common_16_complete_days_tick',dates=tuple(complete))]
    for spec in compact_specs:
        rows.append(fit_case(spec, entries, args.resume))
    for name, (low, high) in CACHE_LEVELS.items():
        directory = OUT/'tmp_features'/name
        metadata = json.loads((directory/'feature_metadata.json').read_text(encoding='utf-8'))
        if metadata['low_levels'] != list(low) or metadata['high_levels'] != list(high):
            raise ValueError('Feature endpoints do not match specification')
        new_entries = pd.read_csv(directory/'manifest.csv', dtype={'date':str})
        spec = RobustnessSpec(name, low_levels=low, high_levels=high,
                              extra_controls=CONTROLS if name=='extra_controls_tick' else ())
        rows.append(fit_case(spec, new_entries, args.resume))
    master = pd.DataFrame(rows)
    master.to_csv(OUT/'robustness_master_summary.csv',index=False)
    write_findings(master)
    acceptance(master, started)


if __name__ == '__main__':
    main()
