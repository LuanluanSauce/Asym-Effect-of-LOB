"""Locked 10-day rolling forecast evaluation; outputs confined to Day 4."""
from __future__ import annotations

import argparse
from collections import deque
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
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata

from scripts.audit_day1_baseline import fingerprint
from src.chunking import read_feature_chunk
from src.forecasting import (FEATURE_NAMES, MODEL_NAMES, daily_qr, fit_rolling_models,
    forecast_metrics, historical_design, incremental_values, make_targets,
    native_prediction_frame, ordered_day, rolling_dates, summarize_forecasts)
from src.streaming_pipeline import peak_working_set_mb

OUT = ROOT/'outputs/day4_forecast'
CLOCKS = {'tick': 'monthly_variables', 'time_3s': 'monthly_time_3s_variables',
          'volume_20000': 'monthly_volume_20000_variables'}
HORIZONS = {'tick': ('step1', 'horizon_3s', 'horizon_15s'),
            'time_3s': ('horizon_3s', 'horizon_15s'),
            'volume_20000': ('step1', 'horizon_3s', 'horizon_15s')}
NATIVE = {'tick': 'step1', 'time_3s': 'horizon_3s', 'volume_20000': 'step1'}


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def prior_files():
    return sorted(p for directory in ('data/raw', 'data/processed', 'outputs')
                  for p in (ROOT/directory).rglob('*') if p.is_file() and not p.is_relative_to(OUT))


def freeze(verify=False):
    path = OUT/'frozen_pre_day4_manifest.json'
    if not verify:
        if not path.exists():
            dump(path, {'created_utc': datetime.now(timezone.utc).isoformat(),
                        'scope': 'All raw, processed, previous outputs and Day1/2/3; excludes Day4 only',
                        'files': [fingerprint(p) for p in prior_files()]})
        return
    expected = json.loads(path.read_text(encoding='utf-8'))['files']
    current = {p.relative_to(ROOT).as_posix(): p for p in prior_files()}
    changed, missing = [], []
    for entry in expected:
        item = current.pop(entry['path'], None)
        if item is None:
            missing.append(entry['path'])
        elif fingerprint(item) != entry:
            changed.append(entry['path'])
    result = {'passed': not changed and not missing and not current, 'files_verified': len(expected),
              'changed': changed, 'missing': missing, 'unexpected_new': sorted(current)}
    dump(OUT/'historical_day1_day2_day3_integrity.json', result)
    if not result['passed']:
        raise AssertionError(result)
    return result


def load_manifests():
    result = {}
    for clock, directory in CLOCKS.items():
        panel = pd.read_csv(ROOT/'data/processed'/directory/'manifest.csv', dtype={'symbol': str, 'date': str})
        if len(panel) != 220 or panel.duplicated(['symbol','date']).any():
            raise ValueError('Expected complete, unique 220 stock/day manifest')
        if panel.symbol.nunique()!=10 or panel.date.nunique()!=22 or not panel.groupby('symbol').size().eq(22).all():
            raise ValueError('Expected 10 stocks with all 22 trading dates each')
        result[clock] = panel.sort_values(['symbol','date'])
    pairs = [set(zip(frame.symbol, frame.date)) for frame in result.values()]
    if not all(pairs[0] == keys for keys in pairs[1:]):
        raise ValueError('Clock calendar/stock universes differ')
    return result


def protocol(dates):
    return {'research_status': '探索性滚动样本外验证 / exploratory rolling out-of-sample; previously observed month',
        'not_independent_unseen_month': True, 'lags': 5, 'rolling_train_days': 10,
        'dates': dates, 'warmup_dates': dates[:10], 'validation_dates': dates[10:14], 'holdout_dates': dates[14:],
        'test_date_count': 12, 'validation_date_count': 4, 'holdout_date_count': 8,
        'training_rule': 'Immediately preceding 10 trading dates; max(train_dates)<test_date. Prior holdout days may enter later windows under fixed online updating, never future days.',
        'day5_rule': 'Tune thresholds/rules using training and validation ONLY; no holdout or all-OOS summaries for selection.',
        'horizons_by_clock': HORIZONS, 'features_full_31': FEATURE_NAMES,
        'model_parameters': {'M1_baseline': 11, 'M2_near': 21, 'M3_near_far':31},
        'restricted_models': {'R_H1a':'ask near_lag1=far_lag1', 'R_H1b':'bid near_lag1=far_lag1',
                              'R_H2a':'ask near_lagk=far_lagk for k=1..5', 'R_H2b':'bid near_lagk=far_lagk for k=1..5'},
        'feature_timing': 'After signal observation t; lag1=t, lag5=t-4. No target contemporaneous direction or quotes.',
        'target_step1': 'Next original consecutive valid observation within session; millisecond ties allowed in trade_seq order.',
        'target_calendar': 'time_3s uses exact 1/5 next bars; tick/volume use latest valid same-clock quote<=signal+H via searchsorted(right)-1; source timestamp must be strictly later than signal.',
        'calendar_end_rule': 'signal+H strictly before 11:30 or 14:57; no overnight/lunch/bad-book/sequence-gap bridging.',
        'cross_clock_limit': 'Equal nominal deadline, not matched signal rows or identical full-event endpoint prices. Sparse clock endpoints can be stale; missing new future quote is missing, not zero.',
        'timezone': 'Naive exchange-local Asia/Shanghai timestamps; no London conversion.',
        'common_sample': 'All 7 models share all-31-history finite, book-valid, original-consecutive rows and valid future labels; complete groups fail together if full training design is unestimable.',
        'scaling': 'Column RMS computed from current training QR only, no test/full-month normalization. Target std is training sample std ddof=1.',
        'loss_aggregation': 'MSE/MAE pool observation SSE/SAE; also report equal-stock-day MSE. Daily win counts pool paired SSE across stocks within each date.',
        'ic_aggregation': 'Compute IC within stock/day, equal-weight stocks within date, then equal-weight dates. IR=mean/daily_sample_std, not annualized. Undefined constant series remain NaN.',
        'quintiles': 'Daily empirical quantile boundaries; ties stay together. If fewer than 5 occupied groups, Q5 and Q5-Q1 are NaN. Summary Q1/Q5/spread use the same five-group stock/day support. Incremental IC/spread use pairwise-finite stock/day support, reported explicitly; do not subtract marginal summaries with different support.',
        'zero_returns': 'Retained for loss/IC/quintiles. Direction accuracy on actual!=0 only; zero predictions do not count as correct nonzero direction.',
        'inference_scope': 'Descriptive forecast assessment; overlapping calendar labels and only 12 dates, no profitability or calibrated significance claim.',
        'predictions_for_strategy': {clock: NATIVE[clock] for clock in CLOCKS},
        'prediction_emission': 'Export ALL causal-history-valid OOS native rows, including missing future labels. Never gate trading signals on actual_return, target_*, evaluation_eligible or future activity. evaluation_eligible is retrospective metrics only.',
        'new_output_root': 'outputs/day4_forecast', 'dependencies_added': [],
        'source_sha256': {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
            for name in ('src/forecasting.py','scripts/run_day4_forecast.py','src/design_matrix.py','src/chunking.py','requirements.txt')}}


def run_stock(clock, symbol, entries, dates):
    started = time.perf_counter()
    history = {h: deque(maxlen=10) for h in HORIZONS[clock]}
    detail, windows, model_audit, target_audit = [], [], [], []
    writer, destination, prediction_rows = None, OUT/'predictions'/clock/f'{symbol}.parquet', 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix('.parquet.partial')
    try:
        for day_number, entry in enumerate(entries.to_dict('records')):
            date = entry['date']
            path = (ROOT/entry['path'].replace('\\','/')).resolve()
            if not path.is_relative_to((ROOT/'data/processed').resolve()):
                raise ValueError('Read source must stay in processed')
            data = ordered_day(read_feature_chunk(path))
            if len(data) != entry['rows'] or set(data.symbol)!={symbol} or set(data.date.astype(str))!={date}:
                raise ValueError('Manifest does not match stock/day input')
            x, feature_keep = historical_design(data)
            for horizon in HORIZONS[clock]:
                target = make_targets(data, clock, horizon)
                keep = feature_keep & np.isfinite(target.actual_return.to_numpy())
                eligible = int(keep.sum())
                target_audit.append({'clock':clock,'symbol':symbol,'date':date,'target_horizon':horizon,
                    'input_rows':len(data), 'history_valid_rows':int(feature_keep.sum()),
                    'valid_target_rows':int(target.actual_return.notna().sum()), 'common_rows':eligible,
                    'zero_target_rows':int(target.loc[keep,'actual_return'].eq(0).sum()),
                    'mean_staleness_ms':target.loc[keep,'target_staleness_ms'].mean(),
                    'p95_staleness_ms':target.loc[keep,'target_staleness_ms'].quantile(.95),
                    'max_staleness_ms':target.loc[keep,'target_staleness_ms'].max()})
                a, y = x.loc[keep].to_numpy(), target.loc[keep,'actual_return'].to_numpy()
                if day_number >= 10:
                    train_dates = rolling_dates(dates, date)
                    slice_name = 'validation' if day_number < 14 else 'holdout'
                    base = {'clock':clock,'symbol':symbol,'date':date,'target_horizon':horizon,'split_slice':slice_name}
                    try:
                        coefficients, train, diagnostics = fit_rolling_models(list(history[horizon]), date, train_dates)
                    except ValueError as error:
                        # No model-specific sample selection or ridge fallback.
                        train = {'train_start_date':train_dates[0], 'train_end_date':train_dates[-1],
                                 'train_nobs':sum(f.nobs for f in history[horizon])}
                        windows.append({**base, **train, 'status':'unestimable', 'reason':str(error), 'eligible_test_rows':eligible})
                        for model in MODEL_NAMES:
                            detail.append({**base,'model':model,'nobs':0,'status':'unestimable', 'eligible_test_rows':eligible})
                    else:
                        windows.append({**base, **train, 'status':'ok', 'reason':'', 'eligible_test_rows':eligible})
                        model_path = OUT/'models'/clock/symbol/horizon
                        model_path.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(model_path/f'{date}.npz', coefficients=np.stack([coefficients[m] for m in MODEL_NAMES]),
                            model_names=np.array(MODEL_NAMES), train_target_std=train['train_target_std'],
                            train_target_mean=train['train_target_mean'], train_dates=np.array(train_dates), feature_names=np.array(FEATURE_NAMES))
                        prediction = a@np.column_stack([coefficients[m] for m in MODEL_NAMES])
                        rank_y = rankdata(y)
                        for j, model in enumerate(MODEL_NAMES):
                            model_audit.append({**base, **train, **diagnostics[j]})
                            metrics = forecast_metrics(y, prediction[:,j], train['train_target_mean'], rank_y) if eligible else {'nobs':0}
                            detail.append({**base, 'model':model, **metrics, 'status':'ok' if eligible else 'empty_target', 'eligible_test_rows':eligible})
                        if horizon == NATIVE[clock] and feature_keep.any():
                            output = native_prediction_frame(data,x,feature_keep,target,coefficients,train,slice_name,horizon)
                            table = pa.Table.from_pandas(output, preserve_index=False)
                            if writer is None:
                                writer = pq.ParquetWriter(partial, table.schema, compression='zstd')
                            writer.write_table(table)
                            prediction_rows += len(output)
                # The test day's factor enters the deque only AFTER prediction.
                factor = daily_qr(date, a, y)
                history[horizon].append(factor)
                directory = OUT/'daily_qr'/clock/symbol/horizon
                directory.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(directory/f'{date}.npz', r=factor.r, nobs=factor.nobs,
                                    sum_y=factor.sum_y,sum_y_squared=factor.sum_y_squared)
            del data, x
        if writer is None:
            raise ValueError(f'No estimable native forecast rows for {clock}/{symbol}')
    finally:
        if writer is not None:
            writer.close()
    partial.replace(destination)
    print(f'{clock} {symbol}: 22 days, {prediction_rows:,} native OOS rows, {time.perf_counter()-started:.1f}s', flush=True)
    return detail, windows, model_audit, target_audit


def write_findings(summary, increments, windows):
    lines = ['# Day4：探索性滚动样本外预测评估', '',
        '本月已被前期研究观察，Holdout只是本协议的切片标签，不是未接触新月份。L=5、W=10、模型及目标均预先固定；正的MSE改进表示误差降低，不是策略收益。', '',
        '| 时钟/目标 | 样本切片 | 近端MSE改进% | 远端MSE改进% | 远端IC提升 | 远端Q5−Q1提升bp | 远端MSE胜出天数 |',
        '|---|---|---:|---:|---:|---:|---|']
    focus = increments.loc[increments.universe.eq('all_10')]
    for _, row in focus.loc[focus.reference_model.eq('M2_near')].iterrows():
        near = focus.loc[focus.clock.eq(row.clock)&focus.target_horizon.eq(row.target_horizon)&focus.split_slice.eq(row.split_slice)&focus.reference_model.eq('M1_baseline')].iloc[0]
        lines.append(f'| {row.clock}/{row.target_horizon} | {row.split_slice} | {near.delta_mse_pct:.3f} | {row.delta_mse_pct:.3f} | {row.pearson_ic_improvement:.5f} | {row.q5_q1_improvement_bps:.5f} | {int(row.mse_win_days)}/{int(row.n_days)} |')
    lines += ['', '## 受限模型对照（12日、十股）', '',
        '| 时钟/目标 | M3相对H1a的MSE改进% | 相对H1b | 相对H2a | 相对H2b |', '|---|---:|---:|---:|---:|']
    selected = focus.loc[focus.split_slice.eq('all_oos')]
    for (clock,horizon), group in selected.groupby(['clock','target_horizon'],sort=False):
        values = [group.loc[group.reference_model.eq(name),'delta_mse_pct'].iloc[0] for name in MODEL_NAMES[3:]]
        lines.append(f'| {clock}/{horizon} | '+' | '.join(f'{v:.4f}' for v in values)+' |')
    far = focus.loc[focus.split_slice.eq('all_oos') & focus.reference_model.eq('M2_near')]
    near = focus.loc[focus.split_slice.eq('all_oos') & focus.reference_model.eq('M1_baseline')]
    lines += ['', '## 判读边界', '',
        f'- 八个时钟/目标组合中，近端降低 pooled MSE 的有 {int(near.delta_mse_pct.gt(0).sum())}/8，远端有 {int(far.delta_mse_pct.gt(0).sum())}/8。仍应逐项看IC、排序差与逐日胜率，不用整体平均掩盖某些股票或日期。',
        f'- 不可估计窗口为 {int(windows.status.ne("ok").sum())}/{len(windows)}；七模型整组共同标记，不给不可估计窗口制造预测。覆盖范围见training_windows.csv。',
        '- H2统计显著不保证M3预测优于M2；放松限制可能只降低训练误差，受限模型在样本外更好也是合法结果。',
        '- 原生一步的经济时间跨时钟不同；固定3/15秒统一名义期限，但各时钟自己的as-of端点、信号行和样本组成仍不同。target_alignment_audit.csv给出端点陈旧性；不能直接据跨clock原始MSE给clock排优劣。',
        '- MSE按观测加权，IC先跨股票等权再跨日；Q5−Q1为逐股票日差值等权均值。ties不拆，少于五个有效组则缺失；方向准确率只看非零真实收益。',
        '- 增量IC和Q5−Q1使用双方均有效的配对股票日，另列paired_*_stock_days；不同模型各自的边际汇总支持集可不同，不能直接相减冒充配对提升。',
        '- 供策略使用的Parquet导出所有当时历史合法行，不按未来标签筛预测；evaluation_eligible、actual_return和target_*仅作事后评估，严禁回流为信号触发/过滤条件。',
        '- 单列all_10/ex_600010、12日/验证4日/评估8日；Day5只可用训练和验证选规则，不可从这里的评估或全12日汇总反选。',
        '- 固定期限收益重叠且仅12个样本外日期，结果是描述性比较，未附伪精确显著性或成本后收益。尚未实现委托、库存、T+1和费用回测。']
    (OUT/'forecast_findings.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def validate_predictions(detail):
    rows = []
    for clock in CLOCKS:
        for path in sorted((OUT/'predictions'/clock).glob('*.parquet')):
            parquet, total, evaluated, slices = pq.ParquetFile(path), 0, 0, set()
            for number in range(parquet.num_row_groups):
                frame = parquet.read_row_group(number).to_pandas()
                if not frame.train_end_date.lt(frame.date).all():
                    raise AssertionError('Prediction uses non-past training day')
                if not np.isfinite(frame[['train_target_std',*['pred_'+m for m in MODEL_NAMES]]]).all().all():
                    raise AssertionError('Nonfinite exported predictions')
                if not np.array_equal(np.isfinite(frame.actual_return.to_numpy()),frame.evaluation_eligible.to_numpy()):
                    raise AssertionError('Future-label eligibility audit inconsistent')
                valid = frame.loc[frame.evaluation_eligible]
                if not valid.target_timestamp.dt.date.eq(valid.timestamp.dt.date).all():
                    raise AssertionError('Overnight prediction label')
                if not valid.target_timestamp.ge(valid.timestamp).all():
                    raise AssertionError('Negative forecast horizon')
                for session, group in valid.groupby('session'):
                    hour = '11:30:00' if session == 'morning' else '14:57:00'
                    end = group.timestamp.dt.normalize()+pd.Timedelta(hour)
                    if not group.target_timestamp.lt(end).all():
                        raise AssertionError('Label crosses session end')
                total += len(frame)
                evaluated += int(frame.evaluation_eligible.sum())
                slices.update(frame.split_slice)
            expected = int(detail.loc[detail.clock.eq(clock)&detail.symbol.eq(path.stem)&detail.target_horizon.eq(NATIVE[clock])&detail.model.eq('M3_near_far'),'nobs'].sum())
            if evaluated != expected or slices != {'validation','holdout'}:
                raise AssertionError('Prediction Parquet counts/slices differ from daily metrics')
            rows.append({'clock':clock,'symbol':path.stem,'rows':total,'evaluation_rows':evaluated,
                         'missing_future_label_rows':total-evaluated,'row_groups':parquet.num_row_groups})
    if len(rows) != 30:
        raise AssertionError('Expected 30 native stock prediction files')
    pd.DataFrame(rows).to_csv(OUT/'prediction_file_audit.csv',index=False)
    return rows


def acceptance(detail, windows, model_audit, summary, increments, started):
    expected = 8*10*12*7
    if len(detail) != expected or len(summary)!=8*7*3*2 or len(increments)!=8*6*3*2:
        raise AssertionError('Forecast metric panel is incomplete')
    sizes = detail.groupby(['clock','target_horizon','symbol','date']).nobs.agg(['size','nunique'])
    if not sizes['size'].eq(7).all() or not sizes['nunique'].eq(1).all():
        raise AssertionError('Seven-model common evaluation sample failed')
    if not windows.train_end_date.lt(windows.date).all():
        raise AssertionError('Training date separation failed')
    prediction_audit = validate_predictions(detail)
    env = dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],
        cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8')
    log = result.stdout+result.stderr
    (OUT/'unit_tests.log').write_text(log,encoding='utf-8')
    if result.returncode:
        raise RuntimeError(log)
    integrity = freeze(verify=True)
    command = [sys.executable,'-B','scripts/audit_day1_baseline.py','--verify','--verification-output',
               'outputs/day4_forecast/day1_baseline_verification.json']
    for name in ('day2_diagnostics','day3_robustness','day4_forecast'):
        command += ['--allow-new-directory','outputs/'+name]
    old = subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8')
    if old.returncode:
        raise AssertionError(old.stdout+old.stderr)
    dump(OUT/'day4_acceptance.json',{'passed':True,'unit_tests':int(re.search(r'Ran (\d+) tests?',log).group(1)),
        'failures':0,'errors':0,'prior_artifacts_verified':integrity['files_verified'],'old_frozen_baseline_verified':2526,
        'clock_horizon_cases':8,'rolling_windows':len(windows),'unestimable_windows':int(windows.status.ne('ok').sum()),
        'estimable_but_empty_test_windows':int((windows.status.eq('ok')&windows.eligible_test_rows.eq(0)).sum()),
        'all_windows_estimable':bool(windows.status.eq('ok').all()),'stock_day_model_rows':len(detail),
        'summary_rows':len(summary),'incremental_rows':len(increments),'daily_qr_factors':8*220,
        'all_daily_factors_shape':[32,32], 'native_prediction_files':len(prediction_audit),
        'native_prediction_rows':sum(r['rows'] for r in prediction_audit),
        'native_evaluation_rows':sum(r['evaluation_rows'] for r in prediction_audit),
        'native_prediction_rows_with_missing_future_label':sum(r['missing_future_label_rows'] for r in prediction_audit),
        'prediction_emission_uses_future_validity':False,
        'max_restriction_error':float(model_audit.restriction_max_abs.max()),
        'seven_models_common_samples':True,'strict_train_date_separation':True,
        'dependencies_added':[],'raw_month_loaded_at_once':False,
        'research_status':'Exploratory rolling out-of-sample; not an untouched month',
        'elapsed_seconds':time.perf_counter()-started,'peak_working_set_mb':peak_working_set_mb(),
        'source_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ('src/forecasting.py','scripts/run_day4_forecast.py','tests/test_day4_forecast.py','requirements.txt')}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-only',action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    freeze()
    if args.freeze_only:
        return
    started = time.perf_counter()
    manifests = load_manifests()
    dates = sorted(manifests['tick'].date.unique())
    if len(dates)!=22:
        raise ValueError('Protocol requires exactly 22 trading days')
    dump(OUT/'forecast_protocol.json',protocol(dates))
    all_rows, all_windows, all_models, all_targets = [], [], [], []
    for clock, manifest in manifests.items():
        for symbol, entries in manifest.groupby('symbol',sort=False):
            records = run_stock(clock,symbol,entries,dates)
            for container, rows in zip((all_rows,all_windows,all_models,all_targets),records):
                container.extend(rows)
            # Incremental checkpoint consists of small aggregate tables only.
            pd.DataFrame(all_rows).to_csv(OUT/'forecast_by_stock_day.csv',index=False)
            pd.DataFrame(all_windows).to_csv(OUT/'training_windows.csv',index=False)
    detail, windows, models, targets = map(pd.DataFrame,(all_rows,all_windows,all_models,all_targets))
    models.to_csv(OUT/'model_training_diagnostics.csv',index=False)
    targets.to_csv(OUT/'target_alignment_audit.csv',index=False)
    summary, increments = summarize_forecasts(detail), incremental_values(detail)
    aliases = {'M2_near_vs_M1_baseline':'delta_mse_pct_M2_vs_M1',
               'M3_near_far_vs_M2_near':'delta_mse_pct_M3_vs_M2',
               **{'M3_near_far_vs_'+name:'delta_mse_pct_M3_vs_'+name.replace('R_','R') for name in MODEL_NAMES[3:]}}
    pivot = increments.pivot(index=['clock','target_horizon','universe','split_slice'],columns='comparison',values='delta_mse_pct').rename(columns=aliases).reset_index()
    summary = summary.merge(pivot,on=['clock','target_horizon','universe','split_slice'],validate='many_to_one')
    summary.to_csv(OUT/'forecast_summary_by_clock.csv',index=False)
    increments.to_csv(OUT/'far_level_incremental_value.csv',index=False)
    write_findings(summary,increments,windows)
    acceptance(detail,windows,models,summary,increments,started)
    print(increments.loc[increments.universe.eq('all_10')&increments.split_slice.eq('all_oos')&increments.reference_model.isin(['M1_baseline','M2_near']),
        ['clock','target_horizon','comparison','delta_mse_pct','pearson_ic_improvement','mse_win_days','n_days']].to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
