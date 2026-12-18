"""Causal daily rolling forecasts: common rows, calendar labels and QR constraints.

Features and retrospective labels are deliberately separate. A missing future
label may exclude an evaluation row, but never changes its available features.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.linalg import solve, solve_triangular
from scipy.stats import rankdata

from .design_matrix import STATE_VARIABLES

LAGS = 5
GROUPS = ['symbol', 'date', 'session']
FEATURE_NAMES = ['const', *[f'{v}_lag{k}' for v in STATE_VARIABLES for k in range(1, 6)]]
MODEL_NAMES = ('M1_baseline', 'M2_near', 'M3_near_far', 'R_H1a', 'R_H1b', 'R_H2a', 'R_H2b')
NEAR = ('log_slope_ask_1_5', 'log_abs_slope_bid_1_5')
SESSION_TIMES = {'morning': ('09:30:00', '11:30:00'), 'afternoon': ('13:00:00', '14:57:00')}


def ordered_day(frame):
    required = set(GROUPS + ['timestamp', 'trade_seq', 'book_valid', 'log_midquote', *STATE_VARIABLES])
    if required - set(frame):
        raise ValueError(f'Missing forecast columns: {sorted(required-set(frame))}')
    data = frame.sort_values(['symbol', 'date', 'timestamp', 'trade_seq'], kind='stable').reset_index(drop=True).copy()
    data['timestamp'] = pd.to_datetime(data.timestamp)
    if data.duplicated(['symbol', 'date', 'trade_seq']).any():
        raise ValueError('Duplicate original observation sequence')
    if not data.groupby(GROUPS, sort=False).trade_seq.diff().dropna().gt(0).all():
        raise ValueError('Sequence must increase with exchange time')
    for session, group in data.groupby('session', sort=False):
        if session not in SESSION_TIMES:
            raise ValueError('Only continuous-auction sessions allowed')
        start, end = SESSION_TIMES[session]
        day = pd.to_datetime(group.date.astype(str)).dt.normalize()
        if not (group.timestamp.ge(day+pd.Timedelta(start)) & group.timestamp.lt(day+pd.Timedelta(end))).all():
            raise ValueError('Timestamp outside declared session')
    return data


def historical_design(data):
    """31 columns; target lag1 is signal t, target lag5 is signal t-4.

    No label or future-validity information is consulted here. The returned
    Boolean mask is identical for ALL models, including reduced models.
    """
    grouped = data.groupby(GROUPS, sort=False)
    columns = {'const': pd.Series(1., index=data.index)}
    for variable in STATE_VARIABLES:
        for lag in range(1, 6):
            columns[f'{variable}_lag{lag}'] = data[variable] if lag == 1 else grouped[variable].shift(lag-1)
    x = pd.DataFrame(columns, index=data.index)
    valid = data.book_valid.fillna(False).astype(bool) & np.isfinite(data[STATE_VARIABLES]).all(axis=1)
    keep = valid.to_numpy().copy()
    validity = valid.groupby([data[c] for c in GROUPS], sort=False)
    for age in range(1, 5):
        keep &= validity.shift(age).eq(True).to_numpy()
        keep &= data.trade_seq.sub(grouped.trade_seq.shift(age)).eq(age).to_numpy()
    keep &= np.isfinite(x.to_numpy()).all(axis=1)
    return x, keep


def make_targets(data, clock, horizon):
    """As-of labels never cross invalid-book/sequence breaks or sessions.

    step1 allows ordered trades tied in milliseconds. Calendar labels require
    a STRICTLY later source timestamp. No new snapshot means missing, not zero.
    Calendar deadlines at or beyond session end are always rejected.
    """
    if clock not in ('tick', 'time_3s', 'volume_20000'):
        raise ValueError('Unsupported clock')
    seconds = {'horizon_3s': 3, 'horizon_15s': 15}.get(horizon)
    if horizon != 'step1' and seconds is None:
        raise ValueError('Unsupported target')
    n = len(data)
    y = np.full(n, np.nan)
    target_ns = np.full(n, np.iinfo(np.int64).min, dtype=np.int64)
    deadline_ns = target_ns.copy()
    for (_, date, session), group in data.groupby(GROUPS, sort=False):
        idx = group.index.to_numpy()
        times = group.timestamp.to_numpy(dtype='datetime64[ns]').astype('int64')
        seq = group.trade_seq.to_numpy()
        prices = group.log_midquote.to_numpy(dtype=float)
        valid = group.book_valid.fillna(False).to_numpy(dtype=bool) & np.isfinite(prices)
        breaks = np.r_[True, (np.diff(seq) != 1) | ~valid[1:] | ~valid[:-1]]
        runs = np.cumsum(breaks)
        positions = np.arange(len(group))
        if horizon == 'step1' or clock == 'time_3s':
            offset = 1 if horizon == 'step1' else seconds//3
            candidates = positions+offset
            safe = np.minimum(candidates, len(group)-1)
            keep = (candidates < len(group)) & valid & valid[safe] & (runs == runs[safe])
            keep &= seq[safe]-seq == offset
            if seconds is not None:
                deadline = times+seconds*1_000_000_000
                keep &= times[safe] == deadline
            else:
                deadline = times[safe]
        else:
            deadline = times+seconds*1_000_000_000
            available = np.flatnonzero(valid)
            if not len(available):
                continue
            candidate_index = np.searchsorted(times[available], deadline, side='right')-1
            safe = available[np.maximum(candidate_index, 0)]
            # Also reject a deadline whose last known row is invalid or belongs
            # to another valid run; never skip a bad interval by searching valids.
            last = np.searchsorted(times, deadline, side='right')-1
            last = np.maximum(last, 0)
            keep = (candidate_index >= 0) & valid & valid[last] & (runs == runs[safe]) & (runs == runs[last])
            keep &= times[safe] > times
        if seconds is not None:
            end = pd.Timestamp(str(date)+' '+SESSION_TIMES[session][1]).value
            keep &= deadline < end
            keep &= times[safe] > times
        selected = idx[keep]
        y[selected] = prices[safe[keep]]-prices[keep]
        target_ns[selected] = times[safe[keep]]
        deadline_ns[selected] = deadline[keep]
    result = pd.DataFrame({'actual_return': y, 'target_timestamp': pd.to_datetime(target_ns),
                           'target_deadline': pd.to_datetime(deadline_ns)}, index=data.index)
    result['target_staleness_ms'] = (result.target_deadline-result.target_timestamp).dt.total_seconds()*1000
    return result


@dataclass
class DailyQR:
    date: str
    nobs: int
    r: np.ndarray
    sum_y: float
    sum_y_squared: float


def daily_qr(date, x, y):
    a, target = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if a.shape != (len(target), 31) or not (np.isfinite(a).all() and np.isfinite(target).all()):
        raise ValueError('Daily QR needs common finite 31-column design and target')
    r = np.linalg.qr(np.column_stack([a, target]), mode='r') if len(target) else np.zeros((0, 32))
    padded = np.zeros((32, 32))
    padded[:len(r)] = r
    return DailyQR(str(date), len(target), padded, float(target.sum()), float(target@target))


def rolling_dates(dates, test_date, window=10):
    dates = list(dates)
    if dates != sorted(set(dates)) or test_date not in dates:
        raise ValueError('Need unique chronological dates and a known test date')
    position = dates.index(test_date)
    if position < window:
        raise ValueError('Insufficient past dates')
    train = dates[position-window:position]
    if not max(train) < test_date:
        raise AssertionError('Training date leakage')
    return train


def restriction_matrix(name):
    if name not in MODEL_NAMES[3:]:
        raise ValueError('Unknown restricted model')
    side = 'ask' if name.endswith('a') else 'bid'
    near, far = (('log_slope_ask_1_5', 'log_slope_ask_5_20') if side == 'ask'
                 else ('log_abs_slope_bid_1_5', 'log_abs_slope_bid_5_20'))
    lags = (1,) if name.startswith('R_H1') else range(1, 6)
    matrix = np.zeros((len(lags), 31))
    for row, lag in enumerate(lags):
        matrix[row, FEATURE_NAMES.index(f'{near}_lag{lag}')] = 1
        matrix[row, FEATURE_NAMES.index(f'{far}_lag{lag}')] = -1
    return matrix


def _scaled_fit(augmented, selected, nobs):
    qr = np.linalg.qr(augmented[:, [*selected, 31]], mode='r')
    p = len(selected)
    scales = np.linalg.norm(qr[:, :p], axis=0)/np.sqrt(nobs)
    scales[scales == 0] = 1.
    triangular = qr[:p, :p]/scales
    singular = np.linalg.svd(triangular, compute_uv=False)
    rank = int(np.sum(singular > singular[0]*max(nobs, p)*np.finfo(float).eps))
    if nobs <= p or rank != p:
        raise ValueError(f'Unestimable common rolling design: n={nobs}, rank={rank}/{p}')
    beta_scaled = solve_triangular(triangular, qr[:p, p])
    return beta_scaled/scales, beta_scaled, scales, triangular, float(singular[0]/singular[-1])


def fit_rolling_models(factors, test_date, expected_train_dates):
    """Solve all 7 models from the SAME 10 daily factors, without X'X inverse."""
    if [f.date for f in factors] != list(expected_train_dates) or not max(expected_train_dates) < test_date:
        raise ValueError('Factor window must match strictly earlier training dates')
    nobs = sum(f.nobs for f in factors)
    if nobs <= 31:
        raise ValueError('Too few common training observations')
    augmented = np.linalg.qr(np.vstack([f.r for f in factors]), mode='r')
    means = sum(f.sum_y for f in factors)/nobs
    variance = max(0., (sum(f.sum_y_squared for f in factors)-nobs*means**2)/(nobs-1))
    choices = {'M1_baseline': STATE_VARIABLES[:2], 'M2_near': [*STATE_VARIABLES[:2], *NEAR],
               'M3_near_far': STATE_VARIABLES}
    coefficients, diagnostics = {}, []
    for name, states in choices.items():
        selected = [i for i, term in enumerate(FEATURE_NAMES)
                    if i == 0 or any(term.startswith(v+'_lag') for v in states)]
        beta, scaled, scales, triangular, condition = _scaled_fit(augmented, selected, nobs)
        full = np.zeros(31)
        full[selected] = beta
        coefficients[name] = full
        diagnostics.append({'model': name, 'parameters': len(selected), 'effective_parameters': len(selected),
                            'scaled_condition_number': condition, 'restriction_max_abs': 0.})
    for name in MODEL_NAMES[3:]:
        restriction = restriction_matrix(name)
        c = restriction/scales  # full-model scaled coordinates
        v = solve_triangular(triangular.T, c.T, lower=True)
        multiplier = solve(v.T@v, c@scaled, assume_a='pos')
        restricted = (scaled-solve_triangular(triangular, v@multiplier))/scales
        error = float(np.max(np.abs(restriction@restricted)))
        if error >= 1e-10:
            raise ArithmeticError(f'Restriction precision failed: {name}, {error}')
        coefficients[name] = restricted
        diagnostics.append({'model': name, 'parameters': 31, 'effective_parameters': 31-len(restriction),
                            'scaled_condition_number': condition, 'restriction_max_abs': error})
    for row in diagnostics:
        residual = augmented@np.r_[coefficients[row['model']], -1.]
        row['train_sse'] = float(residual@residual)
    unrestricted_sse = diagnostics[2]['train_sse']
    if any(r['train_sse'] < unrestricted_sse-1e-12*max(1., unrestricted_sse) for r in diagnostics[3:]):
        raise ArithmeticError('Restricted training SSE below unrestricted SSE')
    return coefficients, {'train_nobs': nobs, 'train_target_mean': means, 'train_target_std': np.sqrt(variance),
                          'train_start_date': expected_train_dates[0], 'train_end_date': expected_train_dates[-1]}, diagnostics


def correlation(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 2:
        return np.nan
    a, b = a-a.mean(), b-b.mean()
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/norm) if norm > 0 else np.nan


def native_prediction_frame(data, x, history_keep, labels, coefficients, train, split_slice, horizon):
    """Emit by CURRENT information, never by future label availability.

    actual_return, target_* and evaluation_eligible are retrospective audit
    fields, NOT permissible Day5 signal-selection or model-input fields.
    """
    index = x.index[np.asarray(history_keep, dtype=bool)]
    output = data.loc[index,['symbol','date','session','timestamp','trade_seq']].reset_index(drop=True)
    output['split_slice'], output['target_horizon'] = split_slice, horizon
    for column in labels:
        output[column] = labels.loc[index,column].to_numpy()
    output['evaluation_eligible'] = np.isfinite(output.actual_return.to_numpy())
    for name in ('train_target_std','train_target_mean','train_start_date','train_end_date'):
        output[name] = train[name]
    prediction = x.loc[index].to_numpy()@np.column_stack([coefficients[m] for m in MODEL_NAMES])
    for j, model in enumerate(MODEL_NAMES):
        output['pred_'+model] = prediction[:,j]
    return output


def forecast_metrics(y, prediction, train_mean, ranked_target=None):
    y, prediction = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    if len(y) == 0 or not (np.isfinite(y).all() and np.isfinite(prediction).all()):
        raise ValueError('Metrics require common finite predictions/labels')
    error = y-prediction
    sse, zero_sse = float(error@error), float(y@y)
    train_mean_sse = float(np.sum((y-train_mean)**2))
    nz = y != 0
    edges = np.unique(np.quantile(prediction, np.linspace(0, 1, 6)))
    group = np.searchsorted(edges[1:-1], prediction, side='right')
    groups = np.unique(group)
    q1 = float(y[group == 0].mean()) if len(groups) else np.nan
    q5 = float(y[group == 4].mean()) if len(groups) == 5 else np.nan
    return {'nobs': len(y), 'sse': sse, 'sae': float(np.abs(error).sum()), 'zero_sse': zero_sse,
            'train_mean_sse': train_mean_sse, 'mse': sse/len(y), 'rmse': np.sqrt(sse/len(y)),
            'mae': float(np.abs(error).mean()), 'oos_r2_vs_zero': 1-sse/zero_sse if zero_sse else np.nan,
            'oos_r2_vs_train_mean': 1-sse/train_mean_sse if train_mean_sse else np.nan,
            'pearson_ic': correlation(y, prediction),
            'spearman_rank_ic': correlation(rankdata(y) if ranked_target is None else ranked_target, rankdata(prediction)),
            'nonzero_count': int(nz.sum()), 'direction_correct_count': int((np.sign(prediction[nz]) == np.sign(y[nz])).sum()),
            'nonzero_direction_accuracy': float((np.sign(prediction[nz]) == np.sign(y[nz])).mean()) if nz.any() else np.nan,
            'n_quantile_groups': len(groups), 'q1_mean_return_bps': q1*10000, 'q5_mean_return_bps': q5*10000,
            'q5_minus_q1_bps': (q5-q1)*10000}


def _ic_summary(daily, column):
    valid = daily[column].dropna()
    deviation = valid.std(ddof=1)
    return {column+'_mean': float(valid.mean()) if len(valid) else np.nan,
            column+'_ir': float(valid.mean()/deviation) if len(valid)>1 and deviation>0 else np.nan,
            column+'_positive_day_rate': float(valid.gt(0).mean()) if len(valid) else np.nan,
            column+'_valid_days': len(valid)}


def summarize_forecasts(detail):
    """Observation-pooled loss; IC first equal-weight stocks, then dates."""
    rows = []
    for universe in ('all_10', 'ex_600010'):
        panel = detail if universe == 'all_10' else detail.loc[detail.symbol.ne('SSE.STK.600010')]
        for slice_name in ('all_oos', 'validation', 'holdout'):
            sliced = panel if slice_name == 'all_oos' else panel.loc[panel.split_slice.eq(slice_name)]
            for keys, group in sliced.groupby(['clock', 'target_horizon', 'model'], sort=False):
                good = group.loc[group.nobs.gt(0)]
                n = int(good.nobs.sum())
                sse = good.sse.sum() if n else np.nan
                zero, reference = good.zero_sse.sum(), good.train_mean_sse.sum()
                daily = good.groupby('date')[['pearson_ic', 'spearman_rank_ic']].mean()
                nz = int(good.nonzero_count.sum()) if n else 0
                quintiles = good.loc[good.q5_minus_q1_bps.notna()]
                row = {**dict(zip(('clock', 'target_horizon', 'model'), keys)), 'universe': universe, 'split_slice': slice_name,
                       'n_stocks': good.symbol.nunique(), 'expected_stocks': 10 if universe == 'all_10' else 9,
                       'n_days': good.date.nunique(), 'expected_days': group.date.nunique(),
                       'valid_stock_days': len(good), 'unestimable_stock_days': len(group)-len(good), 'nobs': n,
                       'mse': sse/n if n else np.nan, 'rmse': np.sqrt(sse/n) if n else np.nan,
                       'mae': good.sae.sum()/n if n else np.nan, 'mse_stock_day_equal_weight': good.mse.mean(),
                       'oos_r2_vs_zero': 1-sse/zero if zero else np.nan,
                       'oos_r2_vs_train_mean': 1-sse/reference if reference else np.nan,
                       'nonzero_count': nz, 'nonzero_direction_accuracy': good.direction_correct_count.sum()/nz if nz else np.nan,
                       'q1_mean_return_bps': quintiles.q1_mean_return_bps.mean(), 'q5_mean_return_bps': quintiles.q5_mean_return_bps.mean(),
                       'q5_minus_q1_bps': quintiles.q5_minus_q1_bps.mean(), 'valid_quintile_stock_days': len(quintiles)}
                row.update(_ic_summary(daily, 'pearson_ic'))
                row.update(_ic_summary(daily, 'spearman_rank_ic'))
                rows.append(row)
    return pd.DataFrame(rows)


def incremental_values(detail):
    pairs = [('M2_near', 'M1_baseline'), ('M3_near_far', 'M2_near'),
             *[('M3_near_far', name) for name in MODEL_NAMES[3:]]]
    rows = []
    for universe in ('all_10', 'ex_600010'):
        panel = detail if universe == 'all_10' else detail.loc[detail.symbol.ne('SSE.STK.600010')]
        for slice_name in ('all_oos', 'validation', 'holdout'):
            sliced = panel if slice_name == 'all_oos' else panel.loc[panel.split_slice.eq(slice_name)]
            for (clock, horizon), case in sliced.groupby(['clock', 'target_horizon'], sort=False):
                for model, reference in pairs:
                    keys = ['symbol', 'date']
                    merged = case.loc[case.model.eq(model)].merge(case.loc[case.model.eq(reference)], on=keys, suffixes=('_model', '_ref'), validate='one_to_one')
                    if not merged.nobs_model.eq(merged.nobs_ref).all():
                        raise AssertionError('Models evaluated on unequal sample counts')
                    good = merged.loc[merged.nobs_model.gt(0)].copy()
                    daily = good.groupby('date').agg(sse_model=('sse_model','sum'), sse_ref=('sse_ref','sum'))
                    paired_ic = good.dropna(subset=['pearson_ic_model','pearson_ic_ref'])
                    valid_ic = paired_ic.groupby('date').agg(ic_model=('pearson_ic_model','mean'),ic_ref=('pearson_ic_ref','mean'))
                    denominator = good.sse_ref.sum()
                    rows.append({'clock': clock, 'target_horizon': horizon, 'universe': universe, 'split_slice': slice_name,
                        'model': model, 'reference_model': reference, 'comparison': model+'_vs_'+reference,
                        'nobs': int(good.nobs_model.sum()), 'n_stocks': good.symbol.nunique(), 'n_days': len(daily),
                        'delta_mse_pct': (1-good.sse_model.sum()/denominator)*100 if denominator else np.nan,
                        'pearson_ic_improvement': (valid_ic.ic_model-valid_ic.ic_ref).mean(),
                        'spearman_ic_improvement': (good.spearman_rank_ic_model-good.spearman_rank_ic_ref).groupby(good.date).mean().mean(),
                        'q5_q1_improvement_bps': (good.q5_minus_q1_bps_model-good.q5_minus_q1_bps_ref).mean(),
                        'paired_pearson_stock_days': len(paired_ic),
                        'paired_spearman_stock_days': int((good.spearman_rank_ic_model-good.spearman_rank_ic_ref).notna().sum()),
                        'paired_quintile_stock_days': int((good.q5_minus_q1_bps_model-good.q5_minus_q1_bps_ref).notna().sum()),
                        'mse_win_days': int(daily.sse_model.lt(daily.sse_ref).sum()),
                        'mse_win_day_rate': float(daily.sse_model.lt(daily.sse_ref).mean()) if len(daily) else np.nan,
                        'ic_win_days': int(valid_ic.ic_model.gt(valid_ic.ic_ref).sum()),
                        'ic_valid_comparison_days': len(valid_ic),
                        'ic_win_day_rate': float(valid_ic.ic_model.gt(valid_ic.ic_ref).mean()) if len(valid_ic) else np.nan,
                        'stock_day_mse_win_rate': float(good.sse_model.lt(good.sse_ref).mean()) if len(good) else np.nan})
    return pd.DataFrame(rows)
