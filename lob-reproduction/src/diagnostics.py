"""Boundary-safe numerical diagnostics; no files, external estimators or tuning.

Segmented ADF critical-value comparisons and pooled segmented Ljung-Box chi2
references are diagnostics, not calibrated panel/multiple-testing inference.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from scipy import stats

from .design_matrix import STATE_VARIABLES
from .streaming_estimation import StreamingOLS, _continuous_run_ids, system_blocks


def companion_matrix(phi: np.ndarray) -> np.ndarray:
    phi = np.asarray(phi, dtype=float)
    if phi.ndim != 3 or phi.shape[1] != phi.shape[2] or not len(phi) or not np.isfinite(phi).all():
        raise ValueError('phi must be finite (lags, states, states)')
    lags, dimension, _ = phi.shape
    matrix = np.zeros((lags * dimension, lags * dimension))
    matrix[:dimension] = np.concatenate(phi, axis=1)
    if lags > 1:
        matrix[dimension:, :-dimension] = np.eye(dimension * (lags - 1))
    return matrix


def structural_var_stability(parameters: dict[str, pd.Series], lags: int = 5) -> dict:
    """State index 1 is direction; A0[i,1] = -b_i0, i != 1."""
    if not isinstance(lags, int) or lags < 1:
        raise ValueError('lags must be positive')
    n = len(STATE_VARIABLES)
    a0 = np.eye(n)
    structural = np.zeros((lags, n, n))
    for i, equation in enumerate(STATE_VARIABLES):
        coefficients = parameters[equation]
        if coefficients.index.duplicated().any():
            raise ValueError('Duplicate coefficient terms')
        if i != 1:
            a0[i, 1] = -float(coefficients['trade_direction_lag0'])
        elif 'trade_direction_lag0' in coefficients:
            raise ValueError('Direction equation must not contain its own current target')
        for lag in range(1, lags + 1):
            for j, state in enumerate(STATE_VARIABLES):
                structural[lag - 1, i, j] = float(coefficients[f'{state}_lag{lag}'])
    if not np.isfinite(a0).all() or not np.isfinite(structural).all():
        raise ValueError('Non-finite system coefficients')
    reduced = np.stack([np.linalg.solve(a0, b) for b in structural])
    roots = np.sort(np.abs(np.linalg.eigvals(companion_matrix(reduced))))[::-1]
    naive = np.sort(np.abs(np.linalg.eigvals(companion_matrix(structural))))[::-1]
    return {'max_eigenvalue_modulus': float(roots[0]),
            'second_eigenvalue_modulus': float(roots[1]),
            'third_eigenvalue_modulus': float(roots[2]),
            'is_stable': bool(roots[0] < 1.), 'stability_margin': float(1 - roots[0]),
            'naive_without_a0_max_modulus': float(naive[0]),
            'a0_determinant': float(np.linalg.det(a0)),
            'reduced_form_solve_error': float(max(np.max(np.abs(a0 @ p - b)) for p, b in zip(reduced, structural)))}


def run_slices(runs: np.ndarray):
    runs = np.asarray(runs)
    if runs.ndim != 1:
        raise ValueError('runs must be one dimensional')
    cuts = np.r_[0, np.flatnonzero(runs[1:] != runs[:-1]) + 1, len(runs)]
    for start, end in zip(cuts[:-1], cuts[1:]):
        if end > start:
            yield int(start), int(end)


def series_runs(frame: pd.DataFrame, variable: str) -> tuple[np.ndarray, np.ndarray]:
    """Filter AFTER identifying original sequence/session gaps, not before shift."""
    values = frame[variable].to_numpy(dtype=float)
    keep = np.isfinite(values)
    if 'book_valid' in frame:
        keep &= frame['book_valid'].to_numpy(dtype=bool)
    selected = frame.loc[keep]
    return values[keep], _continuous_run_ids(selected)


def autocorrelation_moments(values, runs, max_lag=20, origin=0.) -> dict:
    """Sufficient sums for globally demeaned ACF with within-run pairs only."""
    values = np.asarray(values, dtype=float)
    if len(values) != len(runs) or not np.isfinite(values).all():
        raise ValueError('Finite values and one run identifier per value required')
    shifted = values - origin
    result = {'n': len(values), 'sum': float(shifted.sum()), 'squares': float(shifted @ shifted),
              'segments': 0, 'pairs': np.zeros(max_lag, dtype=np.int64),
              'products': np.zeros(max_lag), 'left': np.zeros(max_lag), 'right': np.zeros(max_lag)}
    for start, end in run_slices(runs):
        result['segments'] += 1
        block = shifted[start:end]
        for k in range(1, min(max_lag, len(block) - 1) + 1):
            left, right = block[:-k], block[k:]
            result['pairs'][k - 1] += len(left)
            result['products'][k - 1] += left @ right
            result['left'][k - 1] += left.sum()
            result['right'][k - 1] += right.sum()
    return result


def autocorrelation_result(moments: dict, orders=(5, 10, 20)) -> dict:
    n = moments['n']
    mean = moments['sum'] / n if n else np.nan
    centered_ss = moments['squares'] - n * mean ** 2
    cross = (moments['products'] - mean * (moments['left'] + moments['right'])
             + moments['pairs'] * mean ** 2)
    rho = cross / centered_ss if centered_ss > 0 else np.full(len(cross), np.nan)
    rho = np.where(moments['pairs'] > 0, rho, np.nan)
    output = {'nobs': n, 'segments': moments['segments'],
              'max_abs_acf': float(np.nanmax(np.abs(rho))) if np.isfinite(rho).any() else np.nan}
    for k, value in enumerate(rho, 1):
        output[f'acf_lag{k}'] = float(value)
        output[f'pairs_lag{k}'] = int(moments['pairs'][k - 1])
    beyond = rho[5:]
    output['max_abs_acf_after5'] = float(np.nanmax(np.abs(beyond))) if np.isfinite(beyond).any() else np.nan
    output['after5_exceeds_0_01'] = bool(np.isfinite(beyond).any() and np.nanmax(np.abs(beyond)) >= .01)
    for m in orders:
        valid = n > m and m <= len(rho) and np.isfinite(rho[:m]).all()
        q = float(n * (n + 2) * np.sum(rho[:m] ** 2 / (n - np.arange(1, m + 1)))) if valid else np.nan
        output[f'ljung_box_q{m}'] = q
        output[f'ljung_box_p{m}'] = float(stats.chi2.sf(q, m)) if valid else np.nan
    return output


@dataclass
class ACFAccumulator:
    max_lag: int = 20
    origin: float | None = None
    moments: dict | None = None

    def update(self, values, runs):
        if not len(values):
            return
        if self.origin is None:
            self.origin = float(values[0])
        update = autocorrelation_moments(values, runs, self.max_lag, self.origin)
        if self.moments is None:
            self.moments = update
        else:
            for key in self.moments:
                self.moments[key] += update[key]

    def result(self, orders=(5, 10, 20)):
        if self.moments is None:
            raise ValueError('No usable observations')
        return autocorrelation_result(self.moments, orders)


def adf_design(values, runs, p=5) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not isinstance(p, int) or p < 0:
        raise ValueError('p must be a nonnegative integer')
    values = np.asarray(values, dtype=float)
    if len(values) != len(runs) or not np.isfinite(values).all():
        raise ValueError('ADF requires finite values and matching runs')
    features, targets = [], []
    for start, end in run_slices(runs):
        y = values[start:end]
        if len(y) <= p + 1:
            continue
        diff = np.diff(y)
        features.append(np.column_stack([y[p:-1]] + [diff[p-j:-j] for j in range(1, p + 1)]))
        targets.append(diff[p:])
    names = ['level_lag1'] + [f'difference_lag{j}' for j in range(1, p + 1)]
    if not features:
        return pd.DataFrame(columns=names, dtype=float), pd.DataFrame(columns=['difference'], dtype=float)
    return pd.DataFrame(np.concatenate(features), columns=names), pd.DataFrame({'difference': np.concatenate(targets)})


@dataclass
class ADFAccumulator:
    p: int = 5
    model: StreamingOLS = field(default_factory=lambda: StreamingOLS(0))
    acf: ACFAccumulator = field(default_factory=lambda: ACFAccumulator(5))

    def update(self, values, runs):
        self.acf.update(values, runs)
        x, y = adf_design(values, runs, self.p)
        self.model.update_ols(x, y)

    def result(self):
        output = {'augmentation_lags': self.p, 'nobs': self.model.nobs,
                  'reference_only_segmented_adf': True}
        acf = self.acf.result(orders=())
        output.update({'level_observations': acf['nobs'], 'segments': acf['segments'],
                       'acf_lag1': acf['acf_lag1'], 'acf_lag5': acf['acf_lag5']})
        try:
            self.model.solve()
        except ValueError as error:
            return {**output, 'status': 'not_estimable', 'reason': str(error)}
        columns = len(self.model.names)
        # The trailing block of augmented QR gives SSE without subtracting
        # nearly equal large sums. ADF uses classical OLS SE, not HAC SE.
        sse = float(np.sum(self.model.r[columns:, columns] ** 2))
        sigma2 = sse / (self.model.nobs - columns)
        se = float(np.sqrt(max(0., sigma2 * self.model.bread_scaled[1, 1])) / self.model.scales[1])
        gamma = float(self.model.beta[1, 0])
        t = gamma / se if se > 0 else np.nan
        return {**output, 'status': 'ok', 'gamma_hat': gamma, 'gamma_standard_error': se,
                'adf_t_stat': t, 'reject_unit_root_1pct_reference': bool(t < -3.43),
                'reject_unit_root_5pct_reference': bool(t < -2.86),
                'reject_unit_root_10pct_reference': bool(t < -2.57),
                'critical_1pct': -3.43, 'critical_5pct': -2.86, 'critical_10pct': -2.57}


def split_dates(dates) -> tuple[tuple[str, ...], tuple[str, ...]]:
    ordered = tuple(sorted(set(map(str, dates))))
    if len(ordered) < 2:
        raise ValueError('At least two dates required')
    midpoint = len(ordered) // 2
    return ordered[:midpoint], ordered[midpoint:]


def split_depth_days(quality: pd.DataFrame, symbol: str):
    stock = quality.loc[quality.symbol.eq(symbol)].copy()
    if stock.empty or stock.date.duplicated().any():
        raise ValueError('Unique nonempty stock/day quality rows required')
    missing = tuple(sorted(stock.loc[stock.invalid_books.gt(0), 'date'].astype(str)))
    complete = tuple(sorted(stock.loc[stock.invalid_books.eq(0), 'date'].astype(str)))
    if len(missing) + len(complete) != len(stock):
        raise ValueError('Invalid book counts must be nonnegative')
    return missing, complete


def safe_system_blocks(frame, lags=5):
    """Add explicit original-sequence-gap protection without modifying old code."""
    grouped = frame.groupby(['symbol', 'date', 'session'], sort=False)
    continuous = np.ones(len(frame), dtype=bool)
    for k in range(1, lags + 1):
        continuous &= frame['trade_seq'].sub(grouped['trade_seq'].shift(k)).eq(k).to_numpy()
        continuous &= grouped['book_valid'].shift(k).eq(True).to_numpy()
    for kind, x, y, _ in system_blocks(frame, lags):
        keep = continuous[frame.index.get_indexer(x.index)]
        x, y = x.loc[keep], y.loc[keep]
        yield kind, x, y, _continuous_run_ids(frame.loc[x.index])
