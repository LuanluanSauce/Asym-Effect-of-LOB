"""Bounded, return-only robustness fits; historical default interfaces unchanged."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from .data_processing import assign_trading_sessions
from .design_matrix import STATE_VARIABLES
from .hypothesis_tests import effect_table, summarize_effects, summarize_hypothesis_tests, test_hypotheses
from .paper_tables import export_paper_tables
from .streaming_estimation import StreamingOLS, _continuous_run_ids
from .variables import SLOPE_VARIABLES, compute_variables, validate_slope_levels

SESSIONS = [{'name': 'morning', 'start': '09:30:00', 'end': '11:30:00'},
            {'name': 'afternoon', 'start': '13:00:00', 'end': '14:57:00'}]
SLOPE_LABELS = dict(zip(SLOPE_VARIABLES, ('ask_low', 'ask_high', 'bid_low', 'bid_high')))


@dataclass(frozen=True)
class RobustnessSpec:
    spec_name: str
    clock: str = 'tick'
    lags: int = 5
    hac_bandwidth: int = 5
    low_levels: tuple[int, int] = (1, 5)
    high_levels: tuple[int, int] = (5, 20)
    extra_controls: tuple[str, ...] = ()
    dates: tuple[str, ...] | None = None
    symbols: tuple[str, ...] | None = None

    def __post_init__(self):
        if not isinstance(self.lags, int) or self.lags < 2:
            raise ValueError('At least two lags required for H3')
        if not isinstance(self.hac_bandwidth, int) or self.hac_bandwidth < 0:
            raise ValueError('HAC bandwidth must be nonnegative integer')
        validate_slope_levels(self.low_levels, 'low_levels')
        validate_slope_levels(self.high_levels, 'high_levels')
        if len(set(self.extra_controls)) != len(self.extra_controls) or set(self.extra_controls) & set(STATE_VARIABLES):
            raise ValueError('Controls must be unique and additional to six states')

    @property
    def parameters(self):
        return 2 + (6 + len(self.extra_controls)) * self.lags


def return_design(data: pd.DataFrame, lags=5, extra_controls=()):
    """Same default column order as Eq.5a; extra controls have past lags only.

    Current validity plus complete consecutive history are required. Invalid
    rows are never removed before shifting, including missing control rows.
    """
    if not isinstance(lags, int) or lags < 1:
        raise ValueError('lags must be positive integer')
    if len(set(extra_controls)) != len(extra_controls) or set(extra_controls) & set(STATE_VARIABLES):
        raise ValueError('Controls must be unique and additional')
    groups = ['symbol', 'date', 'session']
    required = groups + ['trade_seq', 'book_valid', *STATE_VARIABLES, *extra_controls]
    missing = set(required) - set(data)
    if missing:
        raise ValueError(f'Missing robustness input columns: {sorted(missing)}')
    if not data.index.is_unique:
        raise ValueError('Input row index must be unique')
    grouped = data.groupby(groups, sort=False)
    if not grouped.trade_seq.diff().dropna().gt(0).all():
        raise ValueError('trade_seq must increase in original session order')
    features = {f'{v}_lag{k}': grouped[v].shift(k)
                for v in STATE_VARIABLES for k in range(1, lags+1)}
    x = pd.DataFrame(features, index=data.index)
    x.insert(lags, 'trade_direction_lag0', data['trade_direction'])
    for variable in extra_controls:
        for k in range(1, lags+1):
            x[f'{variable}_lag{k}'] = grouped[variable].shift(k)
    valid = (data.book_valid.to_numpy(dtype=bool)
             & np.isfinite(data[[*STATE_VARIABLES, *extra_controls]].to_numpy(dtype=float)).all(axis=1))
    keep = valid.copy()
    valid_series = pd.Series(valid, index=data.index).groupby([data[c] for c in groups], sort=False)
    for k in range(1, lags+1):
        keep &= valid_series.shift(k).eq(True).to_numpy()
        keep &= data.trade_seq.sub(grouped.trade_seq.shift(k)).eq(k).to_numpy()
    keep &= np.isfinite(x.to_numpy(dtype=float)).all(axis=1)
    x = x.loc[keep]
    y = data.loc[keep, ['return']]
    return x, y, _continuous_run_ids(data.loc[keep])


def validate_stock_tables(effects, tests):
    symbols = set(effects.symbol)
    if not symbols or set(tests.symbol) != symbols or effects.duplicated(['symbol', 'slope']).any():
        raise ValueError('Effect and test panels must have matching unique stocks')
    if tests.duplicated(['symbol', 'hypothesis', 'side', 'slope']).any():
        raise ValueError('Duplicate hypothesis rows')
    if len(effects) != len(symbols)*4 or len(tests) != len(symbols)*8:
        raise ValueError('Incomplete stock/effect or stock/hypothesis panels')
    for _, group in tests.groupby(['hypothesis', 'side', 'slope']):
        if set(group.symbol) != symbols or not np.isfinite(group.p_value).all():
            raise ValueError('Every test must cover the actual stock count with finite p values')
    return len(symbols)


def master_row(spec, effects, tests, diagnostics, n_days, **extra):
    n = validate_stock_tables(effects, tests)
    row = {'spec_name': spec.spec_name, 'clock': spec.clock, 'n_stocks': n, 'n_days': n_days,
           'lags': spec.lags, 'hac_bandwidth': spec.hac_bandwidth,
           'low_levels': json.dumps(spec.low_levels), 'high_levels': json.dumps(spec.high_levels),
           'extra_controls': json.dumps(spec.extra_controls), 'total_nobs': int(diagnostics.nobs.sum()),
           'all_full_rank': bool(diagnostics['rank'].eq(diagnostics.parameters).all()),
           'max_condition_number': float(diagnostics.scaled_condition_number.max()), **extra}
    for variable, label in SLOPE_LABELS.items():
        group = effects.loc[effects.slope.eq(variable)]
        for effect in ('immediate', 'cumulative'):
            values = group[effect+'_effect']*10000
            row[f'{label}_{effect}_mean_bps'] = float(values.mean())
            row[f'{label}_{effect}_median_bps'] = float(values.median())
    for hypothesis in ('H1', 'H2'):
        for side in ('ask', 'bid'):
            group = tests.loc[tests.hypothesis.eq(hypothesis) & tests.side.eq(side)]
            key = f'{hypothesis.lower()}_{side}'
            row[key+'_rej_rate'] = float(group.p_value.lt(.05).mean())
            row[key+'_bonf_p'] = float(min(1., n*group.p_value.min()))
            if hypothesis == 'H2':
                row[key+'_mean_f'] = float(group.f_statistic.mean())
    for side in ('ask', 'bid'):
        for level in ('low', 'high'):
            group = tests.loc[tests.hypothesis.eq('H3') & tests.side.eq(side) & tests.slope.eq(level)]
            row[f'h3_{side}_{level}_rej_rate'] = float(group.p_value.lt(.05).mean())
    return row


def save_tables(directory, effects, tests, diagnostics):
    validate_stock_tables(effects, tests)
    (directory/'coefficients').mkdir(parents=True, exist_ok=True)
    (directory/'hypothesis_tests').mkdir(parents=True, exist_ok=True)
    effects.to_csv(directory/'coefficients/slope_effects.csv', index=False)
    summarize_effects(effects).to_csv(directory/'coefficients/slope_effects_summary.csv', index=False)
    tests.to_csv(directory/'hypothesis_tests/h1_h3.csv', index=False)
    summarize_hypothesis_tests(tests).to_csv(directory/'hypothesis_tests/h1_h3_summary.csv', index=False)
    diagnostics.to_csv(directory/'coefficients/model_diagnostics.csv', index=False)
    export_paper_tables(effects, tests, directory/'tables')


def estimate_return_spec(source_factory, directory: Path, spec: RobustnessSpec, *, raw_input=False):
    """Two passes over a restartable stock/day source; optional raw preparation.

    For raw_input=False the caller supplies already-computed features matching
    spec.low/high_levels. No full-depth recomputation is inferred from names.
    The executable runner verifies cache endpoint metadata before this call.
    """
    started = time.perf_counter()
    models, counts, date_set = {}, {}, set()
    max_chunk = 0

    def blocks():
        seen = set()
        for symbol, date, data in source_factory():
            symbol, date = str(symbol), str(pd.Timestamp(str(date)).date())
            if spec.symbols is not None and symbol not in spec.symbols:
                continue
            if spec.dates is not None and date not in spec.dates:
                continue
            if (symbol, date) in seen:
                raise ValueError('Duplicate stock/day in source')
            seen.add((symbol, date))
            if raw_input:
                data = compute_variables(assign_trading_sessions(data, SESSIONS),
                                         low_levels=spec.low_levels, high_levels=spec.high_levels)
            x, y, runs = return_design(data, spec.lags, spec.extra_controls)
            yield symbol, date, len(data), x, y, runs

    for number, (symbol, date, raw_rows, x, y, _) in enumerate(blocks(), 1):
        max_chunk = max(max_chunk, raw_rows)
        date_set.add(date)
        counts[symbol] = counts.get(symbol, 0) + 1
        models.setdefault(symbol, StreamingOLS(spec.hac_bandwidth)).update_ols(x, y)
        if number % 40 == 0:
            print(f'{spec.spec_name} OLS {number} stock/days', flush=True)
    if not models:
        raise ValueError('No stock/day matches requested whitelists')
    for model in models.values():
        model.solve()
        if len(model.names) != spec.parameters:
            raise AssertionError('Unexpected return-equation parameter count')
    for number, (symbol, _, _, x, y, runs) in enumerate(blocks(), 1):
        models[symbol].update_hac(x, y, runs)
        if number % 40 == 0:
            print(f'{spec.spec_name} HAC {number} stock/days', flush=True)
    effects, tests, diagnostics = [], [], []
    directory.mkdir(parents=True, exist_ok=True)
    coefficient_dir = directory/'coefficients'
    coefficient_dir.mkdir(exist_ok=True)
    for symbol, model in sorted(models.items()):
        result = model.results(symbol)['return']
        result.coefficient_table().to_csv(coefficient_dir/f'{symbol}_return.csv', index_label='term')
        result.covariance.to_csv(coefficient_dir/f'{symbol}_return_covariance.csv')
        effects.append(effect_table(result, spec.lags))
        tests.append(test_hypotheses(result, spec.lags))
        diagnostics.append({'symbol': symbol, 'equation': 'return', 'nobs': result.nobs,
                            'parameters': len(model.names), 'rank': model.rank,
                            'scaled_condition_number': model.condition_number,
                            'r_squared': result.r_squared, 'hac_bandwidth': spec.hac_bandwidth,
                            'stock_days': counts[symbol]})
    effects, tests, diagnostics = pd.concat(effects, ignore_index=True), pd.concat(tests, ignore_index=True), pd.DataFrame(diagnostics)
    save_tables(directory, effects, tests, diagnostics)
    row = master_row(spec, effects, tests, diagnostics, len(date_set),
                     source='new_return_only_fit', elapsed_seconds=time.perf_counter()-started)
    metadata = {**asdict(spec), 'parameters': spec.parameters, 'stock_days': sum(counts.values()),
                'dates_used': sorted(date_set), 'max_chunk_rows': max_chunk,
                'estimation': 'return equation only; two-pass TSQR OLS and segmented Bartlett HAC',
                'control_timing': 'post-trade best quotes; amount CNY; duration ms' if spec.extra_controls else 'none',
                'appendix_scope': 'Lagged-controls return-equation sensitivity; not a full expanded-state VAR and not pre-trade spread equivalence' if spec.extra_controls else 'configured return-equation robustness',
                'raw_month_loaded_at_once': False, 'summary': row}
    (directory/'run_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    return row
