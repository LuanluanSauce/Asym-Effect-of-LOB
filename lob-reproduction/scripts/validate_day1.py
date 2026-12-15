"""Persist Day 1 tests, artifact checks and historical per-day reconciliation."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'outputs/day1_audit'


def main():
    if not (AUDIT / 'frozen_baseline_manifest.json').exists():
        raise FileNotFoundError('Freeze the baseline before acceptance')
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1')
    command = [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v']
    tests = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8')
    log = tests.stdout + tests.stderr
    (AUDIT / 'unit_tests.log').write_text(log, encoding='utf-8')
    print(log, flush=True)
    count = re.search(r'Ran (\d+) tests?', log)
    if tests.returncode:
        raise RuntimeError('Unit tests failed; see unit_tests.log')
    checks = []
    table = pd.read_csv(AUDIT / 'table1_stock_characteristics.csv')
    daily = pd.read_csv(AUDIT / 'table1_stock_characteristics_by_day.csv', dtype={'date': str})
    audit = json.loads((AUDIT / 'table1_stock_characteristics_audit.json').read_text(encoding='utf-8'))
    old = pd.read_csv(ROOT / 'outputs/monthly/data_quality_by_day.csv', dtype={'date': str})
    compared = daily.merge(old, on=['symbol', 'date'], validate='one_to_one', how='outer', indicator=True)
    if not compared['_merge'].eq('both').all():
        raise AssertionError('Day 1 and frozen monthly stock/day panel differ')
    for new, historic in [('trades', 'snapshots'), ('valid_20lvl', 'valid_books'),
                          ('usable_returns_x', 'usable_returns_y'), ('zero_returns_x', 'zero_returns_y')]:
        np.testing.assert_array_equal(compared[new], compared[historic])
    checks.append({'name': 'Historical stock/day snapshots, valid books, usable and zero returns',
                   'passed': True, 'stock_days': len(compared)})
    replay = pd.read_csv(ROOT / 'outputs/resampling/replay_audit.csv', dtype={'date': str})
    replay['date'] = pd.to_datetime(replay['date'], format='%Y%m%d').dt.strftime('%Y-%m-%d')
    flows = daily.merge(replay[['symbol', 'date', 'continuous_trades', 'continuous_volume']],
                        on=['symbol', 'date'], validate='one_to_one', how='outer', indicator=True)
    assert flows['_merge'].eq('both').all()
    np.testing.assert_array_equal(flows['trades'], flows['continuous_trades'])
    np.testing.assert_array_equal(flows['volume_shares'], flows['continuous_volume'])
    checks.append({'name': 'Daily trade counts and share volume match frozen full-event replay',
                   'passed': True, 'stock_days': len(flows),
                   'total_volume_shares': int(flows['continuous_volume'].sum())})
    reference = json.loads((ROOT / 'outputs/monthly/run_summary.json').read_text(encoding='utf-8'))
    equivalence = audit['baseline_default_equivalence']
    assert equivalence['exact_all_old_columns'] and equivalence['rows'] == reference['snapshot_rows']
    assert equivalence['stock_days'] == reference['stock_days']
    checks.append({'name': 'All old columns exactly equal to pre-Day-1 function, full monthly sample',
                   'passed': True, **equivalence})
    stocks = table.loc[~table['symbol'].isin(['Mean', 'Median', 'Min', 'Max'])]
    assert stocks['symbol'].nunique() == reference['symbols']
    assert len(stocks) + 4 == len(table)
    assert table['symbol'].iloc[-4:].tolist() == ['Mean', 'Median', 'Min', 'Max']
    assert len(daily) == reference['stock_days']
    assert audit['raw_month_loaded_at_once'] is False
    checks.append({'name': 'Table 1 stock coverage, summary rows and streaming execution', 'passed': True})
    figures = pd.read_csv(ROOT / 'outputs/paper_figures/figure_manifest.csv')
    expected = {f'figure{i:02d}' for i in range(1, 9)}
    found = set()
    figure_checks = []
    for entry in figures.to_dict('records'):
        paths = {kind: ROOT / entry[kind] for kind in ['png', 'pdf', 'csv']}
        assert all(path.is_file() and path.stat().st_size > 0 for path in paths.values())
        assert hashlib.sha256(paths['csv'].read_bytes()).hexdigest() == entry['csv_sha256']
        if entry['clock'] == 'tick':
            found.add(entry['figure'].split('_')[0])
        figure_checks.append({'figure': entry['figure'], 'clock': entry['clock'],
                              'all_files_exist': True, 'csv_sha256_matches': True})
    assert expected <= found
    assert any(e['figure'] == 'figureA1_signed_volume' for e in figure_checks)
    (AUDIT / 'paper_artifact_inventory.json').write_text(
        json.dumps(figure_checks, ensure_ascii=False, indent=2), encoding='utf-8')
    checks.append({'name': 'All existing paper figure variants and plot CSV hashes',
                   'passed': True, 'variants': len(figure_checks)})
    verification = subprocess.run([sys.executable, '-B', 'scripts/audit_day1_baseline.py', '--verify'],
                                  cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8')
    print(verification.stdout, flush=True)
    if verification.returncode:
        raise RuntimeError(verification.stderr or 'Frozen artifact verification failed')
    integrity = json.loads((AUDIT / 'baseline_integrity_check.json').read_text(encoding='utf-8'))
    result = {'executed_utc': datetime.now(timezone.utc).isoformat(),
              'passed': True, 'test_command': 'python -B -m unittest discover -s tests -v',
              'unit_tests': int(count.group(1)), 'failures': 0, 'errors': 0,
              'historical_files_verified': integrity['baseline_files'], 'checks': checks,
              'notes': ['Historical Table 2-6, plots, inputs and feature caches were not rerun or overwritten.',
                        'Day 1 adds feature interfaces; control-variable VAR, alternative real regressions, diagnostics and strategy remain future work.']}
    (AUDIT / 'day1_acceptance.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
