"""Independent numerical references and boundary tests for Day 2 diagnostics."""
import unittest
import contextlib
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy import stats
from scripts import audit_day1_baseline as baseline_audit

from src.design_matrix import STATE_VARIABLES
from src.diagnostics import (ACFAccumulator, ADFAccumulator, adf_design, companion_matrix,
                             safe_system_blocks, series_runs, split_dates, split_depth_days,
                             structural_var_stability)


def structural_coefficients(phi, b0):
    n = len(STATE_VARIABLES)
    a0 = np.eye(n)
    for i in range(n):
        if i != 1:
            a0[i, 1] = -b0[i]
    b = np.array([a0 @ p for p in phi])
    results = {}
    for i, state in enumerate(STATE_VARIABLES):
        terms = {'const': 0.}
        if i != 1:
            terms['trade_direction_lag0'] = b0[i]
        for k, matrix in enumerate(b, 1):
            terms.update({f'{v}_lag{k}': matrix[i, j] for j, v in enumerate(STATE_VARIABLES)})
        results[state] = pd.Series(terms)
    return results


class Day2DiagnosticsTests(unittest.TestCase):
    def test_structural_conversion_recovers_known_roots_and_naive_differs(self):
        phi = np.diag([.4, .5, .2, .3, .1, .25])
        phi[0, 1], phi[1, 0] = .2, .3
        params = structural_coefficients([phi], [.8, 0, .3, -.2, .1, .4])
        result = structural_var_stability(params, 1)
        roots = np.sort(np.abs(np.linalg.eigvals(phi)))[::-1]
        self.assertAlmostEqual(result['max_eigenvalue_modulus'], roots[0], places=14)
        self.assertAlmostEqual(result['second_eigenvalue_modulus'], roots[1], places=14)
        self.assertGreater(abs(result['max_eigenvalue_modulus'] - result['naive_without_a0_max_modulus']), .1)
        self.assertTrue(result['is_stable'])
        self.assertLess(result['reduced_form_solve_error'], 1e-14)

    def test_explosive_system_and_multilag_companion(self):
        phi = np.eye(6) * .2
        phi[0, 0] = 1.2
        result = structural_var_stability(structural_coefficients([phi], [.4, 0, .2, 0, 0, 0]), 1)
        self.assertFalse(result['is_stable'])
        self.assertLess(result['stability_margin'], 0)
        matrices = np.array([np.eye(6)*.5, np.eye(6)*.1])
        matrix = companion_matrix(matrices)
        np.testing.assert_array_equal(matrix[:6, :6], matrices[0])
        np.testing.assert_array_equal(matrix[6:, :6], np.eye(6))
        expected = max(abs(np.roots([1, -.5, -.1])))
        out = structural_var_stability(structural_coefficients(matrices, [.8, 0, .1, .2, 0, -.3]), 2)
        self.assertAlmostEqual(out['max_eigenvalue_modulus'], expected, places=13)

    def test_direction_equation_rejects_current_target(self):
        params = structural_coefficients([np.eye(6)*.3], [0]*6)
        params['trade_direction']['trade_direction_lag0'] = 1
        with self.assertRaises(ValueError):
            structural_var_stability(params, 1)

    def test_adf_stationary_and_random_walk(self):
        rng = np.random.default_rng(68)
        stationary = np.zeros(12000)
        noise = rng.normal(size=len(stationary))
        for i in range(1, len(stationary)):
            stationary[i] = .5 * stationary[i-1] + noise[i]
        walk = np.cumsum(np.random.default_rng(23).normal(size=12000))
        stable, unit = ADFAccumulator(), ADFAccumulator()
        stable.update(stationary, np.zeros(len(stationary)))
        unit.update(walk, np.zeros(len(walk)))
        a, b = stable.result(), unit.result()
        self.assertLess(a['adf_t_stat'], -3.43)
        self.assertGreater(b['adf_t_stat'], -2.86)
        self.assertAlmostEqual(a['gamma_hat'], -.5, delta=.05)
        self.assertGreater(a['acf_lag1'], .45)
        self.assertGreater(b['acf_lag1'], .99)

    def test_adf_design_never_differences_across_segments(self):
        values = np.r_[np.arange(8.), 10000 + np.arange(7.)]
        runs = np.r_[np.zeros(8), np.ones(7)]
        x, y = adf_design(values, runs, 2)
        self.assertEqual(len(y), (8-3)+(7-3))
        np.testing.assert_array_equal(y.to_numpy(), np.ones((9, 1)))
        np.testing.assert_array_equal(x['difference_lag1'], np.ones(9))
        np.testing.assert_array_equal(x['level_lag1'], [2, 3, 4, 5, 6, 10002, 10003, 10004, 10005])

    def test_adf_streaming_matches_direct_ols_and_classical_se(self):
        rng = np.random.default_rng(32)
        parts = [rng.normal(size=140), rng.normal(size=190)]
        model = ADFAccumulator(p=3)
        xx, yy = [], []
        for part in parts:
            runs = np.r_[np.zeros(70), np.ones(len(part)-70)]
            model.update(part, runs)
            x, y = adf_design(part, runs, 3)
            xx.append(x)
            yy.append(y)
        x = np.column_stack([np.ones(sum(map(len, xx))), pd.concat(xx)])
        y = pd.concat(yy).to_numpy().ravel()
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        residual = y - x @ beta
        covariance = np.linalg.inv(x.T @ x) * (residual @ residual) / (len(y)-x.shape[1])
        result = model.result()
        self.assertAlmostEqual(result['gamma_hat'], beta[1], places=12)
        self.assertAlmostEqual(result['adf_t_stat'], beta[1]/np.sqrt(covariance[1, 1]), places=11)

    def test_acf_ljung_box_exactly_matches_segmented_batch_reference(self):
        values = np.random.default_rng(17).normal(size=900) - 12
        values[213:217] = np.nan
        frame = pd.DataFrame({'return': values, 'symbol': 'X', 'date': '2026-08-17',
                              'session': ['morning']*450+['afternoon']*450,
                              'trade_seq': np.arange(1, 901), 'book_valid': True})
        frame.loc[600:602, 'book_valid'] = False
        accumulator = ACFAccumulator()
        all_segments = []
        for chunk in [frame.iloc[:450], frame.iloc[450:]]:
            v, runs = series_runs(chunk, 'return')
            accumulator.update(v, runs)
            for r in np.unique(runs):
                all_segments.append(v[runs == r])
        all_values = np.concatenate(all_segments)
        mu = all_values.mean()
        denominator = np.sum((all_values-mu)**2)
        rho = np.array([sum((v[k:]-mu) @ (v[:-k]-mu) for v in all_segments if len(v)>k)/denominator
                        for k in range(1, 21)])
        result = accumulator.result()
        np.testing.assert_allclose([result[f'acf_lag{k}'] for k in range(1, 21)], rho, rtol=1e-11, atol=1e-13)
        self.assertEqual(result['pairs_lag1'], sum(len(v)-1 for v in all_segments))
        for m in (5, 10, 20):
            n = len(all_values)
            q = n*(n+2)*np.sum(rho[:m]**2/(n-np.arange(1, m+1)))
            self.assertAlmostEqual(result[f'ljung_box_q{m}'], q, places=10)
            self.assertAlmostEqual(result[f'ljung_box_p{m}'], stats.chi2.sf(q, m), places=11)

    def test_white_noise_and_strong_ar_residuals(self):
        rng = np.random.default_rng(12)
        white = rng.normal(size=10000)
        ar = np.zeros_like(white)
        for i in range(1, len(ar)):
            ar[i] = .8 * ar[i-1] + white[i]
        a, b = ACFAccumulator(), ACFAccumulator()
        runs = np.r_[np.zeros(5000), np.ones(5000)]
        a.update(white, runs)
        b.update(ar, runs)
        self.assertLess(a.result()['max_abs_acf'], .04)
        self.assertGreater(b.result()['acf_lag1'], .75)
        self.assertLess(b.result()['ljung_box_p20'], 1e-10)

    def test_date_and_depth_groups_are_disjoint_and_exhaustive(self):
        dates = pd.date_range('2026-08-17', periods=22, freq='B').strftime('%Y-%m-%d').tolist()
        a, b = split_dates(dates[::-1] + dates[:2])
        self.assertEqual(len(a), 11)
        self.assertEqual(len(b), 11)
        self.assertFalse(set(a) & set(b))
        self.assertEqual(set(a) | set(b), set(dates))
        quality = pd.DataFrame({'symbol': 'SSE.STK.600010', 'date': dates, 'invalid_books': [1]*6+[0]*16})
        missing, complete = split_depth_days(quality, 'SSE.STK.600010')
        self.assertEqual((len(missing), len(complete)), (6, 16))
        self.assertFalse(set(missing) & set(complete))
        self.assertEqual(set(missing) | set(complete), set(dates))

    def test_gap_and_session_masks_do_not_bridge_lags(self):
        rng = np.random.default_rng(4)
        n = 45
        frame = pd.DataFrame({'symbol': 'X', 'date': '2026-08-17', 'session': ['a']*25+['b']*20,
                              'trade_seq': np.r_[np.arange(1, 21), np.arange(22, 47)],
                              'return': rng.normal(size=n), 'trade_direction': rng.choice([-1, 1], n),
                              'book_valid': True})
        for state in STATE_VARIABLES[2:]:
            frame[state] = rng.normal(size=n)
        frame.loc[12, 'book_valid'] = False  # even if stale numeric features remain
        for _, x, _, _ in safe_system_blocks(frame):
            self.assertFalse(set(range(12, 18)) & set(x.index))
            self.assertFalse(set(range(20, 25)) & set(x.index))
            self.assertFalse(set(range(25, 30)) & set(x.index))

    def test_later_day_verification_preserves_day1_and_never_exempts_old_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            day1, day2 = root/'outputs/day1_audit', root/'outputs/day2_diagnostics'
            day1.mkdir(parents=True)
            day2.mkdir()
            sentinel = day1/'baseline_integrity_check.json'
            sentinel.write_text('frozen Day 1 result', encoding='utf-8')
            # An already-frozen file inside the allowed directory must STILL
            # be checked; the allowlist applies solely to new files.
            old = day2/'already_frozen.txt'
            old.write_text('old content', encoding='utf-8')
            baseline = day1/'frozen_baseline_manifest.json'
            with patch.multiple(baseline_audit, ROOT=root, AUDIT=day1, BASELINE=baseline):
                baseline.write_text(json.dumps({'protected_artifacts': [baseline_audit.fingerprint(old)]}))
                args = ['audit', '--verify', '--verification-output', 'outputs/day2_diagnostics/check.json',
                        '--allow-new-directory', 'outputs/day2_diagnostics']
                (day2/'new.csv').write_text('new diagnostic')
                with patch('sys.argv', args), contextlib.redirect_stdout(io.StringIO()):
                    baseline_audit.main()
                self.assertTrue(json.loads((day2/'check.json').read_text())['passed'])
                self.assertEqual(sentinel.read_text(encoding='utf-8'), 'frozen Day 1 result')
                old.write_text('modified old content', encoding='utf-8')
                with patch('sys.argv', args), contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                    baseline_audit.main()
                result = json.loads((day2/'check.json').read_text())
                self.assertFalse(result['passed'])
                self.assertEqual(result['changed'], ['outputs/day2_diagnostics/already_frozen.txt'])


if __name__ == '__main__':
    unittest.main()
