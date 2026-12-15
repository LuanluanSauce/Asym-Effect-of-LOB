"""Bounded robustness designs, HAC separation, actual-N inference and depth splits."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.design_matrix import STATE_VARIABLES
from src.robustness import RobustnessSpec, estimate_return_spec, master_row, return_design, save_tables
from src.streaming_estimation import StreamingOLS, system_blocks
from src.synthetic import generate_synthetic_snapshots


def feature_day(n=180, seed=51, date='2026-08-17'):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({state: rng.normal(size=n) for state in STATE_VARIABLES})
    data['trade_direction'] = rng.choice([-1, 1], n)
    data['symbol'], data['date'] = 'X', date
    data['session'] = ['morning']*(n//2)+['afternoon']*(n-n//2)
    data['timestamp'] = pd.date_range(date+' 09:30:00', periods=n, freq='ms')
    data['trade_seq'] = np.arange(1,n+1)
    data['book_valid'] = True
    data['bid_ask_spread'] = rng.uniform(.01,.04,n)
    data['trade_amount'] = rng.uniform(100.,100000.,n)
    data['duration_ms'] = rng.uniform(0.,10.,n)
    data.loc[[0,n//2],['return','duration_ms']] = np.nan
    return data


class Day3RobustnessTests(unittest.TestCase):
    def test_default_design_matches_existing_system_exactly(self):
        frame = feature_day()
        frame.loc[40,['return',*STATE_VARIABLES[2:]]] = np.nan
        frame.loc[40,'book_valid'] = False
        x,y,runs = return_design(frame)
        _,old_x,old_y,old_runs = next(system_blocks(frame))
        pd.testing.assert_frame_equal(x,old_x,check_exact=True)
        pd.testing.assert_frame_equal(y,old_y[['return']],check_exact=True)
        np.testing.assert_array_equal(runs,old_runs)

    def test_bandwidth_changes_covariance_not_point_estimates(self):
        frame = feature_day(n=600)
        x,y,runs = return_design(frame)
        results=[]
        for b in (5,10,20):
            model=StreamingOLS(b)
            model.update_ols(x,y)
            model.solve()
            model.update_hac(x,y,runs)
            results.append(model.results('X')['return'])
        for result in results[1:]:
            np.testing.assert_allclose(result.params,results[0].params,atol=1e-12,rtol=0)
            np.testing.assert_array_equal(result.params,results[0].params)
            self.assertFalse(np.allclose(result.covariance,results[0].covariance,atol=1e-12,rtol=1e-12))
        # Independent direct Bartlett sums verify the new bandwidths rather
        # than merely checking they are numerically different.
        a=np.column_stack([np.ones(len(x)),x.to_numpy()])
        scores=a*(y.to_numpy().ravel()-a@results[0].params.to_numpy())[:,None]
        inverse=np.linalg.inv(a.T@a)
        for b,result in zip((5,10,20),results):
            meat=scores.T@scores
            for k in range(1,b+1):
                keep=runs[k:]==runs[:-k]
                cross=scores[k:][keep].T@scores[:-k][keep]
                meat+=(1-k/(b+1))*(cross+cross.T)
            expected=inverse@meat@inverse*len(x)/(len(x)-a.shape[1])
            np.testing.assert_allclose(result.covariance,expected,rtol=1e-10,atol=1e-12)

    def test_three_and_eight_lags_have_exact_parameter_counts_and_boundaries(self):
        frame=pd.concat([feature_day(date='2026-08-17'),feature_day(seed=52,date='2026-08-18')],ignore_index=True)
        for lags,count in [(3,20),(8,50)]:
            x,_,_=return_design(frame,lags)
            self.assertEqual(x.shape[1]+1,count)
            for index in x.index:
                keys=frame.iloc[index-lags:index+1][['symbol','date','session']]
                self.assertEqual(len(keys.drop_duplicates()),1)
            self.assertEqual(RobustnessSpec('s',lags=lags).parameters,count)

    def test_extra_controls_47_parameters_keep_nan_and_sequence_holes(self):
        frame=feature_day(n=240)
        frame.loc[35,'trade_amount']=np.nan
        frame.loc[65,'book_valid']=False  # stale finite variables must not bridge
        frame=frame.drop(index=85)  # absent source row, not just NaN
        x,_,_=return_design(frame,5,('bid_ask_spread','trade_amount','duration_ms'))
        self.assertEqual(x.shape[1]+1,47)
        self.assertFalse(set(range(35,41))&set(x.index))
        self.assertFalse(set(range(65,71))&set(x.index))
        self.assertFalse(set(range(86,91))&set(x.index))
        self.assertFalse(set(range(120,126))&set(x.index))
        self.assertNotIn('bid_ask_spread_lag0',x)
        for index in x.index:
            self.assertEqual(x.loc[index,'trade_amount_lag1'],frame.loc[index-1,'trade_amount'])

    def test_actual_nine_stock_bonferroni_and_tables(self):
        effects,tests=[] ,[]
        for i in range(9):
            symbol=f'X{i}'
            for slope in STATE_VARIABLES[2:]:
                effects.append({'symbol':symbol,'slope':slope,'immediate_effect':.01,
                    'immediate_std_error':.001,'immediate_p_value':.001+i*.0001,
                    'cumulative_effect':.002,'cumulative_std_error':.001,
                    'cumulative_p_value':.02,'immediate_minus_cumulative':.008})
            for side in ('ask','bid'):
                for hypothesis,slope,df in [('H1','low_vs_high',1),('H2','low_vs_high',5),
                                           ('H3','low',1),('H3','high',1)]:
                    tests.append({'symbol':symbol,'hypothesis':hypothesis,'side':side,'slope':slope,
                        'p_value':.001+i*.0001,'statistic':10.,'f_statistic':10./df,
                        'restriction_estimate':np.nan if hypothesis=='H2' else .01})
        effects,tests=pd.DataFrame(effects),pd.DataFrame(tests)
        diagnostics=pd.DataFrame({'symbol':[f'X{i}' for i in range(9)],'nobs':1000,
                                  'rank':32,'parameters':32,'scaled_condition_number':10.})
        row=master_row(RobustnessSpec('ex_600010_tick'),effects,tests,diagnostics,22)
        self.assertEqual(row['n_stocks'],9)
        self.assertAlmostEqual(row['h2_ask_bonf_p'],.009)
        self.assertNotEqual(row['h2_ask_bonf_p'],.01)
        with tempfile.TemporaryDirectory() as temp:
            save_tables(Path(temp),effects,tests,diagnostics)
            h2=pd.read_csv(Path(temp)/'tables/table4_h2.csv')
            self.assertTrue(h2.stocks.eq(9).all())
            np.testing.assert_allclose(h2.bonferroni_min_p,.009)

    def test_alternative_depth_end_to_end_streaming_full_rank(self):
        raw=generate_synthetic_snapshots(n_trades=160,symbols=('X',),dates=('2026-08-17','2026-08-18'))
        raw['timestamp']+=pd.Timedelta(minutes=30)
        def source():
            for (symbol,date),group in raw.groupby(['symbol','date'],sort=False):
                yield symbol,date,group.copy()
        with tempfile.TemporaryDirectory() as temp:
            for low,high in [((1,2),(2,20)),((2,5),(5,20))]:
                name=f'levels_{low[0]}_{low[1]}'
                spec=RobustnessSpec(name,low_levels=low,high_levels=high)
                row=estimate_return_spec(source,Path(temp)/name,spec,raw_input=True)
                self.assertTrue(row['all_full_rank'])
                tests=pd.read_csv(Path(temp)/name/'hypothesis_tests/h1_h3.csv')
                self.assertEqual(len(tests),8)
                self.assertTrue(np.isfinite(tests.p_value).all())
                self.assertEqual(row['n_days'],2)

    def test_date_stock_whitelists_are_applied_before_fit(self):
        def source():
            for symbol in ('X','Y'):
                for date in ('2026-08-17','2026-08-18'):
                    data=feature_day(date=date)
                    data['symbol']=symbol
                    yield symbol,date,data
        with tempfile.TemporaryDirectory() as temp:
            spec=RobustnessSpec('whitelist',symbols=('Y',),dates=('2026-08-18',))
            row=estimate_return_spec(source,Path(temp),spec)
            self.assertEqual((row['n_stocks'],row['n_days']),(1,1))
            effects=pd.read_csv(Path(temp)/'coefficients/slope_effects.csv')
            self.assertEqual(set(effects.symbol),{'Y'})

    def test_invalid_specs_missing_controls_and_duplicate_panels_fail(self):
        for kwargs in ({'lags':1},{'hac_bandwidth':-1},{'low_levels':(0,5)},
                       {'extra_controls':('return',)},{'extra_controls':('z','z')}):
            with self.assertRaises(ValueError):
                RobustnessSpec('bad',**kwargs)
        with self.assertRaises(ValueError):
            return_design(feature_day(),5,('unknown',))


if __name__=='__main__':
    unittest.main()
