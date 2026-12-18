"""Leakage, calendar endpoints, TSQR restrictions, ties and common samples."""
import unittest

import numpy as np
import pandas as pd
from scipy.linalg import lstsq, null_space

from src.design_matrix import STATE_VARIABLES
from src.forecasting import (FEATURE_NAMES, MODEL_NAMES, correlation, daily_qr,
    fit_rolling_models, forecast_metrics, historical_design, incremental_values,
    make_targets, native_prediction_frame, ordered_day, restriction_matrix, rolling_dates, summarize_forecasts)


def feature_day(n=180, seed=4, date='2026-08-17'):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({name:rng.normal(size=n) for name in STATE_VARIABLES})
    frame['trade_direction'] = rng.choice([-1.,1.], n)
    frame['symbol'], frame['date'] = 'X', date
    half = n//2
    frame['session'] = ['morning']*half+['afternoon']*(n-half)
    frame['timestamp'] = [*(pd.Timestamp(date+' 09:30:00')+pd.to_timedelta(np.arange(half),unit='s')),
                          *(pd.Timestamp(date+' 13:00:00')+pd.to_timedelta(np.arange(n-half),unit='s'))]
    frame['trade_seq'], frame['book_valid'] = np.arange(1,n+1), True
    frame['log_midquote'] = np.log(10.)+np.cumsum(rng.normal(scale=.0001,size=n))
    frame.loc[[0,half],'return'] = np.nan
    return ordered_day(frame)


def ten_factors():
    dates = pd.bdate_range('2026-08-03',periods=11).strftime('%Y-%m-%d').tolist()
    factors, matrices, targets = [], [], []
    for number, date in enumerate(dates[:10]):
        data = feature_day(n=160,seed=number+10,date=date)
        x, valid = historical_design(data)
        a = x.loc[valid].to_numpy()
        rng = np.random.default_rng(number+100)
        y = a@np.linspace(-.01,.015,31)+rng.normal(scale=.01,size=len(a))
        factors.append(daily_qr(date,a,y))
        matrices.append(a)
        targets.append(y)
    return dates, factors, np.vstack(matrices), np.concatenate(targets)


class Day4ForecastTests(unittest.TestCase):
    def test_future_direction_and_quotes_do_not_change_signal_features_or_prediction(self):
        dates, factors, _, _ = ten_factors()
        models, train, _ = fit_rolling_models(factors,dates[10],dates[:10])
        day = feature_day(date=dates[10])
        x, valid = historical_design(day)
        changed = day.copy()
        signal = 30
        changed.loc[signal+1:,'trade_direction'] = 1e8
        changed.loc[signal+1:,'log_midquote'] += 10
        changed.loc[signal+1:,STATE_VARIABLES[2:]] += 1e6
        x2, valid2 = historical_design(changed)
        np.testing.assert_array_equal(x.loc[:signal],x2.loc[:signal])
        np.testing.assert_array_equal(valid[:signal+1],valid2[:signal+1])
        for model in MODEL_NAMES:
            self.assertEqual(float(x.loc[signal]@models[model]),float(x2.loc[signal]@models[model]))
        old = make_targets(day,'tick','step1')
        new = make_targets(changed,'tick','step1')
        self.assertNotEqual(old.loc[signal,'actual_return'],new.loc[signal,'actual_return'])
        models2, train2, _ = fit_rolling_models(factors,dates[10],dates[:10])
        self.assertEqual(train['train_target_std'],train2['train_target_std'])
        np.testing.assert_array_equal(models['M3_near_far'],models2['M3_near_far'])
        self.assertEqual(x.loc[signal,'trade_direction_lag1'],day.loc[signal,'trade_direction'])
        self.assertFalse(any(name.endswith('lag0') for name in FEATURE_NAMES))

    def test_future_invalid_book_does_not_retroactively_change_features(self):
        day = feature_day()
        x, valid = historical_design(day)
        changed = day.copy()
        changed.loc[31,'book_valid'] = False
        x2, valid2 = historical_design(changed)
        pd.testing.assert_series_equal(x.loc[30],x2.loc[30])
        self.assertEqual(valid[30],valid2[30])
        self.assertTrue(np.isnan(make_targets(changed,'tick','step1').loc[30,'actual_return']))

    def test_strategy_export_never_drops_signal_due_to_unknown_future_validity(self):
        dates,factors,_,_=ten_factors()
        models,train,_=fit_rolling_models(factors,dates[10],dates[:10])
        original=feature_day(date=dates[10])
        changed=original.copy()
        changed.loc[31,'book_valid']=False
        exports=[]
        for data in (original,changed):
            x,keep=historical_design(data)
            labels=make_targets(data,'tick','step1')
            exports.append(native_prediction_frame(data,x,keep,labels,models,train,'validation','step1'))
        before=exports[0].loc[exports[0].trade_seq.eq(31)].iloc[0]
        after=exports[1].loc[exports[1].trade_seq.eq(31)].iloc[0]
        np.testing.assert_array_equal(before[['pred_'+m for m in MODEL_NAMES]],after[['pred_'+m for m in MODEL_NAMES]])
        self.assertTrue(before.evaluation_eligible)
        self.assertFalse(after.evaluation_eligible)
        self.assertTrue(np.isnan(after.actual_return))
        self.assertTrue(exports[0].trade_seq.eq(90).any())  # last morning signal is retained
        self.assertFalse(exports[0].loc[exports[0].trade_seq.eq(90),'evaluation_eligible'].iloc[0])

    def test_calendar_targets_reject_lunch_close_and_day_boundary(self):
        day = feature_day(n=8)
        day['timestamp'] = pd.to_datetime(['2026-08-17 '+t for t in
            ['11:29:54','11:29:57','11:29:58','11:29:59','14:56:54','14:56:57','14:56:58','14:56:59']])
        for clock in ('tick','time_3s','volume_20000'):
            labels = make_targets(day,clock,'horizon_3s')
            self.assertTrue(labels.loc[[1,2,3,5,6,7],'actual_return'].isna().all())
            self.assertTrue(make_targets(day,clock,'horizon_15s').actual_return.isna().all())
        self.assertTrue(np.isnan(make_targets(day,'tick','step1').loc[3,'actual_return']))
        self.assertTrue(np.isnan(make_targets(day,'tick','step1').loc[7,'actual_return']))
        tomorrow = day.copy()
        tomorrow['date'] = '2026-08-18'
        tomorrow['timestamp'] += pd.Timedelta(days=1)
        both = pd.concat([day,tomorrow],ignore_index=True)
        self.assertTrue(np.isnan(make_targets(both,'tick','step1').loc[7,'actual_return']))

    def test_asof_uses_latest_not_later_and_requires_new_timestamp(self):
        day = feature_day(n=8).iloc[:4].copy()
        day['timestamp'] = pd.Timestamp('2026-08-17 09:30:00')+pd.to_timedelta([0,2,6,12],unit='s')
        day['log_midquote'] = [1.,2.,3.,4.]
        for clock in ('tick','volume_20000'):
            labels = make_targets(day,clock,'horizon_3s')
            self.assertEqual(labels.loc[0,'actual_return'],1.)
            self.assertEqual(labels.loc[0,'target_timestamp'],day.loc[1,'timestamp'])
            self.assertEqual(labels.loc[0,'target_staleness_ms'],1000.)
            self.assertTrue(np.isnan(labels.loc[1,'actual_return']))
        # Ordered tick events at one millisecond are still a legitimate step1.
        day.loc[1,'timestamp'] = day.loc[0,'timestamp']
        self.assertEqual(make_targets(day,'tick','step1').loc[0,'actual_return'],1.)
        self.assertTrue(np.isnan(make_targets(day,'tick','horizon_3s').loc[0,'actual_return']))

    def test_time_grid_exact_horizons_and_no_bad_gap_bridge(self):
        day = feature_day(n=40)
        for session, index in day.groupby('session').groups.items():
            start = day.loc[index[0],'timestamp']
            day.loc[index,'timestamp'] = start+pd.to_timedelta(np.arange(len(index))*3,unit='s')
        labels = make_targets(day,'time_3s','horizon_15s')
        self.assertEqual(labels.loc[5,'actual_return'],day.loc[10,'log_midquote']-day.loc[5,'log_midquote'])
        day.loc[7,'book_valid'] = False
        self.assertTrue(np.isnan(make_targets(day,'time_3s','horizon_15s').loc[5,'actual_return']))
        self.assertTrue(np.isnan(make_targets(day,'tick','horizon_15s').loc[5,'actual_return']))
        self.assertTrue(np.isnan(make_targets(day,'volume_20000','horizon_15s').loc[5,'actual_return']))

    def test_historical_rows_keep_invalids_and_sequence_holes_before_shift(self):
        frame = feature_day()
        frame.loc[30,'book_valid'] = False
        frame.loc[60,'log_slope_ask_5_20'] = np.nan
        frame = frame.drop(index=45).reset_index(drop=True)
        x, valid = historical_design(frame)
        valid_sequences = set(frame.loc[valid,'trade_seq'])
        self.assertFalse(set(range(31,36)) & valid_sequences)
        self.assertFalse(set(range(47,51)) & valid_sequences)
        self.assertFalse(set(range(61,66)) & valid_sequences)
        self.assertEqual(x.shape[1],31)
        for index in np.flatnonzero(valid):
            self.assertEqual(len(frame.iloc[index-4:index+1][['date','session']].drop_duplicates()),1)

    def test_daily_qr_merge_equals_direct_ten_day_ols(self):
        dates,factors,a,y = ten_factors()
        models,train,_ = fit_rolling_models(factors,dates[10],dates[:10])
        direct = np.linalg.lstsq(a,y,rcond=None)[0]
        self.assertLess(np.max(np.abs(models['M3_near_far']-direct)),1e-11)
        self.assertTrue(all(f.r.shape==(32,32) for f in factors))
        self.assertAlmostEqual(train['train_target_std'],np.std(y,ddof=1),places=13)
        self.assertAlmostEqual(train['train_target_mean'],y.mean(),places=13)

    def test_restricted_closed_form_matches_scipy_nullspace_and_sse(self):
        dates,factors,a,y = ten_factors()
        models,_,diagnostics = fit_rolling_models(factors,dates[10],dates[:10])
        unrestricted = np.sum((y-a@models['M3_near_far'])**2)
        for name in MODEL_NAMES[3:]:
            r = restriction_matrix(name)
            self.assertLess(np.max(np.abs(r@models[name])),1e-10)
            basis = null_space(r)
            direct = basis@lstsq(a@basis,y)[0]
            np.testing.assert_allclose(models[name],direct,rtol=1e-10,atol=1e-12)
            self.assertGreaterEqual(np.sum((y-a@models[name])**2),unrestricted-1e-12)
        self.assertEqual([r['parameters'] for r in diagnostics[:3]],[11,21,31])
        self.assertEqual([r['effective_parameters'] for r in diagnostics[3:]],[30,30,26,26])

    def test_rolling_window_strict_past_dates_and_rejects_test_factor(self):
        dates,factors,_,_ = ten_factors()
        self.assertEqual(rolling_dates(dates,dates[10]),dates[:10])
        with self.assertRaises(ValueError):
            rolling_dates(dates,dates[9])
        future = list(factors)
        future[-1] = daily_qr(dates[10],np.empty((0,31)),np.empty(0))
        with self.assertRaises(ValueError):
            fit_rolling_models(future,dates[10],dates[:10])

    def test_seven_models_have_identical_train_and_test_common_rows(self):
        dates,factors,_,_ = ten_factors()
        models,train,_ = fit_rolling_models(factors,dates[10],dates[:10])
        day = feature_day(date=dates[10])
        day.loc[40,'log_slope_ask_5_20'] = np.nan
        x, history = historical_design(day)
        y = make_targets(day,'tick','step1').actual_return
        keep = history & y.notna().to_numpy()
        counts = [forecast_metrics(y.loc[keep],x.loc[keep].to_numpy()@models[name],train['train_target_mean'])['nobs'] for name in MODEL_NAMES]
        self.assertEqual(len(set(counts)),1)
        self.assertFalse(keep[40:45].any())

    def test_metrics_keep_zero_targets_and_do_not_split_ties(self):
        result = forecast_metrics(np.zeros(30),np.zeros(30),0.)
        self.assertEqual(result['nobs'],30)
        self.assertEqual(result['nonzero_count'],0)
        self.assertTrue(np.isnan(result['pearson_ic']))
        self.assertTrue(np.isnan(result['q5_minus_q1_bps']))
        self.assertEqual(result['n_quantile_groups'],1)
        y = np.linspace(-1.,1.,50)
        perfect = forecast_metrics(y,y,0.)
        self.assertAlmostEqual(perfect['pearson_ic'],1.)
        self.assertEqual(perfect['nonzero_direction_accuracy'],1.)
        self.assertGreater(perfect['q5_minus_q1_bps'],0)
        self.assertTrue(np.isnan(correlation([1,1],[2,3])))

    def test_aggregate_paired_loss_and_daily_win_denominators(self):
        rows=[]
        for date in ('2026-08-31','2026-09-01'):
            for symbol in ('SSE.STK.600000','SSE.STK.600010'):
                for number,model in enumerate(MODEL_NAMES):
                    mse = .8 if model=='M3_near_far' else 1.
                    rows.append({'clock':'tick','target_horizon':'step1','symbol':symbol,'date':date,
                        'model':model,'split_slice':'validation' if date.endswith('31') else 'holdout',
                        **forecast_metrics(np.array([1.,-1.,1.,-1.,1.,-1.]),np.zeros(6),0.),
                        'sse':mse*6,'mse':mse,'pearson_ic':.2 if model=='M3_near_far' else .1})
        detail=pd.DataFrame(rows)
        increments=incremental_values(detail)
        far=increments.loc[increments.universe.eq('ex_600010')&increments.split_slice.eq('all_oos')&increments.reference_model.eq('M2_near')].iloc[0]
        self.assertAlmostEqual(far.delta_mse_pct,20.)
        self.assertEqual(far.mse_win_days,2)
        self.assertEqual(far.n_days,2)
        self.assertEqual(far.n_stocks,1)
        summary=summarize_forecasts(detail)
        self.assertEqual(len(summary),7*3*2)
        np.testing.assert_allclose(summary.loc[summary.model.eq('M3_near_far'),'mse'],.8,rtol=0,atol=1e-15)

    def test_unestimable_training_is_not_regularized_or_faked(self):
        dates=pd.bdate_range('2026-08-03',periods=11).strftime('%Y-%m-%d').tolist()
        x=np.ones((100,31))
        factors=[daily_qr(date,x,np.ones(100)) for date in dates[:10]]
        with self.assertRaises(ValueError):
            fit_rolling_models(factors,dates[10],dates[:10])

    def test_incremental_ic_and_quintiles_use_pairwise_finite_support(self):
        rows=[]
        for number,date in enumerate(('2026-08-31','2026-09-01')):
            for model in MODEL_NAMES:
                metrics=forecast_metrics(np.arange(10.),np.arange(10.),0.)
                metrics.update(pearson_ic=.1 if model=='M1_baseline' else .2,
                    q1_mean_return_bps=1.,q5_mean_return_bps=3.,q5_minus_q1_bps=2.)
                if model=='M1_baseline' and number==0:
                    metrics.update(pearson_ic=np.nan,q1_mean_return_bps=100.,q5_mean_return_bps=np.nan,q5_minus_q1_bps=np.nan)
                elif model=='M2_near' and number==1:
                    metrics.update(pearson_ic=.15,q1_mean_return_bps=3.,q5_mean_return_bps=7.,q5_minus_q1_bps=4.)
                rows.append({'clock':'tick','target_horizon':'step1','symbol':'SSE.STK.600000',
                    'date':date,'model':model,'split_slice':'validation',**metrics})
        detail=pd.DataFrame(rows)
        summary=summarize_forecasts(detail)
        baseline=summary.loc[summary.universe.eq('all_10')&summary.split_slice.eq('all_oos')&summary.model.eq('M1_baseline')].iloc[0]
        self.assertEqual(baseline.q1_mean_return_bps,1.)
        values=incremental_values(detail)
        near=values.loc[values.universe.eq('all_10')&values.split_slice.eq('all_oos')&values.reference_model.eq('M1_baseline')].iloc[0]
        self.assertEqual(near.paired_quintile_stock_days,1)
        self.assertEqual(near.paired_pearson_stock_days,1)
        self.assertAlmostEqual(near.q5_q1_improvement_bps,2.)
        self.assertAlmostEqual(near.pearson_ic_improvement,.05)


if __name__ == '__main__':
    unittest.main()
