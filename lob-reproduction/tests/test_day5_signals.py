"""Focused Day 5 causal input, state machine, inventory and streaming tests."""
import unittest
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.strategy.config import SignalRuleConfig, StrategyMode
from src.strategy.signals import (CAUSAL_COLUMNS, InventoryState, apply_fill,
    decide_intent, iter_prediction_days, open_day, raw_signal, record_intent, require_validation,
    run_day, select_causal_input)


def frame(predictions, date='2026-08-31', split='validation', afternoon=False):
    n = len(predictions)
    start = date + (' 14:54:00' if afternoon else ' 09:30:00')
    output = pd.DataFrame({'symbol':['SSE.STK.600000']*n, 'date':[date]*n,
        'session':['afternoon' if afternoon else 'morning']*n,
        'timestamp':pd.date_range(start, periods=n, freq='s'),
        'trade_seq':np.arange(n), 'split_slice':[split]*n,
        'target_horizon':['step1']*n, 'train_target_std':[.001]*n,
        'train_start_date':['2026-08-17']*n, 'train_end_date':['2026-08-28']*n})
    for model in ('M1_baseline','M2_near','M3_near_far','R_H1a','R_H1b','R_H2a','R_H2b'):
        output['pred_'+model] = predictions
    return output


class Day5Signals(unittest.TestCase):
    def test_config_roundtrip_and_invalid_lot(self):
        cfg = SignalRuleConfig(StrategyMode.ASHARE)
        self.assertEqual(SignalRuleConfig.from_json(cfg.to_json()), cfg)
        with self.assertRaises(ValueError):
            SignalRuleConfig(StrategyMode.ASHARE, order_qty=75)

    def test_future_mutation_does_not_change_decisions(self):
        original = frame([.01,-.01,0,.01])
        base = run_day(original, SignalRuleConfig(StrategyMode.ASHARE))[0]
        original['actual_return'] = [1e9,-1e9,np.nan,999]
        original['evaluation_eligible'] = [False,True,False,True]
        original['target_deadline'] = pd.Timestamp('2100-01-01')
        original['target_random'] = np.arange(4)*999
        mutated = run_day(original, SignalRuleConfig(StrategyMode.ASHARE))[0]
        pd.testing.assert_frame_equal(base, mutated, check_exact=True)
        self.assertFalse(any(c.startswith('target_') or c in ('actual_return','evaluation_eligible')
                             for c in select_causal_input(original).columns))

    def test_zero_signal_holds_paper_long_short_and_ashare(self):
        p = SignalRuleConfig(StrategyMode.PAPER)
        a = SignalRuleConfig(StrategyMode.ASHARE)
        for state in (InventoryState(pos=1), InventoryState(pos=-1)):
            self.assertEqual(decide_intent(state,0,p,0,0).status,'HOLD_NO_SIGNAL')
        self.assertEqual(decide_intent(open_day(a),0,a,0,0).status,'HOLD_NO_SIGNAL')

    def test_paper_reverse_and_eod(self):
        c = SignalRuleConfig(StrategyMode.PAPER)
        state = open_day(c)
        for signal,side,qty in ((1,'BUY',1),(1,None,0),(-1,'SELL',2),(1,'BUY',2)):
            intent = decide_intent(state,signal,c,1000,0)
            self.assertEqual((intent.side,intent.qty),(side,qty))
            if qty: state=apply_fill(state,qty,side,c,1000,0)
        self.assertEqual(decide_intent(state,1,c,2000,1,True).status,'EMITTED_EOD_FLAT')
        state=apply_fill(state,1,'SELL',c,2000,1)
        self.assertEqual(state.pos,0)
        self.assertEqual(decide_intent(state,1,c,3000,2,True).status,'BLOCKED_EOD_NO_NEW_ENTRY')

    def test_ashare_t1_no_same_day_sale(self):
        c=SignalRuleConfig(StrategyMode.ASHARE,base_qty=100,max_position_qty=200)
        state=open_day(c)
        state=apply_fill(state,100,'BUY',c,0,0)
        self.assertEqual((state.sellable_qty,state.bought_today_qty),(100,100))
        state=apply_fill(state,100,'SELL',c,1000,1)
        self.assertEqual(decide_intent(state,-1,c,2000,2).status,'BLOCKED_T1_SELLABLE_LIMIT')
        rolled=open_day(c,state)
        self.assertEqual((rolled.sellable_qty,rolled.bought_today_qty),(100,0))

    def test_ashare_eod_restore_buy(self):
        c=SignalRuleConfig(StrategyMode.ASHARE,base_qty=100,max_position_qty=200)
        state=apply_fill(open_day(c),100,'SELL',c,0,0)
        self.assertEqual(decide_intent(state,0,c,1,1,True).status,'EMITTED_EOD_RESTORE_BUY')

    def test_ashare_eod_restore_sell_and_partial_shortfall(self):
        c=SignalRuleConfig(StrategyMode.ASHARE,base_qty=200,max_position_qty=400)
        full=InventoryState(sellable_qty=300)
        self.assertEqual(decide_intent(full,0,c,0,0,True).qty,100)
        partial=InventoryState(sellable_qty=100,bought_today_qty=300)
        intent=decide_intent(partial,0,c,0,0,True)
        self.assertEqual((intent.qty,intent.restore_shortfall_qty),(100,100))
        stuck=InventoryState(sellable_qty=0,bought_today_qty=300)
        self.assertEqual(decide_intent(stuck,0,c,0,0,True).status,'BLOCKED_T1_EOD_RESTORE_LIMIT')

    def test_cooldown_exact_boundary(self):
        c=SignalRuleConfig(StrategyMode.ASHARE,cooldown_ms=3000)
        state=open_day(c)
        intent=decide_intent(state,1,c,10000,0)
        state=record_intent(state,intent,c,10000,0)
        state=apply_fill(state,100,'BUY',c,10000,0)
        self.assertEqual(decide_intent(state,-1,c,12999,1).status,'BLOCKED_COOLDOWN')
        self.assertEqual(decide_intent(state,-1,c,13000,2).status,'EMITTED_SELL')

    def test_daily_caps_and_reset(self):
        c=SignalRuleConfig(StrategyMode.ASHARE,max_daily_trades=1,max_daily_turnover_qty=100)
        state=open_day(c)
        intent=decide_intent(state,1,c,0,0)
        state=record_intent(state,intent,c,0,0)
        state=apply_fill(state,100,'BUY',c,0,0)
        self.assertEqual(decide_intent(state,-1,c,1000,1).status,'BLOCKED_DAILY_CAP')
        self.assertEqual(open_day(c,state).daily_trades,0)

    def test_nan_prediction_or_bad_sigma(self):
        c=SignalRuleConfig(StrategyMode.ASHARE,kappa=.5)
        for prediction,std in ((np.nan,.01),(.01,0),(.01,np.nan)):
            s,_,reason=raw_signal(prediction,std,c)
            self.assertEqual((s,reason),(0,'BLOCKED_MISSING_PREDICTION'))
        out,_=run_day(frame([np.nan, .01]),c)
        self.assertEqual(out.action_status.iloc[0],'BLOCKED_MISSING_PREDICTION')

    def test_status_conservation(self):
        out,_=run_day(frame([.01,0,-.01,.01]),SignalRuleConfig(StrategyMode.PAPER))
        self.assertEqual(out.action_status.value_counts().sum(),4)

    def test_holdout_calibration_guard(self):
        with self.assertRaises(ValueError):
            require_validation(frame([1.],split='holdout'))

    def test_streaming_row_groups_equal_single_day_runs(self):
        days=[frame([.01,0,-.01],date=d) for d in ('2026-08-31','2026-09-01')]
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'pred.parquet'
            with pq.ParquetWriter(path,pa.Table.from_pandas(days[0],preserve_index=False).schema) as writer:
                for day in days: writer.write_table(pa.Table.from_pandas(day,preserve_index=False))
            streamed=list(iter_prediction_days(path,'validation'))
        c=SignalRuleConfig(StrategyMode.ASHARE)
        first,state=run_day(streamed[0],c)
        second,_=run_day(streamed[1],c,state)
        direct1,prior=run_day(days[0],c)
        direct2,_=run_day(days[1],c,prior)
        pd.testing.assert_frame_equal(first,direct1)
        pd.testing.assert_frame_equal(second,direct2)

    def test_decision_fill_separation_and_rejection(self):
        c=SignalRuleConfig(StrategyMode.ASHARE)
        state=open_day(c)
        intent=decide_intent(state,1,c,0,0)
        self.assertEqual(state.bought_today_qty,0)
        submitted=record_intent(state,intent,c,0,0)
        self.assertEqual(apply_fill(submitted,0,'BUY',c,0,0),submitted)
        partial=apply_fill(submitted,50,'BUY',c,0,0)
        self.assertEqual((partial.sellable_qty,partial.bought_today_qty),(1000,50))
        complete=apply_fill(partial,50,'BUY',c,0,0)
        self.assertEqual((complete.bought_today_qty,complete.daily_trades,
                          complete.daily_turnover_qty),(100,1,100))

    def test_rejected_order_counts_once_and_does_not_change_inventory(self):
        c=SignalRuleConfig(StrategyMode.ASHARE,max_daily_trades=1)
        state=open_day(c)
        intent=decide_intent(state,1,c,0,0)
        state=record_intent(state,intent,c,0,0)
        self.assertEqual((state.daily_trades,state.total_qty),(1,1000))
        self.assertEqual(decide_intent(state,1,c,1000,1).status,'BLOCKED_DAILY_CAP')

    def test_partial_fill_preserves_whole_lot_intents(self):
        c=SignalRuleConfig(StrategyMode.ASHARE,base_qty=1000,max_position_qty=2000)
        state=apply_fill(open_day(c),50,'BUY',c)
        intent=decide_intent(state,0,c,0,0,True)
        self.assertEqual(intent.status,'BLOCKED_T1_EOD_RESTORE_LIMIT')
        self.assertEqual(intent.restore_shortfall_qty,50)

    def test_last_row_eod_fallback(self):
        c=SignalRuleConfig(StrategyMode.PAPER)
        out,state=run_day(frame([.01,.01],afternoon=True),c)
        self.assertEqual(out.action_status.iloc[-1],'EMITTED_EOD_FLAT')
        self.assertEqual(state.pos,0)


if __name__ == '__main__':
    unittest.main()
