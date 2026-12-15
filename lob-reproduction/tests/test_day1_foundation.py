"""Day 1 default compatibility, alternative depth, quote masks and Table 1."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.build_table1_characteristics import TABLE_COLUMNS, aggregate_characteristics
from src.chunking import FEATURE_COLUMNS, read_feature_chunk, save_feature_chunk
from src.streaming_pipeline import run_chunked_pipeline
from src.synthetic import generate_synthetic_snapshots
from src.variables import SLOPE_VARIABLES, compute_variables
from test_variables import hand_book


def stock_day(symbol='A', date='2026-08-17', mids=(100., 100., 101.)):
    rows = []
    for seq, mid in enumerate(mids, 1):
        row = hand_book(seq)
        row.update(symbol=symbol, date=date,
                   timestamp=pd.Timestamp(date + ' 09:30:00') + pd.Timedelta(milliseconds=seq),
                   trade_price=mid, trade_quantity=100)
        for level in range(1, 21):
            row[f'ask_price_{level}'] = mid + .01 * level
            row[f'bid_price_{level}'] = mid - .01 * level
        rows.append(row)
    return pd.DataFrame(rows)


class Day1FoundationTests(unittest.TestCase):
    def test_default_manual_slopes_logs_convexity_spread_and_amount(self):
        frame = stock_day()
        # Vary quantities to make an off-by-one denominator plainly visible.
        for side in ('ask', 'bid'):
            for level in range(1, 21):
                frame[f'{side}_qty_{level}'] = level * 10
        result = compute_variables(frame)
        explicit = compute_variables(frame, low_levels=(1, 5), high_levels=(5, 20))
        pd.testing.assert_frame_equal(result, explicit, check_exact=True)
        row = result.iloc[0]
        for side in ('ask', 'bid'):
            expected = {}
            for lo, hi in ((1, 5), (5, 20)):
                slope = ((frame.loc[0, f'{side}_price_{hi}'] - frame.loc[0, f'{side}_price_{lo}'])
                         / sum(frame.loc[0, f'{side}_qty_{i}'] for i in range(lo + 1, hi + 1)))
                self.assertEqual(row[f'slope_{side}_{lo}_{hi}'], slope)
                log_name = ('log_slope_' if side == 'ask' else 'log_abs_slope_') + f'{side}_{lo}_{hi}'
                self.assertEqual(row[log_name], np.log(abs(slope)))
                expected[(lo, hi)] = abs(slope)
            self.assertEqual(row[f'convexity_{side}'], expected[(5, 20)] / expected[(1, 5)] - 1)
        spread = frame.loc[0, 'ask_price_1'] - frame.loc[0, 'bid_price_1']
        self.assertEqual(row['bid_ask_spread'], spread)
        self.assertEqual(row['relative_spread'], spread / 100.)
        self.assertEqual(row['trade_amount'], 100. * 100)
        self.assertEqual(SLOPE_VARIABLES, ['log_slope_ask_1_5', 'log_slope_ask_5_20',
                                          'log_abs_slope_bid_1_5', 'log_abs_slope_bid_5_20'])

    def test_alternative_splits_use_exclusive_lower_quantity_endpoint(self):
        frame = stock_day()
        for side in ('ask', 'bid'):
            for level in range(1, 21):
                frame[f'{side}_qty_{level}'] = level ** 2 + 3
        for low, high in [((1, 2), (2, 20)), ((2, 5), (5, 20))]:
            row = compute_variables(frame, low_levels=low, high_levels=high).iloc[0]
            for side in ('ask', 'bid'):
                values = []
                for (lo, hi), slot in zip((low, high), ((1, 5), (5, 20))):
                    expected = ((frame.loc[0, f'{side}_price_{hi}'] - frame.loc[0, f'{side}_price_{lo}'])
                                / sum(frame.loc[0, f'{side}_qty_{i}'] for i in range(lo + 1, hi + 1)))
                    self.assertEqual(row[f'slope_{side}_{slot[0]}_{slot[1]}'], expected)
                    log_name = ('log_slope_' if side == 'ask' else 'log_abs_slope_') + f'{side}_{slot[0]}_{slot[1]}'
                    self.assertEqual(row[log_name], np.log(abs(expected)))
                    values.append(abs(expected))
                self.assertEqual(row[f'convexity_{side}'], values[1] / values[0] - 1)

    def test_invalid_levels_raise_value_error(self):
        for value in [(0, 5), (5, 5), (6, 5), (1, 21), (1., 5), (True, 5),
                      (1,), (1, 2, 3), '1,5', None]:
            for keyword in ('low_levels', 'high_levels'):
                with self.subTest(value=value, keyword=keyword), self.assertRaises(ValueError):
                    compute_variables(stock_day(), **{keyword: value})

    def test_valid_best_quotes_survive_far_depth_missing(self):
        frame = stock_day()
        frame.loc[1, 'bid_price_20'] = np.nan
        data = compute_variables(frame)
        self.assertFalse(data.loc[1, 'book_valid'])
        self.assertTrue(data.loc[1, 'best_quote_valid'])
        self.assertGreater(data.loc[1, 'bid_ask_spread'], 0)
        self.assertTrue(data.loc[1, SLOPE_VARIABLES].isna().all())
        self.assertTrue(data.loc[1:2, 'return'].isna().all())

    def test_bad_best_quotes_mask_spread_independently(self):
        for field, value in [('bid_qty_1', 0), ('ask_qty_1', np.nan),
                             ('bid_price_1', np.inf), ('ask_price_1', 99.99)]:
            frame = stock_day()
            frame.loc[0, field] = value
            row = compute_variables(frame).iloc[0]
            self.assertFalse(row['best_quote_valid'])
            self.assertTrue(np.isnan(row['bid_ask_spread']))
            self.assertTrue(np.isnan(row['relative_spread']))

    def test_optional_trade_columns_do_not_break_old_input(self):
        for missing in [('trade_price',), ('trade_quantity',), ('trade_price', 'trade_quantity')]:
            result = compute_variables(stock_day().drop(columns=list(missing)))
            self.assertNotIn('trade_amount', result)

    def test_compact_roundtrip_preserves_new_columns_and_optional_absence(self):
        columns = ['bid_price_1', 'ask_price_1', 'bid_qty_1', 'ask_qty_1',
                   'best_quote_valid', 'bid_ask_spread', 'relative_spread', 'trade_amount']
        with tempfile.TemporaryDirectory() as temp:
            data = compute_variables(stock_day())
            restored = read_feature_chunk(save_feature_chunk(data, Path(temp)))
            pd.testing.assert_frame_equal(restored[columns], data[columns], check_exact=True)
            old = data.drop(columns=columns)
            restored_old = read_feature_chunk(save_feature_chunk(old, Path(temp)))
            self.assertTrue(set(columns).isdisjoint(restored_old))
            self.assertEqual(len(restored_old), len(old))

    def test_table1_columns_day_weighting_and_stock_equal_summaries(self):
        a1, a2 = stock_day(), stock_day(date='2026-08-18', mids=(100., 100.))
        b = stock_day('B', mids=(200., 200., 200., 200.))
        table, days, audit = aggregate_characteristics(iter([
            ('A', '2026-08-17', a1), ('A', '2026-08-18', a2), ('B', '2026-08-17', b)]))
        self.assertEqual(table.columns.tolist(), TABLE_COLUMNS)
        self.assertEqual(table.symbol.tolist(), ['A', 'B', 'Mean', 'Median', 'Min', 'Max'])
        indexed = table.set_index('symbol')
        self.assertEqual(indexed.loc['A', 'trading_days'], 2)
        self.assertEqual(indexed.loc['A', 'avg_daily_trades'], 2.5)
        self.assertEqual(indexed.loc['A', 'avg_daily_volume_shares'], 250)
        self.assertEqual(indexed.loc['A', 'avg_daily_amount_cny'], 25050)
        self.assertEqual(indexed.loc['A', 'avg_midquote_cny'], 100.2)
        self.assertAlmostEqual(indexed.loc['A', 'avg_relative_tick_bps'],
                               np.mean(100 / np.array([100., 100., 101., 100., 100.])))
        self.assertAlmostEqual(indexed.loc['A', 'zero_return_rate'], 2 / 3)
        self.assertEqual(indexed.loc['B', 'zero_return_rate'], 1.)
        self.assertAlmostEqual(indexed.loc['Mean', 'zero_return_rate'], (2 / 3 + 1) / 2)
        self.assertAlmostEqual(indexed.loc['A', 'avg_intraday_return_pct'], np.log(101 / 100) * 100 / 2)
        self.assertAlmostEqual(indexed.loc['A', 'std_intraday_return_pct'], np.log(101 / 100) * 100 / np.sqrt(2))
        self.assertTrue(np.isnan(indexed.loc['B', 'std_intraday_return_pct']))
        self.assertEqual(audit['stock_days'], 3)
        self.assertEqual(len(days), 3)

    def test_table1_keeps_gaps_and_resets_sessions(self):
        frame = stock_day(mids=(100., 100., 100., 100., 100., 100.))
        frame.loc[1, 'ask_qty_20'] = np.nan
        frame.loc[4:, 'timestamp'] = pd.to_datetime(['2026-08-17 13:00:00', '2026-08-17 13:00:01'])
        table, days, audit = aggregate_characteristics(iter([('A', '2026-08-17', frame)]))
        self.assertEqual(days.loc[0, 'usable_returns'], 2)  # 4th and 6th, not across missing row/lunch
        self.assertEqual(days.loc[0, 'zero_returns'], 2)
        self.assertEqual(days.loc[0, 'best_quote_observations'], 6)
        self.assertAlmostEqual(table.loc[0, 'incomplete_20lvl_rate'], 1 / 6)
        self.assertEqual(table.loc[0, 'zero_return_rate'], 1.)
        self.assertEqual(audit['invalid_best_quotes'], 0)

    def test_table1_filters_half_open_auction_lunch_endpoints(self):
        frame = stock_day(mids=(100.,) * 8)
        frame['timestamp'] = pd.to_datetime(['2026-08-17 ' + t for t in [
            '09:29:59', '09:30:00', '11:29:59.999', '11:30:00',
            '12:59:59', '13:00:00', '14:56:59.999', '14:57:00']], format='mixed')
        table, _, audit = aggregate_characteristics(iter([('A', '2026-08-17', frame)]))
        self.assertEqual(table.loc[0, 'avg_daily_trades'], 4)
        self.assertEqual(audit['excluded_outside_sessions'], 4)
        self.assertEqual(audit['usable_returns'], 2)

    def test_table1_missing_volume_or_amount_stays_nan(self):
        frame = stock_day().drop(columns='trade_quantity')
        table, _, audit = aggregate_characteristics(iter([('A', '2026-08-17', frame)]))
        self.assertTrue(table['avg_daily_volume_shares'].isna().all())
        self.assertTrue(table['avg_daily_amount_cny'].isna().all())
        self.assertEqual(audit['missing_or_invalid_volume_stock_days'], 1)
        other = stock_day(date='2026-08-18')
        table, _, _ = aggregate_characteristics(iter([
            ('A', '2026-08-17', frame), ('A', '2026-08-18', other)]))
        self.assertTrue(np.isnan(table.loc[0, 'avg_daily_volume_shares']))

    def test_table1_rejects_duplicate_day(self):
        chunk = ('A', '2026-08-17', stock_day())
        with self.assertRaises(ValueError):
            aggregate_characteristics(iter([chunk, chunk]))

    def test_pipeline_passes_alternative_levels_and_records_metadata(self):
        frame = generate_synthetic_snapshots(n_trades=100, symbols=('X',), dates=('2026-08-17',))
        frame['timestamp'] += pd.Timedelta(minutes=30)
        config = {'data': {'kind': 'post_trade_snapshot', 'input_path': 'input.parquet',
                           'sessions': [{'name': 'morning', 'start': '09:30:00', 'end': '11:30:00'}]},
                  'pipeline': {'processed_directory': 'features', 'output_directory': 'results'},
                  'model': {'var_lags': 5, 'newey_west_bandwidth': 2,
                            'slope_low_levels': [1, 2], 'slope_high_levels': [2, 20]},
                  'forecast': {'enabled': False}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame.to_parquet(root / 'input.parquet', index=False)
            with contextlib.redirect_stdout(io.StringIO()), patch(
                    'src.streaming_pipeline.compute_variables', wraps=compute_variables) as call:
                summary = run_chunked_pipeline(config, root)
            self.assertEqual(call.call_args.kwargs['low_levels'], (1, 2))
            self.assertEqual(call.call_args.kwargs['high_levels'], (2, 20))
            self.assertEqual(summary['slope_low_levels'], [1, 2])
            self.assertEqual(summary['slope_high_levels'], [2, 20])
            persisted = json.loads((root / 'results/run_summary.json').read_text())
            self.assertEqual(persisted['slope_high_levels'], [2, 20])
            self.assertEqual(json.loads((root / 'features/feature_metadata.json').read_text())['slope_low_levels'], [1, 2])
            saved = read_feature_chunk(root / 'features/X/2026-08-17.parquet')
            expected = compute_variables(frame, low_levels=(1, 2), high_levels=(2, 20))
            pd.testing.assert_frame_equal(saved[SLOPE_VARIABLES], expected[SLOPE_VARIABLES], check_exact=True)
            # Matching metadata allows compact reuse and must not recompute
            # slopes from the incomplete compact depth columns.
            config['data'] = {'kind': 'feature_chunks', 'input_path': 'features/manifest.csv'}
            config['pipeline'] = {'processed_directory': 'reused', 'output_directory': 'reused_results'}
            with contextlib.redirect_stdout(io.StringIO()), patch(
                    'src.streaming_pipeline.compute_variables') as compute:
                reused = run_chunked_pipeline(config, root)
            compute.assert_not_called()
            self.assertEqual(reused['feature_slope_metadata'], 'verified')
            left = pd.read_csv(root / 'results/coefficients/X_return.csv')
            right = pd.read_csv(root / 'reused_results/coefficients/X_return.csv')
            pd.testing.assert_frame_equal(left, right, check_exact=True)

    def test_compact_input_cannot_silently_relabel_default_slopes(self):
        config = {'data': {'kind': 'feature_chunks', 'input_path': 'features/manifest.csv'},
                  'pipeline': {'processed_directory': 'features', 'output_directory': 'results'},
                  'model': {'slope_low_levels': [1, 2], 'slope_high_levels': [2, 20]}}
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'rebuild from raw'):
                run_chunked_pipeline(config, Path(directory))
            self.assertFalse((Path(directory) / 'results').exists())
            metadata = Path(directory) / 'features/feature_metadata.json'
            metadata.parent.mkdir()
            metadata.write_text(json.dumps({'slope_low_levels': [1, 5], 'slope_high_levels': [5, 20]}))
            with self.assertRaisesRegex(ValueError, 'differ'):
                run_chunked_pipeline(config, Path(directory))


if __name__ == '__main__':
    unittest.main()
