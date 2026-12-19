"""Day 9 synthesis guards; fixtures are synthetic and never rerun research models."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import pandas as pd

from scripts import run_day9_synthesis as day9


class Day9SynthesisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def stage_fixtures(self):
        for number, (stage, integrity) in enumerate(zip(day9.STAGES, day9.INTEGRITY_FILES), 1):
            folder = self.root / 'outputs' / stage
            folder.mkdir(parents=True)
            (folder / f'day{number}_acceptance.json').write_text(
                json.dumps({'passed': True, 'unit_tests': number}), encoding='utf-8')
            (folder / integrity).write_text(json.dumps({'passed': True}), encoding='utf-8')
            (folder / 'unit_tests.log').write_text(
                f'Ran {number} tests in 0.001s\n\nOK\n', encoding='utf-8')

    def test_all_eight_acceptance_stages_are_aggregated(self):
        self.stage_fixtures()
        stages = day9.verify_stage_chain(self.root)
        self.assertEqual([s['day'] for s in stages], list(range(1, 9)))
        self.assertTrue(all(s['passed'] for s in stages))

    def test_failed_stage_is_rejected(self):
        self.stage_fixtures()
        path = self.root / 'outputs/day4_forecast/day4_acceptance.json'
        path.write_text(json.dumps({'passed': False, 'unit_tests': 4}), encoding='utf-8')
        with self.assertRaisesRegex(AssertionError, 'Day 4 failed'):
            day9.verify_stage_chain(self.root)

    def test_registry_records_exact_source_value_and_hash(self):
        source = self.root / 'outputs/day1_audit/example.csv'
        source.parent.mkdir(parents=True)
        source.write_text('count\n7174129\n', encoding='utf-8')
        value = int(pd.read_csv(source).iloc[0]['count'])
        evidence = day9.Evidence(self.root)
        evidence.add('example_count', value, 'rows', 'outputs/day1_audit/example.csv', 'CSV count')
        registry = {'metrics': evidence.items}
        day9.verify_registry_sources(registry, self.root)
        self.assertEqual(registry['metrics']['example_count']['value'], value)
        source.write_text('count\n0\n', encoding='utf-8')
        with self.assertRaisesRegex(AssertionError, 'source changed'):
            day9.verify_registry_sources(registry, self.root)

    def delivery_fixtures(self):
        out = self.root / 'outputs/day9_final'
        out.mkdir(parents=True)
        for name in day9.REQUIRED_FINAL:
            path = out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'nonempty')
        (out / 'FINAL_EXECUTIVE_SUMMARY.md').write_text(
            '已观察月份，非新月份盲测；600010 覆盖缺口。', encoding='utf-8')
        (out / 'MENTOR_PRESENTATION_OUTLINE.md').write_text(
            '\n'.join(f'`{p}`' for p in day9.FIGURES.values()), encoding='utf-8')
        for relative in day9.FIGURES.values():
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'\x89PNG\r\n\x1a\n' + b'fixture')
        return out

    def test_all_deliverables_exist_and_are_nonempty(self):
        out = self.delivery_fixtures()
        self.assertEqual(len(day9.check_final_delivery(out, self.root)), len(day9.FIGURES))
        (out / 'master_metrics_table.csv').write_bytes(b'')
        with self.assertRaisesRegex(AssertionError, 'Missing or empty'):
            day9.check_final_delivery(out, self.root)

    def test_figure_references_must_resolve_inside_outputs(self):
        out = self.delivery_fixtures()
        missing = self.root / day9.FIGURES['day8_ladder']
        missing.unlink()
        with self.assertRaisesRegex(AssertionError, 'Figure references broken'):
            day9.check_final_delivery(out, self.root)

    def test_boundary_statement_and_placeholder_guard(self):
        out = self.delivery_fixtures()
        summary = out / 'FINAL_EXECUTIVE_SUMMARY.md'
        summary.write_text('600010 覆盖缺口。', encoding='utf-8')
        with self.assertRaisesRegex(AssertionError, 'material boundary'):
            day9.check_final_delivery(out, self.root)
        summary.write_text('已观察月份，非新月份盲测；600010 覆盖缺口。 TBD', encoding='utf-8')
        with self.assertRaisesRegex(AssertionError, 'placeholder'):
            day9.check_final_delivery(out, self.root)

    def test_summary_figure_is_valid_png(self):
        robustness = pd.DataFrame({'h2_ask_rej_rate': [.667, 1.0],
                                   'h2_bid_rej_rate': [.75, .9]})
        forecast = pd.DataFrame({'universe': ['all_10'], 'split_slice': ['all_oos'],
                                 'comparison': ['M3_near_far_vs_M2_near'],
                                 'delta_mse_pct': [-1.0]})
        steps = ('S0_mid_zero_fee', 'S1_bba_zero_fee', 'S2_inst_0ms',
                 'S4_inst_500ms', 'S8_retail_min5')
        stress = pd.DataFrame([{'stocks': 10, 'model': 'M3_near_far', 'clock': clock,
                                'scenario': step, 'active_excess_bp': -i}
                               for clock in ('tick', 'time_3s')
                               for i, step in enumerate(steps)])
        tables = {'outputs/day3_robustness/robustness_master_summary.csv': robustness,
                  'outputs/day4_forecast/far_level_incremental_value.csv': forecast,
                  'outputs/day8_stress_audit/stress_test_summary.csv': stress}
        class FakeEvidence:
            root = self.root
            values = {'h2_rejection_min': .667, 'h2_rejection_max': 1.0,
                      'far_mse_improve_cases': 0}
            values.update({f'stress_m3_{clock}_{step}_bp': -i
                           for clock in ('tick', 'time_3s')
                           for i, step in enumerate(steps)})
            def value(self, key):
                return self.values[key]
        with patch.object(day9, 'read_csv', side_effect=lambda name, root: tables[name]):
            path = day9.make_summary_figure(FakeEvidence(), self.root / 'figures')
        self.assertGreater(path.stat().st_size, 1000)
        self.assertEqual(path.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
        self.assertEqual(len(plt.imread(path).shape), 3)


if __name__ == '__main__':
    unittest.main()
