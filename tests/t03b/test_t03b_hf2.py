"""T03-B-HF2 regression tests. Only synthetic observations; no research sealed reads."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.t03 import statistics as st
from src.t03b import runner


class HF2MetricSchema(unittest.TestCase):
    def test_01_epoch_metrics_actual_contract(self):
        observed = st.epoch_metrics([0, 0, 1, 1, 1, 0], [0, 1, 1, 1, 0, 0])
        for key in ('F1_Sleep', 'F1_Wake', 'macro_F1',
                    'sensitivity_sleep', 'specificity_wake', 'kappa'):
            self.assertIn(key, observed)
        self.assertNotIn('f1_sleep', observed)
        self.assertAlmostEqual(observed['F1_Sleep'], 2 * 2 / (2 * 2 + 1 + 1))
        self.assertAlmostEqual(observed['F1_Wake'], 2 * 2 / (2 * 2 + 1 + 1))
        self.assertAlmostEqual(observed['sensitivity_sleep'], 2 / 3)
        self.assertAlmostEqual(observed['specificity_wake'], 2 / 3)

    def test_02_comparator_summary_uses_authoritative_schema(self):
        metrics = st.epoch_metrics([0, 0, 1, 1, 1, 0], [0, 1, 1, 1, 0, 0])
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            path = project / 'outputs/T03B/cache/bootstrap/B1b_HGB_error_min_2000.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({'records': [
                {'converged': True, 'icc': 0.25} for _ in range(2000)]}), encoding='utf-8')
            endpoint = {'n_participants': 41, 'DELTA3_min': -6.0,
                        'DELTA3_ci_low': -10.0, 'DELTA3_ci_high': -2.0,
                        'MAE_W3_min': 50.0, 'MAE_E3_min': 56.0}
            with patch.object(runner, 'accepted_comparators', return_value=[]), \
                 patch.object(runner, 'endpoint_summary', return_value=endpoint), \
                 patch.object(runner, 'point_lmm', return_value={'icc_lmm': 0.25}):
                result = runner.comparator_summary(project, [], metrics, {'reason': 'No verified adapter'})
        self.assertEqual(len(result), 3)
        for row in result[:2]:
            self.assertEqual(row['epoch_F1_sleep'], metrics['F1_Sleep'])
            self.assertEqual(row['epoch_F1_wake'], metrics['F1_Wake'])
            self.assertEqual(row['epoch_macro_F1'], metrics['macro_F1'])
            self.assertEqual(row['epoch_sensitivity'], metrics['sensitivity_sleep'])
            self.assertEqual(row['epoch_specificity'], metrics['specificity_wake'])
            self.assertEqual(row['DELTA3_min'], -6.0)
        self.assertEqual(result[2]['status'], 'SONG_NOT_RUN')

    def test_03_missing_metric_fails_closed(self):
        metrics = st.epoch_metrics([0, 1, 1], [0, 0, 1])
        metrics.pop('F1_Sleep')
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            path = project / 'outputs/T03B/cache/bootstrap/B1b_HGB_error_min_2000.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({'records': [
                {'converged': True, 'icc': 0.2} for _ in range(2000)]}), encoding='utf-8')
            with patch.object(runner, 'accepted_comparators', return_value=[]), \
                 patch.object(runner, 'endpoint_summary', return_value={'n_participants': 41}), \
                 patch.object(runner, 'point_lmm', return_value={'icc_lmm': 0.2}):
                with self.assertRaises(KeyError) as exception:
                    runner.comparator_summary(project, [], metrics, {'reason': 'No adapter'})
        self.assertEqual(str(exception.exception), "'F1_Sleep'")

    def test_04_no_change_to_scientific_functions(self):
        import inspect
        text = inspect.getsource(runner)
        self.assertNotIn("metrics_b1['f1_sleep']", text)
        self.assertNotIn("metrics_b1['macro_f1']", text)
        self.assertIn("metrics_b1['F1_Sleep']", text)
        self.assertIn('b2_pipeline(project,m2,gb_nights)', text)
        self.assertIn('T03B_B1A_DIRECTOR_HANDOFF_ONLY', text)

if __name__ == '__main__': unittest.main()
