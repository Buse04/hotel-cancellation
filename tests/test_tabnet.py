"""Check train-only transformations, temporal isolation and artifact allocation."""

from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.irmak_tabnet import (
    TabNetPreprocessor, create_run_directory, select_f1_threshold,
    temporal_stopping_split,
    ExperimentConfig, model_parameters, compare_random_candidates, fit_random_experiment,
)


class TabNetDataTests(unittest.TestCase):
    """Protect invariants that could silently invalidate model comparisons."""

    def test_grid_covers_every_combination_in_requested_order(self):
        from itertools import product
        from src.irmak_tabnet import parameter_summary
        config = ExperimentConfig(model_count=54)
        candidates = model_parameters(config)
        expected = list(product((3, 5, 7), (1.1, 1.3, 1.5),
                                (0.0001, 0.001, 0.01), ('entmax', 'sparsemax')))
        actual = [(values['n_steps'], values['gamma'], values['lambda_sparse'], values['mask_type'])
                  for values in candidates.values()]
        self.assertEqual(actual, expected)
        self.assertEqual(len(set(actual)), 54)
        self.assertTrue(all((values['n_d'], values['n_a'], values['learning_rate']) == (8, 8, 0.01)
                            for values in candidates.values()))
        self.assertEqual(parameter_summary(candidates, config).mask_type.tolist(),
                         [combination[3] for combination in expected])

    def test_training_only_cv_is_reused_without_retraining_folds(self):
        training = pd.DataFrame({'is_canceled': [0, 1] * 60})
        validation = pd.DataFrame({'is_canceled': [0, 1] * 10}, index=range(200, 220))
        config = ExperimentConfig(cv_folds=3, model_count=2)
        candidates = model_parameters(config)
        checkpoint_sizes = []

        def fake_fit(training_rows, parameters, configuration, *, stopping=None, epochs=None):
            self.assertTrue(set(training_rows.index).issubset(training.index))
            if stopping is not None:
                self.assertFalse(set(training_rows.index).intersection(stopping.index))
                self.assertTrue(set(stopping.index).issubset(training.index))
            return SimpleNamespace(
                epochs=2, fit_seconds=0.1, history=pd.DataFrame({'loss': [0.5]}),
                probabilities=lambda rows: np.where(rows.is_canceled.eq(1), 0.8, 0.2),
            )

        with patch('src.irmak_tabnet.fit_model', side_effect=fake_fit) as mocked_fit:
            cv_result = compare_random_candidates(
                training, candidates, config,
                on_fold_completed=lambda scores: checkpoint_sizes.append(len(scores)),
            )
            self.assertEqual(mocked_fit.call_count, 12)
            self.assertEqual(checkpoint_sizes, [1, 2, 3, 4, 5, 6])
            selection = fit_random_experiment(training, validation, candidates, config,
                                              cv_result=cv_result)
            self.assertEqual(mocked_fit.call_count, 13)
            self.assertEqual(selection.selected_model_name, 'tabnet_1')

    def test_unseen_categories_and_column_reordering(self):
        training = pd.DataFrame({"agent": ["1", "2"], "lead_time": [10, 30]})
        transformer = TabNetPreprocessor().fit(training)
        validation = pd.DataFrame({"lead_time": [50], "agent": ["new"]})
        encoded = transformer.transform(validation)
        np.testing.assert_allclose(encoded, [[0, 3]])
        self.assertEqual(encoded.dtype, np.float32)
        self.assertEqual(transformer.cat_dims, [3])
        self.assertEqual(transformer.cat_idxs, [0])

    def test_missing_values_and_duplicate_columns_are_rejected(self):
        for training in [pd.DataFrame({"agent": [None]}),
                         pd.DataFrame([[1, 2]], columns=["value", "value"])]:
            with self.assertRaises(ValueError):
                TabNetPreprocessor().fit(training)

    def test_temporal_stopping_keeps_complete_months(self):
        training = pd.DataFrame({
            "arrival_date_year": [2015] * 4 + [2016] * 4,
            "arrival_date_month": ["november"] * 2 + ["december"] * 2
                                  + ["january"] * 2 + ["february"] * 2,
            "is_canceled": [0, 1] * 4,
        })
        inner_training, stopping, summary = temporal_stopping_split(training, 0.25)
        self.assertTrue(stopping.arrival_date_month.eq("february").all())
        self.assertTrue(inner_training.index.intersection(stopping.index).empty)
        self.assertEqual(len(inner_training) + len(stopping), len(training))
        self.assertLess(summary.iloc[0].last_month, summary.iloc[1].first_month)

    def test_threshold_tie_prefers_half(self):
        threshold, _ = select_f1_threshold([0, 1], np.array([0.1, 0.9]), [0.4, 0.5, 0.6])
        self.assertEqual(threshold, 0.5)

    def test_run_allocation_preserves_previous_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            first_run = create_run_directory(Path(temporary_directory))
            sentinel = first_run / "model_results.csv"
            sentinel.write_text("previous results", encoding="utf-8")
            second_run = create_run_directory(Path(temporary_directory))
            self.assertNotEqual(first_run, second_run)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "previous results")


if __name__ == "__main__":
    unittest.main()
