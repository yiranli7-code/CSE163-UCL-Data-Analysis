"""Small, deterministic smoke tests for the optional modeling challenge.

Authors: Rodrigo Li and Larry Zhang
Course: CSE 163, Autumn 2026
Section: AC (Rodrigo Li)
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from model import (FEATURES, NUMERIC, classification_metrics, get_partitions,
                   make_estimator, scores, training_form_summary)


class ModelSmokeTests(unittest.TestCase):
    """Check model training without making claims about real test metrics."""

    def test_temporal_partitions(self: ModelSmokeTests) -> None:
        """Verify that later seasons are excluded from earlier splits."""
        frame = pd.DataFrame({'season': ['2011-12', '2019-20',
                                         '2020-21', '2021-22',
                                         '2022-23', '2023-24']})
        train, validation, test = get_partitions(frame)
        self.assertEqual(train['season'].tolist(), ['2011-12', '2019-20'])
        self.assertEqual(validation['season'].tolist(),
                         ['2020-21', '2021-22'])
        self.assertEqual(test['season'].tolist(), ['2022-23', '2023-24'])

    def test_model_fits_small_data(self: ModelSmokeTests) -> None:
        """Both estimators accept the exact proposed pre-match fields."""
        example = pd.DataFrame({
            'home_gf_prior': [0, 1, 2, 3, 1, 0, 3, 2],
            'home_ga_prior': [1, 2, 1, 0, 1, 0, 2, 3],
            'away_gf_prior': [0, 2, 1, 3, 1, 0, 3, 2],
            'away_ga_prior': [2, 0, 1, 1, 2, 1, 0, 1],
            'stage': ['Group', 'Group', 'Knockout', 'Group',
                      'Knockout', 'Group', 'Group', 'Knockout'],
            'high_scoring': [0, 0, 1, 1, 0, 1, 1, 0],
        })
        for name, hyperparam in [('logistic', 1.0), ('forest', 4)]:
            with self.subTest(name=name):
                estimator = make_estimator(name, hyperparam)
                estimator.fit(example[FEATURES], example['high_scoring'])
                result = scores(estimator, example)
                self.assertTrue(0 <= result['f1'] <= 1)
                self.assertTrue(0 <= result['roc_auc'] <= 1)

    def test_all_high_predictions(self) -> None:
        """An always-high classifier finds positives but misses every low."""
        actual = pd.Series([0, 1, 0, 1, 1])
        high = np.ones(len(actual), dtype=int)
        metrics = classification_metrics(actual, high, high)
        self.assertEqual([metrics[k] for k in ('tn', 'fp', 'fn', 'tp')],
                         [0, 2, 0, 3])
        self.assertEqual(metrics['specificity'], 0)
        self.assertEqual(metrics['recall'], 1)
        self.assertEqual(metrics['roc_auc'], .5)
        self.assertEqual(metrics['predicted_high'], 5)

    def test_single_outcome(self) -> None:
        """A missing negative class makes specificity and AUC undefined."""
        actual = pd.Series([1, 1])
        scores = classification_metrics(actual, np.array([0, 1]),
                                        np.array([.2, .8]))
        self.assertIsNone(scores['specificity'])
        self.assertIsNone(scores['roc_auc'])
        self.assertEqual(scores['fn'], 1)

    def test_form_summary_uses_only_training(self) -> None:
        """Outlying late-season values cannot enter the training summary."""
        seasons = ['2011-12', '2011-12', '2012-13', '2021-22', '2023-24']
        data = pd.DataFrame({k: [0, 2, 5, 80, 90] for k in NUMERIC})
        data = data.assign(season=seasons, high_scoring=[0, 0, 1, 1, 0])
        train, _, _ = get_partitions(data)
        result = training_form_summary(train).set_index(
            ['high_scoring', 'feature'])
        low = result.loc[(0, 'home_gf_prior')]
        self.assertEqual(len(result), 8)
        self.assertEqual(low['n'], 2)
        self.assertEqual(low['mean'], 1)
        self.assertEqual(low['q1'], .5)
        self.assertEqual(result.loc[(1, 'away_ga_prior'), 'median'], 5)

    def test_unknown_model_rejected(self: ModelSmokeTests) -> None:
        """A misspelled model name cannot silently select a model."""
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            make_estimator('wrong-model', 1)


if __name__ == '__main__':
    unittest.main()
