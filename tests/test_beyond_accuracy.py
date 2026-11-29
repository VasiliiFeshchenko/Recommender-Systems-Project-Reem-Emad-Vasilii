import unittest

import numpy as np
import pandas as pd

from src.evaluation import (BeyondAccuracyEvaluator, evaluate_intra_list_diversity,
                            evaluate_ranking, exposure_gini, jensen_shannon_divergence)


class DistributionMetricTests(unittest.TestCase):
    def test_gini_includes_unexposed_items_and_ignores_count_scale(self):
        self.assertEqual(exposure_gini([2, 2, 2, 2]), 0)
        self.assertEqual(exposure_gini([0, 0, 4, 0]), 0.75)
        self.assertEqual(exposure_gini([0, 0, 40, 0]), 0.75)
        self.assertTrue(np.isnan(exposure_gini([0, 0, 0])))
        with self.assertRaises(ValueError):
            exposure_gini([-1, 2])

    def test_jsd_identity_disjoint_support_symmetry_and_empty_profile(self):
        self.assertAlmostEqual(jensen_shannon_divergence([3, 1], [0.75, 0.25]), 0)
        self.assertEqual(jensen_shannon_divergence([1, 0], [0, 1]), 1)
        self.assertAlmostEqual(jensen_shannon_divergence([0.7, 0.3], [1, 0]),
                               jensen_shannon_divergence([1, 0], [0.7, 0.3]))
        self.assertTrue(np.isnan(jensen_shannon_divergence([0, 0], [1, 0])))


class BeyondAccuracyTests(unittest.TestCase):
    def setUp(self):
        self.genres = pd.DataFrame(
            [[1, 1], [1, 0], [0, 1], [1, 0], [0, 0], [1, 0], [1, 0], [0, 1]],
            index=np.arange(1, 9),
        )
        self.history = pd.DataFrame({"UserID": [10, 10, 10], "MovieID": [1, 7, 8],
                                     "Rating": [5, 4, 1]})
        self.held_out = pd.DataFrame({"UserID": [10], "MovieID": [6], "Rating": [5]})
        self.predictions = pd.DataFrame({"UserID": [10] * 4, "MovieID": [2, 4, 6, 3],
                                         "Prediction": [4, 3, 2, 1]})

    def evaluator(self, history=None, held_out=None, users=(10,)):
        return BeyondAccuracyEvaluator(
            self.held_out if held_out is None else held_out,
            self.history if history is None else history,
            users, self.genres.index, self.genres, cutoff=4,
        )

    def test_fractional_genres_positive_history_and_known_full_catalogue_metrics(self):
        result = self.evaluator().evaluate(self.predictions)
        # Liked history is .75 Action/.25 Drama after fractional genre weighting.
        # The low-rated Drama movie must not affect that preference distribution.
        self.assertEqual(result["Calibration error@4 (JSD)"], 0)
        self.assertEqual(result["Exposure Gini@4"], 0.5)
        self.assertEqual(result["Catalogue coverage"], 0.5)
        self.assertEqual(result["Intra-list diversity@4"], 0.5)
        self.assertEqual(result["Evaluated users"], 1)
        self.assertEqual(result["Calibration users"], 1)

    def test_same_cohort_as_accuracy_with_explicit_calibration_exclusions(self):
        history = pd.concat([self.history, pd.DataFrame({
            "UserID": [20, 30], "MovieID": [7, 2], "Rating": [1, 5],
        })])
        held_out = pd.DataFrame({"UserID": [10, 20, 30, 40, 50],
                                 "MovieID": [6, 3, 2, 3, 3], "Rating": [5, 5, 5, 5, 1]})
        predictions = pd.concat([self.predictions, pd.DataFrame({
            "UserID": [20, 30, 50], "MovieID": [4, 4, 4], "Prediction": [1, 1, 1],
        })])
        users = [10, 20, 30, 40, 50]
        result = self.evaluator(history, held_out, users).evaluate(predictions)
        old_ild = evaluate_intra_list_diversity(
            predictions, held_out, history, users, self.genres, cutoff=4,
        )
        accuracy = evaluate_ranking(predictions, held_out, history, users,
                                     self.genres.index, cutoff=4)
        self.assertEqual(result["Evaluated users"], 3)
        self.assertEqual(result["Calibration users"], 1)
        self.assertEqual(result["Catalogue coverage"], accuracy["Catalogue coverage"])
        self.assertEqual(result["Intra-list diversity@4"], old_ild["Intra-list diversity@4"])

    def test_history_profile_does_not_depend_on_held_out_genre_mix(self):
        changed = pd.concat([self.held_out, pd.DataFrame({
            "UserID": [10], "MovieID": [3], "Rating": [5],
        })])
        expected = self.evaluator().evaluate(self.predictions)
        actual = self.evaluator(held_out=changed).evaluate(self.predictions)
        self.assertEqual(actual["Calibration error@4 (JSD)"], expected["Calibration error@4 (JSD)"])

    def test_no_genre_history_and_empty_recommendations_are_explicit(self):
        no_profile = pd.DataFrame({"UserID": [10], "MovieID": [5], "Rating": [5]})
        result = self.evaluator(history=no_profile).evaluate(self.predictions)
        self.assertTrue(np.isnan(result["Calibration error@4 (JSD)"]))
        self.assertEqual(result["Calibration users"], 0)
        result = self.evaluator().evaluate(self.predictions.iloc[:0])
        self.assertEqual(result["Intra-list diversity@4"], 0)
        self.assertEqual(result["Catalogue coverage"], 0)
        self.assertTrue(np.isnan(result["Exposure Gini@4"]))
        self.assertEqual(result["Calibration users"], 0)


if __name__ == "__main__":
    unittest.main()
