import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.evaluation import evaluate_intra_list_diversity
from src.mmr import LAMBDA_VALUES, mmr_rerank, mmr_recommendations, mmr_recommendations_grid


class IntraListDiversityTests(unittest.TestCase):
    def setUp(self):
        self.genres = pd.DataFrame([[1, 0], [1, 0], [0, 1], [0, 0]],
                                   index=[1, 2, 3, 4])
        self.history = pd.DataFrame({"UserID": [10], "MovieID": [99], "Rating": [5]})
        self.held_out = pd.DataFrame({"UserID": [10], "MovieID": [3], "Rating": [5]})

    def diversity(self, predictions, held_out=None, users=(10,), cutoff=10):
        return evaluate_intra_list_diversity(
            predictions, self.held_out if held_out is None else held_out,
            self.history, users, self.genres, cutoff=cutoff,
        )[f"Intra-list diversity@{cutoff}"]

    def test_unordered_pairs_have_known_cosine_distances(self):
        predictions = pd.DataFrame({"UserID": [10] * 3, "MovieID": [1, 2, 3],
                                    "Prediction": [3, 2, 1]})
        # The three unordered distances are 0, 1, and 1.
        self.assertAlmostEqual(self.diversity(predictions), 2 / 3)
        self.assertEqual(self.diversity(predictions, cutoff=2), 0)

    def test_cohort_matches_accuracy_and_empty_lists_count_zero(self):
        predictions = pd.DataFrame({"UserID": [10, 10, 20, 20, 30, 30],
                                    "MovieID": [1, 3, 1, 3, 1, 3],
                                    "Prediction": [2, 1, 2, 1, 2, 1]})
        held_out = pd.DataFrame({"UserID": [10, 20, 30, 40],
                                "MovieID": [3, 3, 99, 3], "Rating": [5, 2, 5, 5]})
        history = pd.concat([self.history, pd.DataFrame(
            {"UserID": [30], "MovieID": [99], "Rating": [5]})])
        result = evaluate_intra_list_diversity(
            predictions, held_out, history, [10, 20, 30, 40], self.genres,
        )
        # User 20 has no relevant item, 30 has only a seen positive; both excluded.
        # User 10 has diversity 1, eligible user 40 has no list and diversity 0.
        self.assertEqual(result["Intra-list diversity@10"], 0.5)

    def test_singletons_zero_vectors_and_no_eligible_users(self):
        predictions = pd.DataFrame({"UserID": [10], "MovieID": [1], "Prediction": [1]})
        self.assertEqual(self.diversity(predictions), 0)
        predictions = pd.DataFrame({"UserID": [10, 10], "MovieID": [1, 4],
                                    "Prediction": [2, 1]})
        self.assertEqual(self.diversity(predictions), 1)
        self.assertTrue(np.isnan(self.diversity(predictions, users=[20])))

    def test_lambda_one_preserves_popularity_order_including_ties(self):
        candidates = pd.DataFrame({"MovieID": [3, 2, 1, 4], "Prediction": [0, 2, 2, 0]})
        ranked = mmr_rerank(candidates, self.genres, k=4, lambda_=1)
        self.assertEqual(ranked["MovieID"].tolist(), [1, 2, 3, 4])


class LambdaGridTests(unittest.TestCase):
    def test_cached_grid_matches_scalar_rankings_at_every_lambda(self):
        rng = np.random.default_rng(42)
        genres = pd.DataFrame(rng.integers(0, 2, (80, 18)), index=np.arange(80))
        genres.iloc[0:2] = 0
        genres.iloc[3] = genres.iloc[2]  # Duplicate genre patterns.
        predictions = pd.DataFrame({
            "UserID": np.repeat([10, 20], 80), "MovieID": np.tile(genres.index, 2),
            "Prediction": rng.integers(-1, 10, 160).astype(float),
        })
        predictions.loc[5, "Prediction"] = np.nan
        predictions = pd.concat([predictions, predictions.iloc[:3]], ignore_index=True)
        predictions = predictions.sample(frac=1, random_state=42)
        grid = mmr_recommendations_grid(predictions, genres, k=7)
        self.assertEqual(len(grid), 101)
        for value, actual in grid.items():
            expected = mmr_recommendations(predictions, genres, k=7, lambda_=value)
            pd.testing.assert_frame_equal(actual, expected[actual.columns], check_dtype=False)

    def test_grid_handles_short_lists_and_equal_scores(self):
        genres = pd.DataFrame([[1, 0], [0, 1]], index=[1, 2])
        predictions = pd.DataFrame({"UserID": [1, 1, 2], "MovieID": [2, 1, 1],
                                    "Prediction": [0, 0, 0]})
        grid = mmr_recommendations_grid(predictions, genres)
        for value, actual in grid.items():
            expected = mmr_recommendations(predictions, genres, lambda_=value)
            pd.testing.assert_frame_equal(actual, expected[actual.columns], check_dtype=False)

    def test_selector_requires_full_fine_grid_and_breaks_ties_by_larger_lambda(self):
        from src.final_evaluation import select_mmr_configuration
        results = pd.DataFrame({
            "Lambda": LAMBDA_VALUES, "NDCG@10": 0.1,
            "Base popularity variant": "All training history; count ratings>=4",
        })
        results.loc[results["Lambda"].isin([0.91, 0.92]), "NDCG@10"] = 0.2
        with TemporaryDirectory() as directory:
            path = Path(directory) / "mmr_validation_results.csv"
            results.to_csv(path, index=False)
            self.assertEqual(select_mmr_configuration(Path(directory))["lambda"], 0.92)
            results.iloc[::10].to_csv(path, index=False)
            with self.assertRaises(ValueError):
                select_mmr_configuration(Path(directory))


if __name__ == "__main__":
    unittest.main()
