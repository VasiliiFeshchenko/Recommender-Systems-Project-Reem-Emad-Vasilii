import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.mmr_statistical_analysis import (audit_saved_results, compare_mmr_ndcg,
                                         run_mmr_statistical_analysis)


BASE = "All training history; count ratings>=4"


class PairedMMRTests(unittest.TestCase):
    def test_pairing_uses_user_ids_and_is_reproducible(self):
        baseline = pd.DataFrame({"UserID": [3, 1, 2], "NDCG@10": [0.2, 0.8, 0.5]})
        intervention = pd.DataFrame({"UserID": [2, 3, 1], "NDCG@10": [0.7, 0.1, 0.9]})
        paired, summary = compare_mmr_ndcg(baseline, intervention, 0.93, BASE,
                                           permutations=1000, bootstraps=1000)
        np.testing.assert_allclose(paired["Difference_MMR_minus_Popular"], [0.1, 0.2, -0.1])
        self.assertAlmostEqual(summary.iloc[0]["Mean_difference_MMR_minus_Popular"], 1 / 15)
        _, repeated = compare_mmr_ndcg(baseline, intervention, 0.93, BASE,
                                       permutations=1000, bootstraps=1000)
        pd.testing.assert_frame_equal(summary, repeated)

    def test_identical_scores_have_zero_interval_and_p_one(self):
        scores = pd.DataFrame({"UserID": [1, 2, 3], "NDCG@10": [0.1, 0.7, 0]})
        _, summary = compare_mmr_ndcg(scores, scores, 1.0, BASE,
                                      permutations=500, bootstraps=500)
        row = summary.iloc[0]
        self.assertEqual(row["Mean_difference_MMR_minus_Popular"], 0)
        self.assertEqual(row["Bootstrap_95pct_CI_low"], 0)
        self.assertEqual(row["Bootstrap_95pct_CI_high"], 0)
        self.assertEqual(row["Two_sided_paired_sign_flip_p"], 1)

    def test_different_user_cohorts_cannot_be_silently_intersected(self):
        baseline = pd.DataFrame({"UserID": [1, 2], "NDCG@10": [0.1, 0.2]})
        different = pd.DataFrame({"UserID": [1, 3], "NDCG@10": [0.1, 0.2]})
        with self.assertRaises(ValueError):
            compare_mmr_ndcg(baseline, different, 0.93, BASE)

    def test_audit_rejects_other_lambda_or_stale_saved_scores(self):
        saved = pd.DataFrame({
            "Model": ["Most popular", "MMR"],
            "Variant / settings": [BASE, f"Base=Most Popular ({BASE}); lambda=0.93"],
            "NDCG@10": [0.2, 0.3],
        })
        audit_saved_results(saved, 0.93, BASE, 0.2, 0.3)
        with self.assertRaises(ValueError):
            audit_saved_results(saved, 0.90, BASE, 0.2, 0.3)
        with self.assertRaises(ValueError):
            audit_saved_results(saved, 0.93, BASE, 0.2, 0.4)

    def test_fixture_run_writes_only_analysis_and_uses_frozen_choice(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data, outputs = root / "data", root / "outputs"
            data.mkdir()
            outputs.mkdir()
            history = [f"{user}::{movie}::5::{offset + movie}"
                       for user, offset in [(1, 0), (2, 4)] for movie in range(1, 5)]
            (data / "ratings.dat").write_text("\n".join(history + ["1::5::5::9", "2::6::5::10"]),
                                              encoding="utf-8")
            (data / "movies.dat").write_text("\n".join(
                f"{i}::Movie {i} (2000)::{genre}" for i, genre in enumerate(
                    ["Action", "Drama", "Comedy", "Thriller", "Action", "Drama"], 1)),
                encoding="utf-8")
            config = {"cutoff": 10, "relevance_threshold": 4, "minimum_history": 1,
                      "mmr": {"lambda": 0.93, "base_popularity_variant": BASE},
                      "popularity_variants": [{"name": BASE, "window_days": None, "min_rating": 4}]}
            config_path = outputs / "frozen_test_config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            validation_path = outputs / "mmr_validation_results.csv"
            validation_path.write_text("Lambda,NDCG@10\n0.1,1.0\n", encoding="utf-8")
            mean = (1 + 1 / np.log2(3)) / 2
            saved_path = root / "results.csv"
            pd.DataFrame({"Model": ["Most popular", "MMR"],
                          "Variant / settings": [BASE, f"Base=Most Popular ({BASE}); lambda=0.93"],
                          "NDCG@10": [mean, mean]}).to_csv(saved_path, index=False)
            before = {p: p.read_bytes() for p in [config_path, validation_path, saved_path]}
            with contextlib.redirect_stdout(io.StringIO()):
                summary = run_mmr_statistical_analysis(data, outputs, saved_path)
            self.assertEqual(summary.iloc[0]["Lambda"], 0.93)
            self.assertEqual(summary.iloc[0]["User_count"], 2)
            self.assertAlmostEqual(summary.iloc[0]["MMR_mean_NDCG@10"], mean)
            self.assertEqual(summary.iloc[0]["Two_sided_paired_sign_flip_p"], 1)
            for path, content in before.items():
                self.assertEqual(path.read_bytes(), content)
            self.assertTrue((outputs / "mmr_statistical_per_user_ndcg.csv").exists())
            self.assertTrue((outputs / "mmr_statistical_paired_comparison.csv").exists())


class TestOnlyRefreshTests(unittest.TestCase):
    def test_refresh_flag_is_forwarded_before_statistical_analysis(self):
        ratings = pd.DataFrame({"UserID": [1] * 10, "MovieID": np.arange(10),
                                "Rating": [5] * 10, "Timestamp": np.arange(10)})
        with (patch.object(sys, "argv", ["run_all.py", "--test-only", "--refresh-config"]),
              patch("src.data_loader.load_ratings", return_value=ratings),
              patch("src.data_loader.load_movies", return_value=pd.DataFrame()),
              patch("src.data_loader.load_users", return_value=pd.DataFrame()),
              patch("src.final_evaluation.run_final_evaluation") as final,
              patch("src.mmr_statistical_analysis.run_mmr_statistical_analysis") as stats,
              self.assertRaises(SystemExit) as stopped):
            runpy.run_path(str(Path(__file__).resolve().parents[1] / "run_all.py"), run_name="__main__")
        self.assertEqual(stopped.exception.code, 0)
        self.assertTrue(final.call_args.kwargs["refresh_config"])
        stats.assert_called_once_with(Path("data/ml-1m"), Path("outputs"))


if __name__ == "__main__":
    unittest.main()
