"""Paired test-set NDCG inference for frozen MMR against its Most Popular base."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import mmr, most_popular
from src.data_loader import load_movies, load_ratings
from src.evaluation import evaluate_ranking
from src.statistical_analysis import paired_inference, per_user_ndcg, top_k_predictions


def compare_mmr_ndcg(pop_users, mmr_users, lambda_value, base_variant,
                     seed=42, permutations=20000, bootstraps=10000):
    """Pair identical user cohorts and estimate MMR-minus-base NDCG differences."""
    paired = (pop_users.rename(columns={"NDCG@10": "Popular_NDCG@10"})
              .merge(mmr_users.rename(columns={"NDCG@10": "MMR_NDCG@10"}),
                     on="UserID", how="inner", validate="one_to_one")
              .sort_values("UserID").reset_index(drop=True))
    if len(paired) != len(pop_users) or len(paired) != len(mmr_users):
        raise ValueError("MMR and Most Popular must have identical evaluable user cohorts")
    if not np.isfinite(paired[["Popular_NDCG@10", "MMR_NDCG@10"]].to_numpy()).all():
        raise ValueError("Per-user NDCG scores must be finite")
    paired["Difference_MMR_minus_Popular"] = paired["MMR_NDCG@10"] - paired["Popular_NDCG@10"]
    mean_diff, ci_low, ci_high, p_value = paired_inference(
        paired["Difference_MMR_minus_Popular"].to_numpy(),
        seed=seed, permutations=permutations, bootstraps=bootstraps,
    )
    summary = pd.DataFrame([{
        "Comparison": "Frozen MMR minus its frozen Most Popular base",
        "Lambda": lambda_value,
        "Base popularity variant": base_variant,
        "User_count": len(paired),
        "MMR_mean_NDCG@10": float(paired["MMR_NDCG@10"].mean()),
        "Popular_mean_NDCG@10": float(paired["Popular_NDCG@10"].mean()),
        "Mean_difference_MMR_minus_Popular": mean_diff,
        "Bootstrap_95pct_CI_low": ci_low,
        "Bootstrap_95pct_CI_high": ci_high,
        "Two_sided_paired_sign_flip_p": p_value,
        "Permutation_count": permutations,
        "Bootstrap_count": bootstraps,
        "Random_seed": seed,
    }])
    return paired, summary


def audit_saved_results(saved, lambda_value, base_variant, pop_macro, mmr_macro):
    """Reject stale results or results from a different frozen configuration."""
    variant = f"Base=Most Popular ({base_variant}); lambda={lambda_value}"
    pop_row = saved.loc[(saved["Model"] == "Most popular")
                        & (saved["Variant / settings"] == base_variant)]
    mmr_row = saved.loc[(saved["Model"] == "MMR")
                        & (saved["Variant / settings"] == variant)]
    if len(pop_row) != 1 or len(mmr_row) != 1:
        raise ValueError("Matching frozen Most Popular and MMR rows are required in results.csv. "
                         "Run final evaluation before statistical analysis.")
    if not (np.isclose(float(pop_row.iloc[0]["NDCG@10"]), pop_macro, atol=1e-9, rtol=0)
            and np.isclose(float(mmr_row.iloc[0]["NDCG@10"]), mmr_macro, atol=1e-9, rtol=0)):
        raise ValueError("Recomputed NDCG differs from saved test results. "
                         "Investigate or rerun final evaluation before using these statistics.")


def run_mmr_statistical_analysis(data_dir, results_dir, test_results_path=Path("results.csv")):
    """Read existing frozen choices; never tune lambda or rewrite model results."""
    data_dir, results_dir = Path(data_dir), Path(results_dir)
    config_path = results_dir / "frozen_test_config.json"
    if not config_path.exists():
        raise FileNotFoundError("Run final evaluation to freeze configurations before MMR statistics")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    cutoff, threshold = int(config["cutoff"]), int(config["relevance_threshold"])
    if cutoff != 10:
        raise ValueError("This analysis requires the project's cutoff=10")
    settings = config["mmr"]
    lambda_value = float(settings["lambda"])
    base_name = settings["base_popularity_variant"]
    variants = [v for v in config["popularity_variants"] if v["name"] == base_name]
    if len(variants) != 1:
        raise ValueError("The frozen MMR base must identify one popularity variant")
    base = variants[0]

    ratings, movies = load_ratings(data_dir), load_movies(data_dir)
    order = np.argsort(ratings["Timestamp"].to_numpy(), kind="stable")
    ordered = ratings.iloc[order].reset_index(drop=True)
    validation_end = int(len(ordered) * 0.80)
    history, test = ordered.iloc[:validation_end].copy(), ordered.iloc[validation_end:].copy()
    counts = history.groupby("UserID")["MovieID"].nunique()
    eligible = counts[counts >= int(config["minimum_history"])].index
    users = test.loc[test["UserID"].isin(eligible), "UserID"].unique()
    print(f"MMR paired analysis: frozen lambda={lambda_value}; base={base_name}", flush=True)
    popularity = most_popular.compute_popularity(
        history, movies["MovieID"], base["window_days"], base["min_rating"],
    )
    candidates = most_popular.generate_prediction_scores(users, history, popularity)
    pop_top = top_k_predictions(candidates, cutoff)
    mmr_top = mmr.mmr_recommendations(candidates, mmr.build_genre_vectors(movies),
                                     k=cutoff, lambda_=lambda_value)
    del candidates
    pop_users = per_user_ndcg(pop_top, test, history, users, cutoff, threshold)
    mmr_users = per_user_ndcg(mmr_top, test, history, users, cutoff, threshold)
    pop_macro = evaluate_ranking(pop_top, test, history, users, movies["MovieID"],
                                 cutoff=cutoff, relevance_threshold=threshold)["NDCG@10"]
    mmr_macro = evaluate_ranking(mmr_top, test, history, users, movies["MovieID"],
                                 cutoff=cutoff, relevance_threshold=threshold)["NDCG@10"]
    if not (np.isclose(pop_users["NDCG@10"].mean(), pop_macro, atol=1e-12, rtol=0)
            and np.isclose(mmr_users["NDCG@10"].mean(), mmr_macro, atol=1e-12, rtol=0)):
        raise AssertionError("Per-user NDCG must reproduce the shared ranking evaluator")
    audit_saved_results(pd.read_csv(test_results_path), lambda_value, base_name, pop_macro, mmr_macro)
    paired, summary = compare_mmr_ndcg(pop_users, mmr_users, lambda_value, base_name)
    # Write analysis outputs only after both configuration and result audits pass.
    paired.to_csv(results_dir / "mmr_statistical_per_user_ndcg.csv", index=False)
    summary.to_csv(results_dir / "mmr_statistical_paired_comparison.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ml-1m"))
    parser.add_argument("--results-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--test-results", type=Path, default=Path("results.csv"))
    args = parser.parse_args()
    run_mmr_statistical_analysis(args.data_dir, args.results_dir, args.test_results)


if __name__ == "__main__":
    main()
