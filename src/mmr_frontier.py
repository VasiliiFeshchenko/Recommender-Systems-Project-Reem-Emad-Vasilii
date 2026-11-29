"""Validation accuracy-diversity sweep, shared by run_all and the standalone CLI."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src import mmr, most_popular
from src.data_loader import load_movies, load_ratings
from src.evaluation import BeyondAccuracyEvaluator, evaluate_ranking
from src.item_based_kNN import get_target_users


def plot_frontier(results, figures_dir):
    """Plot all measured operating points and their non-dominated frontier."""
    points = results.sort_values("Lambda", kind="stable")
    x = points["Intra-list diversity@10"].to_numpy()
    y = points["NDCG@10"].to_numpy()
    # Both axes are maximized. Dominated points remain visible in the sweep.
    efficient = np.array([
        not np.any((x >= xi) & (y >= yi) & ((x > xi) | (y > yi)))
        for xi, yi in zip(x, y)
    ])
    fig = Figure(figsize=(10, 6), layout="constrained")
    ax = fig.subplots()
    ax.plot(x, y, color="#94a3b8", linewidth=1.5, zorder=1,
            label="Lambda sweep")
    dots = ax.scatter(x, y, c=points["Lambda"], cmap="viridis", s=24, zorder=3)
    fig.colorbar(dots, ax=ax, label="λ (relevance weight)")
    frontier = points.loc[efficient].sort_values("Intra-list diversity@10")
    ax.plot(frontier["Intra-list diversity@10"], frontier["NDCG@10"],
            "--", color="#0f766e", linewidth=2, label="Pareto frontier", zorder=2)
    low_lambda_offsets = {0.0: (-85, -25), 0.1: (-85, 15),
                          0.2: (16, 38), 0.3: (16, -2)}
    best = points.sort_values(["NDCG@10", "Lambda"], ascending=[False, False]).iloc[0]
    for xi, yi, value in zip(x, y, points["Lambda"]):
        # Label deciles and the selected point; 101 labels would obscure the curve.
        decile = np.isclose(value * 10, round(value * 10))
        if not decile and value != best["Lambda"]:
            continue
        # Spread labels around the nearly coincident low-lambda points.
        offset = low_lambda_offsets.get(round(float(value), 2), (8, -16))
        if not decile:
            offset = (10, 16)
        ax.annotate(f"λ={value:.1f}" if decile else f"λ={value:.2f}", (xi, yi), xytext=offset,
                    textcoords="offset points", fontsize=9,
                    arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.6})
    baseline = points.loc[points["Lambda"] == 1.0].iloc[0]
    ax.scatter(baseline["Intra-list diversity@10"], baseline["NDCG@10"],
               marker="s", facecolors="none", edgecolors="#334155", s=130,
               linewidths=1.5, label="Most Popular (λ=1)", zorder=4)
    ax.scatter(best["Intra-list diversity@10"], best["NDCG@10"],
               marker="*", color="#d97706", s=200, zorder=5,
               label=f"Best validation NDCG (λ={best['Lambda']:.2f})")
    ax.set(title="Most Popular + MMR: accuracy–diversity trade-off",
           xlabel="Intra-list diversity@10 (mean pairwise genre cosine distance)",
           ylabel="Validation NDCG@10")
    ax.set_title(ax.get_title(), fontsize=15, pad=14)
    ax.grid(alpha=0.18)
    ax.margins(x=0.14, y=0.18)
    ax.legend(loc="best", fontsize=9)
    fig.supxlabel(f"{len(points)} lambda values • Validation only • Higher is better on both axes",
                  fontsize=10, color="#475569")
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(figures_dir / f"mmr_accuracy_diversity_frontier.{extension}", dpi=200)


def plot_beyond_accuracy(results, figures_dir):
    """Show each Track A metric across the intervention strength."""
    points = results.sort_values("Lambda")
    best = points.sort_values(["NDCG@10", "Lambda"], ascending=[False, False]).iloc[0]
    fig = Figure(figsize=(11, 7), layout="constrained")
    axes = fig.subplots(2, 2).ravel()
    panels = [
        ("Intra-list diversity@10", "Genre diversity (higher is better)", False),
        ("Catalogue coverage", "Catalogue coverage (higher is better)", True),
        ("Exposure Gini@10", "Exposure Gini (lower is better)", False),
        ("Calibration error@10 (JSD)", "Genre calibration error (lower is better)", False),
    ]
    for ax, (column, title, percent) in zip(axes, panels):
        y = points[column] * (100 if percent else 1)
        ax.plot(points["Lambda"], y, color="#2563eb", linewidth=2)
        ax.axvline(best["Lambda"], color="#d97706", linestyle="--", linewidth=1.2)
        ax.set(title=title, xlabel="λ (relevance weight)",
               ylabel="Catalogue (%)" if percent else column)
        ax.grid(alpha=0.18)
    fig.suptitle("Most Popular + MMR: beyond-accuracy metrics", fontsize=16)
    fig.supxlabel(f"Validation only • Dashed line: best NDCG at λ={best['Lambda']:.2f} • "
                  "Calibration: base-2 Jensen–Shannon divergence", fontsize=10, color="#475569")
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(figures_dir / f"mmr_beyond_accuracy_metrics.{extension}", dpi=200)


def run_mmr_validation(train, validation, movies, target_users, base_variant, results_dir):
    """Evaluate the shared 101-point grid without using the test set for selection."""
    started = perf_counter()
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    genre_vectors = mmr.build_genre_vectors(movies)
    # Candidates and genre features do not change with lambda; calculate once.
    popularity = most_popular.compute_popularity(
        train, movies["MovieID"], window_days=base_variant["window_days"],
        min_rating=base_variant["min_rating"],
    )
    candidates = most_popular.generate_prediction_scores(target_users, train, popularity)
    beyond_accuracy = BeyondAccuracyEvaluator(
        validation, train, target_users, movies["MovieID"], genre_vectors,
    )
    print(f"Generating {len(mmr.LAMBDA_VALUES)} MMR variants using cached genre similarities...",
          flush=True)
    predictions_grid = mmr.mmr_recommendations_grid(candidates, genre_vectors)
    print(f"Recommendations generated in {perf_counter() - started:.1f}s.", flush=True)
    rows = []
    for value, predictions in predictions_grid.items():
        print(f"Evaluating MMR lambda={value:.2f}...", flush=True)
        metrics = evaluate_ranking(
            predictions, validation, train, target_users, movies["MovieID"],
            cutoff=10, relevance_threshold=4,
        )
        metrics.update(beyond_accuracy.evaluate(predictions))
        rows.append({"Model": "MMR", "Lambda": value,
                     "Base popularity variant": base_variant["name"], **metrics})
        results = pd.DataFrame(rows)
        results.to_csv(results_dir / "mmr_validation_results.csv", index=False)
        print(metrics, flush=True)
    plot_frontier(results, results_dir / "figures")
    plot_beyond_accuracy(results, results_dir / "figures")
    best = results.sort_values(["NDCG@10", "Lambda"], ascending=[False, False]).iloc[0]
    print(f"Best validation configuration: lambda={best['Lambda']:.2f}", flush=True)
    print(f"MMR sweep and plots completed in {perf_counter() - started:.1f}s.", flush=True)
    print("Saved MMR validation results and accuracy-diversity frontier. Test set untouched.",
          flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ml-1m"))
    parser.add_argument("--results-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    ratings = load_ratings(args.data_dir)
    movies = load_movies(args.data_dir)
    order = np.argsort(ratings["Timestamp"].to_numpy(), kind="stable")
    ordered = ratings.iloc[order].reset_index(drop=True)
    train = ordered.iloc[:int(len(ordered) * 0.70)].copy()
    validation = ordered.iloc[int(len(ordered) * 0.70):int(len(ordered) * 0.80)].copy()
    target_users = get_target_users(validation, train)
    # Re-select the base on validation so this command also works from a clean checkout.
    best_variant, best_ndcg = None, -np.inf
    for window_name, window_days in most_popular.POPULARITY_WINDOWS:
        for threshold in most_popular.RATING_THRESHOLDS:
            popularity = most_popular.compute_popularity(
                train, movies["MovieID"], window_days=window_days, min_rating=threshold,
            )
            predictions = most_popular.generate_prediction_scores(target_users, train, popularity)
            metrics = evaluate_ranking(
                predictions, validation, train, target_users, movies["MovieID"],
            )
            if metrics["NDCG@10"] > best_ndcg:
                best_ndcg = metrics["NDCG@10"]
                best_variant = {"name": f"{window_name}; count ratings>={threshold}",
                                "window_days": window_days, "min_rating": threshold}
    if best_variant is None:
        raise ValueError("No evaluable validation users; cannot select a popularity base.")
    print(f"MMR base: {best_variant['name']}", flush=True)
    run_mmr_validation(train, validation, movies, target_users, best_variant, args.results_dir)


if __name__ == "__main__":
    main()
