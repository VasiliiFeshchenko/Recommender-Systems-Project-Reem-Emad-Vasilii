# Recommender Systems Project

Tampere University - DATA.ML.360

## Dataset
MovieLens 1M dataset from GroupLens.

## Download and Setup

Download the MovieLens 1M dataset from https://grouplens.org/datasets/movielens/1m/

Extract the downloaded ZIP file.

Create a folder named data in the project directory if it does not already exist.

Place the extracted ml-1m folder inside data.

The required files should be located at:

data/ml-1m/ratings.dat

data/ml-1m/movies.dat

data/ml-1m/users.dat

The original dataset is not included in this repository.

## Requirements

- Python 3.10.19
- pandas 2.3.3
- NumPy 1.26.4
- Matplotlib 3.10.8
- Seaborn 0.13.2
- scipy 1.15.3
- scikit-learn 1.7.2
- contourpy 1.3.2
- scikit-surprise==1.1.5

The full dependency list is pinned in requirements.txt.

## Setup

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the complete project

From the project root directory, run the full pipeline with one command:

```bash
python run_all.py --data-dir data/ml-1m
```
If the dataset is stored elsewhere, replace data/ml-1m with the actual dataset folder path.

The script performs data quality checks, calculates EDA statistics, and saves four visualizations in outputs/figures/.

The project implements and evaluates five recommendation approaches:

Item-based kNN: Uses Cosine, Pearson, and Jaccard similarities with different numbers of neighbours.

Most Popular: Evaluates popularity variants using different time windows (30 days, 90 days, or all history) and rating thresholds (ratings ≥3, ≥4, or ≥5).

User-based kNN: Uses user similarity with Cosine, Pearson, and Jaccard similarities.

Matrix Factorization (SVD): Uses the Surprise library to train and tune a matrix factorization model.

Content-based Filtering: Uses movie genres and release years to build movie features and user profiles.

Hyperparameters are selected using validation NDCG@10. The selected configurations are then frozen, models are refitted using training and validation data, and final performance is evaluated on the test set.

The evaluation metrics are Precision@10, Recall@10, NDCG@10, and catalogue coverage. Ratings ≥4 are considered relevant.


The EDA notebook is available in 01_Data_Exploration.ipynb.

## Optional: run individual stages

Run only EDA and training/validation, leaving the test set unevaluated:

```bash
python run_all.py --data-dir data/ml-1m --validation-only
```

After validation, run only the final refit and test evaluation using saved choices/results:

```bash
python run_all.py --data-dir data/ml-1m --test-only
```

These optional stage flags are mutually exclusive.

To refresh every frozen choice from the saved validation CSVs before final
evaluation (including the MMR lambda), use:

```bash
python run_all.py --data-dir data/ml-1m --test-only --refresh-config
```

The full command without stage flags already refreshes all choices automatically.
`--test-only` without `--refresh-config` deliberately reuses the existing frozen
configuration. Both test-only commands also run the Part 3 MMR paired analysis
after saving the final test results.

To test the operation of our code wee recommend running --test-only on outputs/frozen_test_config.json data that is already computed by us and uploaded on github. The reason for this is simple -- the validation stage can take 10-20 minutes to run. 

## Part 3 accuracy-diversity frontier

The complete run (and `--validation-only`) also evaluates Most Popular + MMR
at 101 lambda values from 0.00 to 1.00 (step 0.01) and plots validation NDCG@10 against
intra-list diversity@10. To regenerate only this experiment and its figures:

```bash
python -m src.mmr_frontier --data-dir data/ml-1m
```

This command re-selects the popularity base on validation using the existing
nine-variant search, then runs MMR with the same chronological split, full unseen
catalogue, and evaluation cohort as the main pipeline. It does not evaluate the
test set or update the frozen test configuration.

Intra-list diversity@10 is the mean of `1 - cosine_similarity` over all unordered
pairs of genre vectors in each user's top-10 list, averaged equally across users.
Like accuracy and coverage, it includes only target users with at least one
relevant unseen validation movie (rating >=4 and training history >=5).
Lists shorter than two movies receive diversity zero. Missing genre vectors have
cosine similarity zero, matching the MMR convention. Higher diversity values mean
less genre overlap within a list; this metric does not measure calibration or Gini.

The same sweep also reports:

- **Exposure Gini@10:** Gini over unweighted top-10 recommendation counts across
  the full catalogue, including movies with zero recommendations. This follows
  Lecture 5.1's recommendation-frequency definition. Equal exposure gives 0;
  exposure concentrated on one of n movies gives `(n-1)/n`. No position discount
  or finite-catalogue rescaling is applied. Lower values mean less concentrated
  exposure; zero total exposure is undefined (NaN).
- **Calibration error@10 (JSD):** mean base-2 Jensen-Shannon divergence between
  each user's liked-history genre distribution and their top-10 genre
  distribution. History uses distinct movies rated >=4 in training only; final
  test evaluation uses training plus validation history. Each movie contributes
  one unit divided equally among its genres, so multi-genre movies are not
  overweighted. Distributions are normalized; zero terms contribute zero without
  smoothing. Identical distributions give 0 and disjoint distributions give 1.
  Lower is better. This measures genre preference calibration, not rating-score
  probability calibration.

All metrics use the accuracy evaluation cohort. Calibration alone omits users
without liked history with genre metadata or without genre-bearing
recommendations; `Evaluated users` and `Calibration users` record the denominators.
Zero genre vectors contribute no genre mass to calibration. Empty recommendation
lists contribute zero ILD and exposure, and have undefined calibration.

Outputs:

- `outputs/mmr_validation_results.csv`: ranking metrics, ILD, exposure Gini,
  calibration error, and evaluation user counts at every lambda.
- `outputs/figures/mmr_accuracy_diversity_frontier.png`: labelled sweep and Pareto frontier.
- `outputs/figures/mmr_accuracy_diversity_frontier.svg`: vector version of the same figure.
- `outputs/figures/mmr_beyond_accuracy_metrics.png` and `.svg`: all four Track A
  metrics plotted against lambda.
- `outputs/mmr_test_beyond_accuracy.csv`: produced by the complete pipeline or
  `--test-only`, comparing the frozen MMR choice with its Most Popular base on
  test. The mandatory `results.csv` columns are preserved.

The figure identifies the unmodified popularity baseline (lambda=1) and the
highest-validation-NDCG configuration. Both accuracy and diversity are maximized
when identifying Pareto points. Lambda selection remains based on validation
NDCG@10, with larger lambda preferred on ties.

The sweep caches cosine similarities between distinct genre patterns, prepares
each user's candidates once, and evaluates lambda values together. This avoids
repeating the full recommendation calculation 101 times. The figure colours all
101 points by lambda and labels deciles plus the best validation configuration.
The shared grid is defined in `src/mmr.py` and checked by final model selection.
The standalone command leaves the existing frozen test choice and final test
results as they were; a complete pipeline run selects and freezes the new winner.

### Final MMR operating point and statistical comparison

The final operating point is selected by validation NDCG@10, preferring larger
lambda on ties. The saved 101-point validation sweep currently selects lambda
0.93. This value is data-selected rather than hard-coded: a complete run or
`--test-only --refresh-config` re-selects all settings from validation and writes
`outputs/frozen_test_config.json` before evaluating the test set.

The full pipeline also runs a separate Part 3 comparison of the frozen MMR
configuration against its exact Most Popular base. It uses paired per-user
NDCG@10 differences on the test set, a 95% percentile bootstrap confidence
interval (10,000 paired user resamples), and a two-sided Monte Carlo sign-flip
test (20,000 permutations). The random seed is 42. The comparison is for the
single frozen operating point; it does not select lambda using test scores.
Intervals describe variation across evaluated users, conditional on the frozen
models and split.

To rerun only this analysis after final evaluation:

```bash
python -m src.mmr_statistical_analysis --data-dir data/ml-1m
```

The analysis reads the existing frozen configuration and checks that recomputed
means match its corresponding `results.csv` rows before writing:

- `outputs/mmr_statistical_per_user_ndcg.csv`: paired user scores and MMR-minus-base differences.
- `outputs/mmr_statistical_paired_comparison.csv`: means, mean difference, 95% CI, p-value, lambda, base settings, seed and resampling counts.

It leaves frozen settings, model results, and the existing Part 2 statistical
comparison unchanged. The standalone analysis requires matching final test
results; it does not refresh settings on its own.

## Saved results

TThe complete run saves fresh validation-selected settings in outputs/frozen_test_config.json before test evaluation, replacing any previous frozen settings. The test-only command reuses this file if it exists; otherwise, it selects and freezes settings from the saved validation results.

Metrics are Precision@10, Recall@10, NDCG@10, and catalogue coverage; ratings ≥4 are considered relevant.

Saved results can be inspected without rerunning the time-consuming experiments:

- results.csv: Final test metrics.

- outputs/knn_validation_results.csv: Item-based kNN validation comparison.

- outputs/popularity_validation_results.csv: Popularity validation comparison.

- outputs/user_knn_validation_results.csv: User-based kNN validation comparison.

- outputs/content_based_validation_results.csv: Content-based validation comparison.

- outputs/MF_SVD_validation_results.csv: Matrix factorization validation comparison.

## Temporal Data Split

The project uses a chronological split of the MovieLens 1M ratings based on their timestamps. Before splitting, the ratings are sorted from earliest to latest to preserve temporal order.

The dataset is divided into three subsets:

Training set (70%): 700,146 ratings.

Validation set (10%): 100,021 ratings.

Test set (20%): 200,042 ratings.

The split is implemented in run_all.py. The script reports the number of ratings and date range for each subset and checks that the ratings are ordered chronologically.

This split provides separate datasets for model training, validation, and final testing while respecting the temporal order of the ratings.

# EDA Updates

The exploratory data analysis (EDA) pipeline includes monthly rating activity analysis and visualization.

The monthly activity calculation and plotting were updated to group ratings by month and convert monthly periods to timestamps for plotting. The script saves the generated EDA figures in outputs/figures/.

The EDA visualizations include:

movie_long_tail.png: Distribution of ratings across movies.

user_long_tail.png: Distribution of rating activity across users.

rating_distribution.png: Distribution of ratings from 1 to 5.

monthly_activity.png: Monthly rating activity over time.

Part 2: Additional Recommendation Models

Part 2 extends the initial recommendation experiments by implementing three additional recommendation approaches alongside the original item-based kNN and Most Popular baselines.

User-based kNN

A user-based collaborative filtering model was implemented using user similarity. Cosine, Pearson, and Jaccard similarity measures were evaluated with different neighbourhood sizes.

Matrix Factorization (SVD)

Matrix Factorization was implemented using the Surprise library. Different hyperparameter configurations were evaluated, including the number of latent factors, training epochs, learning rate, and regularization.

Content-based Filtering

A content-based recommendation model was implemented using movie genres and release years. Movie features are used to construct user profiles and generate recommendations based on content similarity.

A## Additional Experiments and Analysis

The project also includes additional experiments to investigate recommendation quality and model behaviour.

- **Statistical Analysis:** Paired permutation testing and bootstrap confidence intervals are used to compare recommendation performance.

- **Disaggregated Analysis:** Model performance is examined across different user activity groups and early versus late test periods.

- **Sparsity Ablation:** The effect of reducing training interactions is investigated using 100%, 50%, and 20% of the available training data.

- **Equal-budget Sensitivity Analysis:** Hyperparameter search sensitivity is examined under equal search budgets.

The corresponding results are saved in the outputs/ directory.

## Final Test Results

The final test evaluation in the project report compares all five recommendation approaches.

| Model | Precision@10 | Recall@10 | NDCG@10 | Catalogue Coverage |
|---|---:|---:|---:|---:|
| Item-based kNN | 0.04695 | 0.01213 | 0.04778 | 22.97% |
| Most Popular | 0.20996 | 0.05412 | 0.22644 | 3.32% |
| User-based kNN | 0.05377 | 0.01344 | 0.05537 | 39.17% |
| Matrix Factorization (SVD) | 0.12899 | 0.03494 | 0.14133 | 16.77% |
| Content-based Filtering | 0.02576 | 0.00685 | 0.02950 | 33.43% |

These results show that Most Popular achieved the highest ranking performance, while User-based kNN achieved the highest catalogue coverage among the evaluated models.

## Part 3: Beyond Accuracy – Track A

For Part 3, we selected **Track A: Diversity and Popularity Bias**, following the project instructions. We used the best-performing Part 2 model, **Most Popular**, as the base recommender and implemented **Maximal Marginal Relevance (MMR)** as the re-ranking intervention.

### MMR Implementation

The implementation is available in `src/mmr.py`.

Each movie is represented by a binary vector based on the 18 MovieLens genres. **Cosine similarity** is used to measure similarity between movie genre vectors.

MMR combines recommendation relevance with dissimilarity from items already selected:

\[
MMR(i) = \lambda Rel(i) - (1-\lambda)
\max_{j \in S} Sim(i,j)
\]

where:

- `Rel(i)` is the normalized relevance score from the Most Popular model.
- `Sim(i,j)` is the cosine similarity between two movie genre vectors.
- `S` is the set of movies already selected.
- `λ` controls the balance between relevance and diversity.

The implementation uses a greedy re-ranking process and excludes movies that users have already rated.

### Validation Parameter Sweep

We evaluated 11 values of `λ`, from `0.0` to `1.0` in increments of `0.1`, using the validation set.

The selected value was **`λ = 0.9`**, which achieved the highest validation NDCG@10 of **0.1749**. This configuration was frozen before the final test evaluation.

Validation results are saved in `outputs/mmr_validation_results.csv`.



The final evaluation refitted the selected configuration using the combined training and validation data. The MMR model used `λ = 0.9` and the Most Popular configuration based on all training history with ratings ≥4.

| Model | Precision@10 | Recall@10 | NDCG@10 | Catalogue Coverage |
|:--|--:|--:|--:|--:|
| MMR (`λ = 0.9`) | 0.21050 | 0.05448 | **0.22811** | 3.37% |
| Most Popular (all history, ≥4) | 0.20996 | 0.05412 | 0.22644 | 3.32% |

MMR achieved slightly higher Precision@10, Recall@10, NDCG@10, and catalogue coverage than its corresponding Most Popular baseline.

Across the validation sweep, higher values of `λ` generally resulted in higher NDCG@10 and lower catalogue coverage. The final parameter was selected using validation NDCG@10.

**Metrics reported:** Precision@10, Recall@10, NDCG@10, and catalogue coverage. Intra-list diversity (ILD), Gini index, and calibration error were not calculated in the current implementation.

###  Comparison of Recommendation Models

The following table compares the five Part 2 models and the Part 3 MMR extension on the test set.

| Model | Precision@10 | Recall@10 | NDCG@10 | Catalogue Coverage |
|:--|--:|--:|--:|--:|
| Item-based kNN | 0.04695 | 0.01214 | 0.04781 | 23.05% |
| Most Popular | 0.20996 | 0.05412 | 0.22644 | 3.32% |
| User-based kNN | 0.05377 | 0.01344 | 0.05538 | 39.17% |
| Matrix Factorization (SVD) | 0.12900 | 0.03494 | 0.14133 | 16.77% |
| Content-based Filtering | 0.02576 | 0.00685 | 0.02950 | 33.43% |
| MMR (`λ = 0.9`) | **0.21050** | **0.05448** | **0.22811** | 3.37% |

MMR achieved the highest NDCG@10 among the evaluated models, with a small improvement over its corresponding Most Popular baseline. User-based kNN achieved the highest catalogue coverage.

## Project Structure

```text
Recommender-Systems-Project/
├── README.md
├── requirements.txt
├── config.json
├── run_all.py
├── 01_Data_Exploration.ipynb
├── .gitignore
├── results.csv
│
├── src/
│   ├── data_loader.py
│   ├── eda.py
│   ├── services.py
│   ├── evaluation.py
│   ├── most_popular.py
│   ├── item_based_kNN.py
│   ├── user_based_kNN.py
│   ├── matrix_factorization.py
│   ├── content_based.py
│   ├── final_evaluation.py
│   ├── statistical_analysis.py
│   ├── disaggregated_analysis.py
│   ├── sparsity_ablation.py
│   └── equal_budget_sensitivity.py
│
├── outputs/
│   ├── frozen_test_config.json
│   ├── popularity_validation_results.csv
│   ├── knn_validation_results.csv
│   ├── user_knn_validation_results.csv
│   ├── content_based_validation_results.csv
│   ├── MF_SVD_validation_results.csv
│   ├── statistical_paired_comparison.csv
│   ├── statistical_per_user_ndcg.csv
│   ├── disaggregated_results.csv
│   ├── sparsity_ablation_results.csv
│   ├── equal_budget_sensitivity.csv
│   └── figures/
│       ├── movie_long_tail.png
│       ├── user_long_tail.png
│       ├── rating_distribution.png
│       └── monthly_activity.png
│
├── reports/
│   ├── Recommender_Systems_Report.docx
│   └── Results_Group4.xlsx
│
└── data/
    └── ml-1m/
        ├── ratings.dat
        ├── movies.dat
        └── users.dat
```

Project Report

The final project report is available in:

reports/Recommender_Systems_Report.docx

The official course results workbook is available in:

reports/Results_Group4.xlsx
