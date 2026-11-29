import numpy as np
import pandas as pd


def exposure_gini(counts):
    """Gini of item recommendation counts, including zero-exposure items.

    No rank discount or finite-catalogue rescaling: equality is zero and one
    exposed item among n items gives (n-1)/n. Zero total exposure is undefined.
    """
    values = np.asarray(counts, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Exposure counts must be a finite nonnegative vector")
    if not len(values) or values.sum() == 0:
        return np.nan
    ordered = np.sort(values)
    n = len(ordered)
    return float(np.dot(2 * np.arange(1, n + 1) - n - 1, ordered) / (n * ordered.sum()))


def jensen_shannon_divergence(p, q):
    """Base-2 Jensen-Shannon divergence, bounded by [0, 1]; zero is a match.

    Inputs can be nonnegative genre masses and are normalized here. Zero terms
    contribute zero; no smoothing is needed. Empty distributions are undefined.
    """
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    if (p.ndim != 1 or p.shape != q.shape or not np.isfinite(p).all()
            or not np.isfinite(q).all() or (p < 0).any() or (q < 0).any()):
        raise ValueError("Genre distributions must be matching finite nonnegative vectors")
    if p.sum() == 0 or q.sum() == 0:
        return np.nan
    p, q = p / p.sum(), q / q.sum()
    midpoint = (p + q) / 2
    positive_p, positive_q = p > 0, q > 0
    return float(0.5 * (np.sum(p[positive_p] * np.log2(p[positive_p] / midpoint[positive_p]))
                        + np.sum(q[positive_q] * np.log2(q[positive_q] / midpoint[positive_q]))))


class BeyondAccuracyEvaluator:
    """Cache the cohort and history genre profiles for a recommendation sweep.

    The cohort matches evaluate_ranking. Calibration uses distinct liked history
    movies (rating >= relevance_threshold), never held-out genre frequencies.
    Each movie contributes one unit split equally across its genres. Users with
    no liked genre history or no genre-bearing recommendations are omitted from
    calibration only; both user counts are returned so this is visible.
    """

    def __init__(self, held_out, history, target_users, catalogue_ids, genre_vectors,
                 cutoff=10, relevance_threshold=4):
        if not isinstance(cutoff, (int, np.integer)) or cutoff <= 0:
            raise ValueError("cutoff must be a positive integer")
        if not genre_vectors.index.is_unique:
            raise ValueError("Genre vectors require unique MovieIDs")
        self.cutoff = cutoff
        self.catalogue = pd.Index(catalogue_ids).drop_duplicates()
        self.genre_index = genre_vectors.index
        vectors = genre_vectors.to_numpy(dtype=float)
        if not np.isfinite(vectors).all() or (vectors < 0).any():
            raise ValueError("Genre features must be finite and nonnegative")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.unit = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms != 0)
        masses = vectors.sum(axis=1, keepdims=True)
        self.fractional = np.divide(vectors, masses, out=np.zeros_like(vectors), where=masses != 0)
        positives = held_out[held_out["Rating"] >= relevance_threshold]
        positives = positives.groupby("UserID")["MovieID"].agg(set).to_dict()
        seen = history.groupby("UserID")["MovieID"].agg(set).to_dict()
        self.users = [user for user in target_users
                      if positives.get(user, set()) - seen.get(user, set())]
        liked = history[(history["Rating"] >= relevance_threshold)
                        & history["UserID"].isin(self.users)]
        liked = liked.drop_duplicates(["UserID", "MovieID"])
        self.profiles = {}
        for user, group in liked.groupby("UserID"):
            positions = self.genre_index.get_indexer(group["MovieID"])
            if (positions < 0).any():
                raise ValueError("Liked history contains movies without genre metadata")
            profile = self.fractional[positions].sum(axis=0)
            if profile.sum() > 0:
                self.profiles[user] = profile / profile.sum()

    def evaluate(self, predictions):
        top = (predictions[predictions["UserID"].isin(self.users)]
               .sort_values(["UserID", "Prediction", "MovieID"], ascending=[True, False, True])
               .groupby("UserID").head(self.cutoff))
        lists = top.groupby("UserID")["MovieID"].agg(list).to_dict()
        exposure = np.zeros(len(self.catalogue), dtype=int)
        diversity, calibration = [], []
        for user in self.users:
            ids = lists.get(user, [])
            positions = self.genre_index.get_indexer(ids)
            catalogue_positions = self.catalogue.get_indexer(ids)
            if (positions < 0).any() or (catalogue_positions < 0).any():
                raise ValueError("Recommendations contain movies outside the catalogue or genre metadata")
            np.add.at(exposure, catalogue_positions, 1)
            if len(ids) < 2:
                diversity.append(0.0)
            else:
                unit = self.unit[positions]
                distances = 1.0 - np.clip(unit @ unit.T, -1.0, 1.0)
                diversity.append(float(distances[np.triu_indices(len(ids), k=1)].mean()))
            if user in self.profiles and len(ids):
                error = jensen_shannon_divergence(
                    self.profiles[user], self.fractional[positions].sum(axis=0),
                )
                if np.isfinite(error):
                    calibration.append(error)
        return {
            f"Intra-list diversity@{self.cutoff}": float(np.mean(diversity)) if diversity else np.nan,
            "Catalogue coverage": (float(np.count_nonzero(exposure) / len(self.catalogue))
                                   if self.users and len(self.catalogue) else np.nan),
            f"Exposure Gini@{self.cutoff}": exposure_gini(exposure),
            f"Calibration error@{self.cutoff} (JSD)": (float(np.mean(calibration))
                                                      if calibration else np.nan),
            "Evaluated users": len(self.users),
            "Calibration users": len(calibration),
        }


def evaluate_intra_list_diversity(predictions, held_out, train, target_users,
                                  genre_vectors, cutoff=10, relevance_threshold=4):
    """Macro mean pairwise genre cosine distance in each user's top-k list.

    Use exactly the accuracy evaluator's cohort: target users with at least one
    relevant unseen held-out movie. Each unordered pair counts once; lists with
    fewer than two movies have diversity zero. As in the MMR cosine calculation,
    zero genre vectors have cosine similarity zero, including with each other.
    """
    relevant = held_out[held_out["Rating"] >= relevance_threshold]
    positives = relevant.groupby("UserID")["MovieID"].agg(set).to_dict()
    seen = train.groupby("UserID")["MovieID"].agg(set).to_dict()
    top = (predictions.sort_values(["UserID", "Prediction", "MovieID"],
                                   ascending=[True, False, True])
           .groupby("UserID").head(cutoff))
    lists = top.groupby("UserID")["MovieID"].agg(list).to_dict()
    scores = []
    for user in target_users:
        if not positives.get(user, set()) - seen.get(user, set()):
            continue
        movie_ids = lists.get(user, [])
        if len(movie_ids) < 2:
            scores.append(0.0)
            continue
        vectors = genre_vectors.loc[movie_ids].to_numpy(dtype=float)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        unit = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms != 0)
        distances = 1.0 - np.clip(unit @ unit.T, -1.0, 1.0)
        scores.append(float(distances[np.triu_indices(len(movie_ids), k=1)].mean()))
    return {f"Intra-list diversity@{cutoff}": float(np.mean(scores)) if scores else np.nan}


def evaluate_ranking(predictions, held_out, train, target_users, catalogue_ids, cutoff=10, relevance_threshold=4):
    relevant = held_out[held_out["Rating"] >= relevance_threshold]
    relevant_movies = relevant.groupby("UserID")["MovieID"].agg(set).to_dict()
    seen_movies = train.groupby("UserID")["MovieID"].agg(set).to_dict()

    top = (predictions.sort_values(["UserID", "Prediction", "MovieID"],
                                   ascending=[True, False, True])
           .groupby("UserID").head(cutoff))
    top_movies = top.groupby("UserID")["MovieID"].agg(list).to_dict()

    precision_scores = []
    recall_scores = []
    ndcg_scores = []
    recommended_movies = set()
    discounts = 1 / np.log2(np.arange(2, cutoff + 2))

    for user in target_users:
        positives = relevant_movies.get(user, set()) - seen_movies.get(user, set())
        if not positives:
            continue

        recommendations = top_movies.get(user, [])
        hits = np.array([movie in positives for movie in recommendations])

        precision_scores.append(hits.sum() / cutoff)
        recall_scores.append(hits.sum() / len(positives))
        dcg = (hits * discounts[:len(hits)]).sum()
        ideal_dcg = discounts[:min(cutoff, len(positives))].sum()
        ndcg_scores.append(dcg / ideal_dcg)
        recommended_movies.update(recommendations)

    return {
        f"Precision@{cutoff}": float(np.mean(precision_scores)) if precision_scores else np.nan,
        f"Recall@{cutoff}": float(np.mean(recall_scores)) if recall_scores else np.nan,
        f"NDCG@{cutoff}": float(np.mean(ndcg_scores)) if ndcg_scores else np.nan,
        "Catalogue coverage": (len(recommended_movies) / len(set(catalogue_ids))
                               if precision_scores else np.nan),
    }
