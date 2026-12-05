"""How predictable is citation? Stability ceiling, single-feature AUCs, LOQO models.

Ported from Ronita's ``ronita_geo_hypotheses.ipynb`` cells C (stability), D (single
features) and F (combined logistic regression).

Two metrics are used throughout:
- AUC: probability that a random cited source scores higher than a random non-cited
  one (0.5 = chance, 1.0 = perfect). Used instead of accuracy because most sources
  are cited, so "always say cited" already has high accuracy.
- Top-1 hit: share of queries where the highest-scored source is also the source with
  the highest mean word-count share (chance = 1 / number of sources).

Models are evaluated leave-one-query-out (LOQO): train on all queries but one, predict
the held-out query's sources, repeat for every query, then score all predictions
together. A model never sees any source of the query it is tested on.
"""
from __future__ import annotations

from itertools import combinations
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .pairs import AnswerRun

# Features where a LOWER value means "more likely cited". Their sign is flipped before
# computing AUC, Spearman and top-1, so every score reads "higher = better".
LOWER_IS_BETTER = frozenset({"position", "rank"})  # prompt slot, GEO-bench rank


def stability_summary(pairs: pd.DataFrame, runs: Iterable[AnswerRun], orders: Sequence[str] = ("original",)) -> dict[str, float]:
    """How consistent are citation decisions across repeated answers? (H0)

    - ceiling: best possible accuracy for predicting a single answer's cited/not-cited
      label from anything about the pair, mean of max(p, 1 - p) where p = cite_rate.
    - stable_pairs: share of pairs cited in all answers or in none.
    - jaccard: mean overlap of the cited-source sets of two answers to the same query.
    - wc_sd: mean standard deviation of a source's word-count share across answers.
    """
    p = pairs["cite_rate"]
    by_query: dict[int, list[AnswerRun]] = {}
    for run in runs:
        if run.order in orders:
            by_query.setdefault(run.row_idx, []).append(run)
    jaccards, sds = [], []
    for answers in by_query.values():
        cited_sets = [{i for i, value in enumerate(answer.wc) if value > 0} for answer in answers]
        for first, second in combinations(cited_sets, 2):
            union = first | second
            jaccards.append(len(first & second) / len(union) if union else 1.0)
        sds.append(float(np.array([answer.wc for answer in answers]).std(axis=0).mean()))
    return {
        "ceiling": float(np.maximum(p, 1 - p).mean()),
        "stable_pairs": float(((p == 0) | (p == 1)).mean()),
        "jaccard": float(np.mean(jaccards)) if jaccards else float("nan"),
        "wc_sd": float(np.mean(sds)) if sds else float("nan"),
    }


def _oriented(values: pd.Series, feature: str) -> pd.Series:
    return -values if feature in LOWER_IS_BETTER else values


def top1_hit_rate(data: pd.DataFrame, scores: pd.Series) -> float:
    """Share of queries whose top-scored source has the query's highest mean_wc."""
    hits = []
    for _, group in data.groupby("row_idx"):
        best = scores.loc[group.index].idxmax()
        hits.append(group.loc[best, "mean_wc"] == group["mean_wc"].max())
    return float(np.mean(hits))


def single_feature_table(data: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """Each feature on its own: AUC for ``cited``, Spearman with mean_wc, top-1 hit."""
    rows = []
    for feature in features:
        values = _oriented(data[feature], feature)
        auc = roc_auc_score(data["cited"], values) if data["cited"].nunique() == 2 else float("nan")
        rho, p_value = spearmanr(values, data["mean_wc"])
        rows.append(
            {
                "feature": feature,
                "auc": float(auc),
                "spearman_wc": float(rho),
                "p_value": float(p_value),
                "top1_hit": top1_hit_rate(data, values),
            }
        )
    return pd.DataFrame(rows).sort_values("auc", ascending=False, ignore_index=True)


def loqo_predictions(data: pd.DataFrame, features: Sequence[str], C: float = 1.0) -> pd.Series:
    """Leave-one-query-out predicted probability of ``cited`` for every pair.

    Standardised logistic regression. If the training queries contain only one label,
    the held-out query gets that label's base rate.
    """
    return loqo_predictions_from_matrix(
        data,
        data[list(features)],
        lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=C)),
    )


def loqo_predictions_from_matrix(data: pd.DataFrame, X, model_factory) -> pd.Series:
    """Leave-one-query-out predictions for any feature matrix and any scikit-learn model.

    ``X`` has one row per row of ``data`` (DataFrame or array). ``model_factory()`` must
    return a fresh, unfitted model with ``fit`` and ``predict_proba``; every step inside it
    (scaling, PCA, ...) is therefore fitted on the training queries only.
    """
    rows_of = (lambda idx: X.iloc[idx]) if isinstance(X, pd.DataFrame) else (lambda idx: X[idx])
    probabilities = pd.Series(np.nan, index=data.index, dtype=float)
    splitter = LeaveOneGroupOut()
    for train, test in splitter.split(data, data["cited"], groups=data["row_idx"]):
        y_train = data["cited"].iloc[train]
        if y_train.nunique() < 2:
            probabilities.iloc[test] = y_train.mean()
            continue
        model = model_factory()
        model.fit(rows_of(train), y_train)
        probabilities.iloc[test] = model.predict_proba(rows_of(test))[:, 1]
    return probabilities


def loqo_evaluate(data: pd.DataFrame, features: Sequence[str], C: float = 1.0) -> dict[str, float]:
    """LOQO AUC, accuracy (threshold 0.5) and top-1 hit for one feature set."""
    probabilities = loqo_predictions(data, features, C=C)
    return {
        "auc": float(roc_auc_score(data["cited"], probabilities)),
        "accuracy": float(((probabilities >= 0.5).astype(int) == data["cited"]).mean()),
        "top1_hit": top1_hit_rate(data, probabilities),
    }


def model_comparison(
    data: pd.DataFrame, feature_sets: Mapping[str, Sequence[str] | None], C: float = 1.0
) -> pd.DataFrame:
    """LOQO results for several named feature sets. ``None`` = majority-class baseline."""
    rows = []
    n_sources = data.groupby("row_idx").size().mean()
    for name, features in feature_sets.items():
        if features is None:
            majority = int(data["cited"].mean() >= 0.5)
            result = {"auc": 0.5, "accuracy": float((data["cited"] == majority).mean()), "top1_hit": 1 / n_sources}
        else:
            result = loqo_evaluate(data, features, C=C)
        rows.append({"model": name, "features": ", ".join(features or []), **result})
    return pd.DataFrame(rows)


def standardised_coefficients(data: pd.DataFrame, features: Sequence[str], C: float = 1.0) -> pd.Series:
    """Logistic-regression coefficients on standardised features, fitted on all pairs.

    For interpretation only (no held-out data); correlated features make individual
    coefficients unstable.
    """
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=C))
    model.fit(data[list(features)], data["cited"])
    return pd.Series(model[-1].coef_[0], index=list(features)).sort_values()


def query_bootstrap(
    data: pd.DataFrame,
    scores: Mapping[str, pd.Series],
    reference: str,
    n_resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """How much would each AUC change with a different set of queries?

    Each resample draws as many queries as we have, at random WITH replacement (a query
    can appear twice or not at all), and recomputes the AUC of every score on the drawn
    queries' sources. Whole queries are resampled because the sources of one query are
    not independent. Resamples containing only one label are skipped.

    ``scores`` maps a name to one score per pair (higher = more likely cited; flip
    LOWER_IS_BETTER features before passing them). ``reference`` names the score the
    others are compared with: ``diff_*`` columns give AUC(score) - AUC(reference) per
    resample, and ``share_better`` the fraction of resamples where the score wins.

    Returns one row per score: auc (on the real data), ci_low, ci_high, diff_vs_ref,
    diff_ci_low, diff_ci_high, share_better.
    """
    if reference not in scores:
        raise ValueError(f"reference {reference!r} is not among the scores")
    if n_resamples < 1 or not 0 < confidence < 1:
        raise ValueError("need n_resamples >= 1 and 0 < confidence < 1")
    rng = np.random.default_rng(seed)
    labels = data["cited"].to_numpy()
    values = {name: score.loc[data.index].to_numpy(dtype=float) for name, score in scores.items()}
    groups = [np.flatnonzero(data["row_idx"].to_numpy() == q) for q in data["row_idx"].unique()]

    samples: dict[str, list[float]] = {name: [] for name in scores}
    for _ in range(n_resamples):
        chosen = rng.integers(0, len(groups), size=len(groups))
        index = np.concatenate([groups[i] for i in chosen])
        if len(np.unique(labels[index])) < 2:
            continue
        for name in scores:
            samples[name].append(roc_auc_score(labels[index], values[name][index]))

    tail = (1 - confidence) / 2 * 100
    reference_samples = np.array(samples[reference])
    rows = []
    for name in scores:
        aucs = np.array(samples[name])
        diffs = aucs - reference_samples
        rows.append(
            {
                "score": name,
                "auc": float(roc_auc_score(labels, values[name])),
                "ci_low": float(np.percentile(aucs, tail)),
                "ci_high": float(np.percentile(aucs, 100 - tail)),
                "diff_vs_ref": float(roc_auc_score(labels, values[name]) - roc_auc_score(labels, values[reference])),
                "diff_ci_low": float(np.percentile(diffs, tail)),
                "diff_ci_high": float(np.percentile(diffs, 100 - tail)),
                "share_better": float((diffs > 0).mean()),
                "n_resamples_used": int(len(aucs)),
            }
        )
    return pd.DataFrame(rows)


def rate_by_group_bootstrap(
    data: pd.DataFrame,
    group: str,
    n_resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Share of cited rows per value of ``group`` (e.g. prompt slot), with query-bootstrap
    intervals, plus each value's difference from the FIRST value (e.g. slot 1).

    Queries are resampled with replacement, as in ``query_bootstrap``.
    Returns: value, n_rows, rate, ci_low, ci_high, diff_vs_first, diff_ci_low, diff_ci_high.
    """
    rng = np.random.default_rng(seed)
    values = sorted(data[group].unique())
    groups = [np.flatnonzero(data["row_idx"].to_numpy() == q) for q in data["row_idx"].unique()]
    labels = data["cited"].to_numpy()
    keys = data[group].to_numpy()
    samples = {value: [] for value in values}
    for _ in range(n_resamples):
        index = np.concatenate([groups[i] for i in rng.integers(0, len(groups), size=len(groups))])
        for value in values:
            mask = keys[index] == value
            samples[value].append(labels[index][mask].mean() if mask.any() else np.nan)
    tail = (1 - confidence) / 2 * 100
    first = np.array(samples[values[0]])
    rows = []
    for value in values:
        draws = np.array(samples[value])
        diffs = draws - first
        rows.append(
            {
                group: value,
                "n_rows": int((keys == value).sum()),
                "rate": float(labels[keys == value].mean()),
                "ci_low": float(np.nanpercentile(draws, tail)),
                "ci_high": float(np.nanpercentile(draws, 100 - tail)),
                "diff_vs_first": float(labels[keys == value].mean() - labels[keys == values[0]].mean()),
                "diff_ci_low": float(np.nanpercentile(diffs, tail)),
                "diff_ci_high": float(np.nanpercentile(diffs, 100 - tail)),
            }
        )
    return pd.DataFrame(rows)


def within_query_bootstrap(
    data: pd.DataFrame,
    scores: Mapping[str, pd.Series],
    reference: str,
    n_resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """AUC computed INSIDE each query, then averaged over queries (equal weight per query).

    Why: pooled AUC over all queries also rewards or punishes differences BETWEEN queries.
    A leave-one-query-out model with no useful feature predicts the training queries' base
    rate, which is low exactly when the held-out query cites a lot, so its pooled AUC falls
    below 0.5. The task is to tell apart the sources of the same query, which is what the
    within-query AUC measures. Queries whose rows are all cited or all uncited have no
    within-query AUC and are left out (``n_queries_used``).

    Intervals: queries resampled with replacement, as in ``query_bootstrap``.
    Same output columns as ``query_bootstrap``, plus n_queries_used.
    """
    if reference not in scores:
        raise ValueError(f"reference {reference!r} is not among the scores")
    labels = data["cited"].to_numpy()
    per_query: dict[str, list[float]] = {name: [] for name in scores}
    for q in data["row_idx"].unique():
        index = np.flatnonzero(data["row_idx"].to_numpy() == q)
        if len(np.unique(labels[index])) < 2:
            continue
        for name, score in scores.items():
            per_query[name].append(roc_auc_score(labels[index], score.loc[data.index].to_numpy(dtype=float)[index]))
    matrix = {name: np.array(values) for name, values in per_query.items()}
    n_used = len(matrix[reference])
    if n_used == 0:
        raise ValueError("no query has both cited and uncited rows")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_used, size=(n_resamples, n_used))
    tail = (1 - confidence) / 2 * 100
    rows = []
    for name, values in matrix.items():
        boot = values[draws].mean(axis=1)
        diffs = boot - matrix[reference][draws].mean(axis=1)
        rows.append(
            {
                "score": name,
                "auc": float(values.mean()),
                "ci_low": float(np.percentile(boot, tail)),
                "ci_high": float(np.percentile(boot, 100 - tail)),
                "diff_vs_ref": float(values.mean() - matrix[reference].mean()),
                "diff_ci_low": float(np.percentile(diffs, tail)),
                "diff_ci_high": float(np.percentile(diffs, 100 - tail)),
                "share_better": float((diffs > 0).mean()),
                "n_queries_used": n_used,
            }
        )
    return pd.DataFrame(rows)
