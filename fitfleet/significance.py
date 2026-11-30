"""Is a configuration really worse than the best one, or only unlucky on these folds?

Every k-fold configuration of a run is scored on the same folds, so each one can be compared with
the best (#1) fold by fold. The test is the corrected resampled t-test of Nadeau & Bengio (2003): a
paired t-test on the per-fold differences, with the variance enlarged by n_test / n_train, because
folds share training rows and so their scores are not independent (the plain t-test calls far too
many differences significant). A configuration whose p-value is >= alpha is "tied with #1": the
folds give no evidence that it is worse.

    k_folds(repeats=3)                    more folds to compare on: the test gets much more reliable
    experiment_report(alpha=0.05)         p_vs_best and tied_with_best columns in the leaderboard
    filter_by(tied=True, alpha=0.05)      #1 and every configuration tied with it

Only k-fold results can be compared (k_folds and leave_one_group_out with folds of at least 2 rows).
A single train / test split has one score, leave-one-out folds are single rows, and the walk-forward
splits of time_series_split overlap in a way the correction does not cover: their p-value is NaN.
Results scored on different rows (an early round of halving search) are NaN as well.

Nadeau, C. and Bengio, Y. (2003). Inference for the Generalization Error. Machine Learning 52, 239-281.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from scipy import stats

if TYPE_CHECKING:
    from fitfleet.metrics import Metric
    from fitfleet.results.base import BaseResults

DEFAULT_ALPHA = 0.05


def fold_scores(result: BaseResults, metric: Metric) -> np.ndarray | None:
    """The metric on each validation fold of a k-fold result (every repeat's folds, in order), or
    None when the result has no comparable folds (see the module docstring). A fold the metric can't
    be computed on (e.g. ROC AUC on a fold with one class) is NaN."""
    sizes, y = result.fold_sizes, result.target_test
    pred = getattr(result, "_pred_test", None)
    if sizes is None or y is None or pred is None or getattr(result, "train_sizes", None) is not None:
        return None
    sizes = np.asarray(sizes, dtype=int)
    if len(sizes) < 2 or sizes.sum() != len(y) or sizes.min() < 2:
        return None
    proba, classes = getattr(result, "_predict_score", None), None
    if proba is not None and hasattr(result, "_proba_classes"):
        classes = result._proba_classes()
        if classes is None:  # the columns can't be matched to classes
            proba = None
    weights = getattr(result, "_sample_weight", None)
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    return np.array([metric.compute(y[a:b], pred[a:b], None if proba is None else proba[a:b], classes,
                                    None if weights is None else weights[a:b])
                     for a, b in zip(bounds[:-1], bounds[1:])], dtype=float)


def corrected_ttest(differences: np.ndarray, test_train_ratio: float) -> float:
    """Two-sided p-value of the corrected resampled t-test that the mean of `differences` (one per
    fold) is 0. test_train_ratio: test rows / training rows of a fold (1 / (k - 1) for k folds).
    NaN with fewer than 2 differences; 1 when every difference is 0."""
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return math.nan
    mean, var = float(d.mean()), float(d.var(ddof=1))
    if var == 0:  # identical on every fold, or better / worse by exactly the same amount everywhere
        return 1.0 if mean == 0 else 0.0
    t = mean / math.sqrt((1 / len(d) + test_train_ratio) * var)
    return float(2 * stats.t.sf(abs(t), df=len(d) - 1))


def _same_folds(a: BaseResults, b: BaseResults) -> bool:
    """Scored on the same rows split into the same folds (the pooled targets match fold by fold)."""
    return (np.array_equal(a.fold_sizes, b.fold_sizes) and np.array_equal(a.target_test, b.target_test)
            and a.n_repeats == b.n_repeats)


def _test_train_ratio(result: BaseResults) -> float:
    """Mean test rows / training rows of a fold: each repeat's folds cover the rows once."""
    sizes = np.asarray(result.fold_sizes, dtype=float)
    n_rows = sizes.sum() / result.n_repeats
    return float(np.mean(sizes / (n_rows - sizes)))


def compare_to_best(ranked: list[BaseResults], metric: Metric,
                    alpha: float = DEFAULT_ALPHA) -> tuple[np.ndarray, np.ndarray]:
    """(p_vs_best, tied_with_best) for every result of `ranked` (best first, as search.rank orders
    them). p_vs_best: the corrected t-test's p-value against ranked[0] (NaN for #1 itself and for
    results that can't be compared). tied_with_best: True for #1 and every result with p >= alpha,
    False for the significantly worse ones, None where there is no p-value."""
    validate_alpha(alpha)
    n = len(ranked)
    p_values = np.full(n, math.nan)
    tied = np.full(n, None, dtype=object)
    if n == 0:
        return p_values, tied
    best = ranked[0]
    best_scores = fold_scores(best, metric)
    if best_scores is None or np.isnan(best_scores).all():
        return p_values, tied
    tied[0] = True
    sign = 1.0 if metric.maximize else -1.0  # differences > 0: #1 is better on that fold
    ratio = _test_train_ratio(best)
    for i, result in enumerate(ranked[1:], start=1):
        if not _same_folds(best, result):
            continue
        scores = fold_scores(result, metric)
        if scores is None:
            continue
        p = corrected_ttest(sign * (best_scores - scores), ratio)
        if not math.isnan(p):
            p_values[i] = p
            tied[i] = bool(p >= alpha)
    return p_values, tied


def validate_alpha(alpha) -> None:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        raise ValueError("alpha (the significance level) must be between 0 and 1, e.g. 0.05")
