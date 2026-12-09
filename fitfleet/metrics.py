"""Metrics to rank and filter results by.

    Metric(FilteringCriteriaClassification.mcc)        a built-in metric: fitfleet knows how to
                                                        compute it and whether higher is better
    Metric("minority_recall", function, maximize=True)  your own:
                                                        function(y_true, y_pred, proba, sample_weight)

filter_by(), experiment_report(), search(select_by=) and score_holdout(criteria=) take a
FilteringCriteriaClassification / FilteringCriteriaRegression member, its name ("mcc"), or a Metric.

Every metric is computed from the out-of-sample predictions a result already stores, so nothing is
retrained. A metric that can't be computed for a result (ROC AUC for a model without predict_proba)
is NaN: that result ranks last and never passes a filter. With set(sample_weight=) every metric is
weighted (except max_error: the largest error is the same whatever the weights).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from sklearn import metrics as m

from fitfleet.utils.enums import FilteringCriteriaClassification as C, FilteringCriteriaRegression as R

_WEIGHTED = {"average": "weighted", "zero_division": 0}
_MACRO = {"average": "macro", "zero_division": 0}


# Built-in metrics: function(y_true, y_pred, proba, classes, sample_weight) and whether higher is
# better. For classification `classes` is the class of each proba column (None without proba);
# sample_weight is None when set() got no weights.
def _labels(score: Callable, **kwargs) -> Callable:
    """A metric of the predicted labels (or values, for regression)."""
    return lambda y, pred, proba, classes, w: score(y, pred, sample_weight=w, **kwargs)


def _binary(score: Callable) -> Callable:
    """A metric of the positive class's probability; NaN unless the target has two classes."""
    def compute(y, pred, proba, classes, w):
        if proba is None or len(classes) != 2:
            return math.nan
        return score(np.asarray(y) == classes[1], np.asarray(proba, dtype=float)[:, 1], sample_weight=w)
    return compute


def _roc_auc_ovr(y, pred, proba, classes, w):
    if proba is None or len(classes) < 3:
        return math.nan
    return m.roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=classes, sample_weight=w)


def _log_loss(y, pred, proba, classes, w):
    return math.nan if proba is None else m.log_loss(y, proba, labels=classes, sample_weight=w)


def _mape(y, pred, proba, classes, w):
    if np.any(np.asarray(y) == 0):
        return math.nan
    return m.mean_absolute_percentage_error(y, pred, sample_weight=w)


# Why a built-in metric can be NaN, for the reports ("n/a (multiclass targets only)").
NOT_APPLICABLE: dict[str, str] = {
    "roc_auc": "binary targets with predict_proba only", "average_precision": "binary targets with predict_proba only",
    "brier": "binary targets with predict_proba only", "roc_auc_ovr": "multiclass targets with predict_proba only",
    "log_loss": "needs predict_proba", "mape": "a target value is 0",
}


def format_value(name: str, value: float) -> str:
    """A metric's value for a report: 4 decimals, or "n/a" with the reason when it doesn't apply."""
    if value is None or not math.isfinite(value):
        reason = NOT_APPLICABLE.get(name)
        return f"n/a ({reason})" if reason else "n/a"
    return f"{value:.4f}"


_BUILT_IN: dict[C | R, tuple[Callable, bool]] = {
    C.accuracy: (_labels(m.accuracy_score), True),
    C.precision: (_labels(m.precision_score, **_WEIGHTED), True),
    C.recall: (_labels(m.recall_score, **_WEIGHTED), True),
    C.f1: (_labels(m.f1_score, **_WEIGHTED), True),
    C.balanced_accuracy: (_labels(m.balanced_accuracy_score), True),
    C.macro_precision: (_labels(m.precision_score, **_MACRO), True),
    C.macro_recall: (_labels(m.recall_score, **_MACRO), True),
    C.macro_f1: (_labels(m.f1_score, **_MACRO), True),
    C.mcc: (_labels(m.matthews_corrcoef), True),
    C.cohen_kappa: (_labels(m.cohen_kappa_score), True),
    C.roc_auc: (_binary(m.roc_auc_score), True),
    C.average_precision: (_binary(m.average_precision_score), True),
    C.brier: (_binary(m.brier_score_loss), False),
    C.roc_auc_ovr: (_roc_auc_ovr, True),
    C.log_loss: (_log_loss, False),
    R.r2: (_labels(m.r2_score), True),
    R.mae: (_labels(m.mean_absolute_error), False),
    R.mse: (_labels(m.mean_squared_error), False),
    R.rmse: (lambda y, p, proba, classes, w: math.sqrt(m.mean_squared_error(y, p, sample_weight=w)), False),
    R.explained_variance: (_labels(m.explained_variance_score), True),
    R.median_ae: (_labels(m.median_absolute_error), False),
    R.max_error: (lambda y, p, *_: m.max_error(y, p), False),  # the largest error: weights don't change it
    R.mape: (_mape, False),
}


@dataclass(frozen=True, slots=True, eq=False)  # eq / hash below: a built-in Metric equals its member
class Metric:
    """A metric to rank and filter results by.

    Metric(criteria): a FilteringCriteriaClassification / FilteringCriteriaRegression member;
    fitfleet knows how to compute it and its direction.
    Metric(name, function, maximize=True): your own metric. function(y_true, y_pred, proba,
    sample_weight) -> float; for classification y is label-encoded (0, 1, ...) and proba (None for
    a model without predict_proba) has one column per class; sample_weight is each row's weight
    from set(sample_weight=), or None. maximize: True when higher is better.
    criteria: the FilteringCriteria member of a built-in metric, None for your own (set for you).
    """
    name: C | R | str
    function: Callable | None = None
    maximize: bool = True
    criteria: C | R | None = field(default=None, init=False)

    def __post_init__(self):
        if isinstance(self.name, (C, R)):
            if self.function is not None:
                raise TypeError(f"{self.name.value} is built in: Metric({type(self.name).__name__}."
                                f"{self.name.value}) takes no function")
            function, maximize = _BUILT_IN[self.name]
            object.__setattr__(self, "criteria", self.name)
            object.__setattr__(self, "name", self.name.value)  # a plain str, not the member
            object.__setattr__(self, "function", function)
            object.__setattr__(self, "maximize", maximize)
        elif not isinstance(self.name, str) or self.function is None:
            raise TypeError("Metric takes a FilteringCriteria member, or a name and a function: "
                            "Metric('my_metric', function, maximize=True)")
        else:
            object.__setattr__(self, "maximize", bool(self.maximize))

    def __reduce__(self):
        """A built-in metric pickles as its member (its function is a lambda); your own pickles as is."""
        if self.criteria is not None:
            return Metric, (self.criteria,)
        return Metric, (self.name, self.function, self.maximize)

    def __repr__(self) -> str:
        return f"Metric({self.criteria!r})" if self.criteria is not None else \
            f"Metric({self.name!r}, {self.function!r}, maximize={self.maximize})"

    def __str__(self) -> str:
        return self.name

    def __eq__(self, other) -> bool:
        """Equal to the same metric, and a built-in one to its FilteringCriteria member."""
        if isinstance(other, Metric):
            return self.name == other.name and self.function is other.function
        return self.criteria is not None and self.criteria == other

    def __hash__(self) -> int:
        return hash(self.name)

    def compute(self, y_true, y_pred, proba=None, classes=None, sample_weight=None) -> float:
        """The metric on these predictions; NaN when it can't be computed.

        classes: the class of each proba column (default 0, 1, ...: label-encoded targets).
        sample_weight: one weight per row (None: every row counts the same)."""
        if y_true is None or y_pred is None or len(y_true) == 0:
            return math.nan
        try:
            if self.criteria is None:
                value = self.function(y_true, y_pred, proba, sample_weight)
            else:
                if proba is not None and classes is None:
                    classes = np.arange(np.shape(proba)[1])
                value = self.function(y_true, y_pred, proba, classes, sample_weight)
            value = float(value)
        except Exception:  # noqa: BLE001 - e.g. one class only in a small fold
            return math.nan
        return value if math.isfinite(value) else math.nan

    def of(self, result) -> float:
        """The metric for one result, from the predictions it stores (NaN when it can't be computed)."""
        if self.criteria is not None and self.name in result.metrics:  # computed by evaluate() already
            return float(result.metrics[self.name])
        proba, classes = stored_proba(result)
        return self.compute(result.target_test, getattr(result, "_pred_test", None), proba, classes,
                            getattr(result, "_sample_weight", None))


def proba_classes(proba, y_true, model) -> np.ndarray | None:
    """The class each predict_proba column belongs to, or None if that can't be told: the model's
    `classes_` when they match the columns, else the classes seen in `y_true`."""
    if proba is None or y_true is None or np.ndim(proba) != 2:
        return None
    k = np.shape(proba)[1]
    try:
        classes = getattr(model, "classes_", None)  # a Pipeline delegates to its final step
    except Exception:  # noqa: BLE001 - unfitted models may raise anything here
        classes = None
    if classes is not None and len(classes) == k:
        return np.asarray(classes)
    seen = np.unique(y_true)
    if len(seen) == k:
        return seen
    if np.issubdtype(seen.dtype, np.integer) and seen.min() >= 0 and seen.max() < k:
        return np.arange(k)  # label-encoded targets: column i = class i (aligned by the workers)
    return None


def stored_proba(result) -> tuple[np.ndarray | None, np.ndarray | None]:
    """(proba, classes) of a result's stored probabilities, ready for Metric.compute; (None, None) when
    there are none or their columns can't be matched to classes (regression results have none)."""
    proba = getattr(result, "_predict_score", None)
    if proba is None:
        return None, None
    classes = proba_classes(proba, getattr(result, "_target_test", None), getattr(result, "model", None))
    return (None, None) if classes is None else (proba, classes)


def fold_slices(fold_sizes, n_rows: int) -> list[slice] | None:
    """The rows of each validation fold in pooled predictions stored fold by fold, or None when there
    are no comparable folds: no fold sizes, fewer than 2 folds, single-row folds (leave-one-out), or
    sizes that don't add up to the `n_rows` stored."""
    if fold_sizes is None:
        return None
    sizes = np.asarray(fold_sizes, dtype=int)
    if len(sizes) < 2 or sizes.sum() != n_rows or sizes.min() < 2:
        return None
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    return [slice(a, b) for a, b in zip(bounds[:-1], bounds[1:])]


def resolve(criteria, task: str, what: str = "criteria") -> Metric:
    """`criteria` (a FilteringCriteria member, its name, or a Metric) as a Metric of this task."""
    enum, other = (C, R) if task == "classification" else (R, C)
    if isinstance(criteria, Metric):
        if criteria.criteria is not None and not isinstance(criteria.criteria, enum):
            raise ValueError(f"{what} {criteria.name!r} is a {_task(other)} metric, not a {task} one")
        return criteria
    if isinstance(criteria, str):  # a member is a str too
        try:
            return Metric(enum(criteria))
        except ValueError:
            pass
        names = [c.value for c in enum]
        if criteria in [c.value for c in other]:
            raise ValueError(f"{what} {criteria!r} is a {_task(other)} metric, not a {task} one: use one of {names}")
        raise ValueError(f"{what} {criteria!r} is not a {task} metric: use one of {names}, "
                         f"or Metric('name', function, maximize=...) for your own")
    raise TypeError(f"{what} must be a {enum.__name__} member, its name or a Metric, not {type(criteria).__name__}")


def _task(enum) -> str:
    return "classification" if enum is C else "regression"
