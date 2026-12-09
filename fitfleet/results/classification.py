from __future__ import annotations

import math
from collections.abc import Iterator
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
from sklearn.metrics import classification_report, precision_recall_fscore_support

from fitfleet.metrics import Metric, proba_classes
from fitfleet.results.base import BaseResults
from fitfleet.utils.enums import FilteringCriteriaClassification

if TYPE_CHECKING:
    from sklearn.base import BaseEstimator

_C = FilteringCriteriaClassification
# Built once: evaluate() runs in every worker task.
_ACCURACY, _ROC_AUC, _ROC_AUC_OVR, _LOG_LOSS = (Metric(_C.accuracy), Metric(_C.roc_auc), Metric(_C.roc_auc_ovr),
                                                Metric(_C.log_loss))


def _weighted_precision_recall_f1(y_true, y_pred, sample_weight) -> tuple[float, float, float]:
    """Support-weighted precision, recall and F1 from one pass over the labels (the same values as
    the precision / recall / f1 Metrics, which compute the per-class counts three times). NaN when
    they can't be computed, as Metric.compute gives."""
    nan = (math.nan, math.nan, math.nan)
    if y_true is None or y_pred is None or len(y_true) == 0:
        return nan
    try:
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted",
                                                                   zero_division=0, sample_weight=sample_weight)
    except Exception:  # noqa: BLE001 - as Metric.compute: a metric that can't be computed is NaN
        return nan
    return tuple(float(v) if math.isfinite(v) else math.nan for v in (precision, recall, f1))


class ClassificationResults(BaseResults):
    """Results of a classifier: accuracy, weighted precision / recall / F1, ROC AUC (binary) or
    one vs rest (multiclass), and log loss.

    `is_classification` tells the workers to align the predict_proba columns across folds.
    """
    is_classification = True

    def __init__(self, model: BaseEstimator) -> None:
        """Wrap the classifier `model`; the metrics start at 0 (ROC AUC and log loss at NaN) until evaluate()."""
        super().__init__(model)
        self._predict_score = None
        self._accuracy: float = 0
        self._precision: float = 0
        self._recall: float = 0
        self._f1: float = 0
        self._roc_auc: float = math.nan
        self._roc_auc_ovr: float = math.nan
        self._log_loss: float = math.nan

    @property
    def metrics(self) -> dict[str, float]:
        """Accuracy, precision, recall, F1, ROC AUC (binary), ROC AUC one vs rest (multiclass) and log
        loss, by name (NaN where one doesn't apply: roc_auc needs a binary target, roc_auc_ovr a
        multiclass one, and the three need predict_proba)."""
        return {"accuracy": self.accuracy, "precision": self.precision, "recall": self.recall, "f1": self.f1,
                "roc_auc": self.roc_auc, "roc_auc_ovr": self.roc_auc_ovr, "log_loss": self.log_loss}

    @property
    def accuracy(self) -> float:
        """Fraction of test rows predicted correctly."""
        return self._accuracy

    @property
    def precision(self) -> float:
        """Precision averaged over the classes, weighted by their support."""
        return self._precision

    @property
    def recall(self) -> float:
        """Recall averaged over the classes, weighted by their support."""
        return self._recall

    @property
    def f1(self) -> float:
        """F1 score averaged over the classes, weighted by their support."""
        return self._f1

    @property
    def roc_auc(self) -> float:
        """ROC AUC of the positive class's probability (binary targets with predict_proba; NaN
        otherwise - a multiclass target's is roc_auc_ovr)."""
        return self._roc_auc

    @property
    def roc_auc_ovr(self) -> float:
        """ROC AUC of each class against the rest, averaged over the classes (multiclass targets with
        predict_proba; NaN otherwise - a binary target's is roc_auc)."""
        return self._roc_auc_ovr

    @property
    def log_loss(self) -> float:
        """Log loss of the predicted probabilities, lower is better (NaN without predict_proba)."""
        return self._log_loss

    def _proba_classes(self) -> np.ndarray | None:
        """The class each predict_proba column belongs to, or None if that can't be told."""
        return proba_classes(self._predict_score, self._target_test, self.model)

    def _extra_metric_functions(self):
        """Every other built-in classification metric (fitfleet.metrics); those that don't apply are left out."""
        return [(c.value, partial(Metric(c).of, self)) for c in FilteringCriteriaClassification
                if c.value not in self.metrics]

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray | None = None,
                 sample_weight: np.ndarray | None = None) -> None:
        """Store the predictions, class probabilities `proba` and row weights, compute the (weighted)
        metrics."""
        self._target_test = y_true
        self._pred_test = y_pred
        self._predict_score = proba
        self._sample_weight = sample_weight
        self._accuracy = _ACCURACY.compute(y_true, y_pred, sample_weight=sample_weight)
        self._precision, self._recall, self._f1 = _weighted_precision_recall_f1(y_true, y_pred, sample_weight)
        classes = self._proba_classes()  # None when the proba columns can't be matched to classes
        proba = None if classes is None else proba
        self._roc_auc = _ROC_AUC.compute(y_true, y_pred, proba, classes, sample_weight)
        self._roc_auc_ovr = _ROC_AUC_OVR.compute(y_true, y_pred, proba, classes, sample_weight)
        self._log_loss = _LOG_LOSS.compute(y_true, y_pred, proba, classes, sample_weight)

    def _report_title(self) -> str:
        """The title of this result's PDF / HTML report."""
        return f"Classification Report - {self.name}"

    def _report_details(self, pdf) -> None:
        """sklearn's per-class text report."""
        try:
            pdf.preformatted("Classification Analysis", self.report_matrix())
        except Exception as e:  # e.g. labels that sklearn cannot report; the plots still run
            pdf.paragraph("Classification Analysis", f"Per-class text report unavailable: {e}")

    def __str__(self) -> str:
        """The report lines followed by sklearn's classification report."""
        lines = list(self.report_lines())
        return "\n".join(lines) + "\n\n" + self.report_matrix()

    def report_lines(self) -> Iterator[str]:
        """Yield all report lines."""
        yield f"Classification Report - {self.name}"
        yield ""

        yield f"Accuracy : {self.accuracy:.4f}"
        yield f"Precision: {self.precision:.4f}"
        yield f"Recall   : {self.recall:.4f}"
        yield f"F1 Score : {self.f1:.4f}"
        yield f"Validation type: {self.validation}"
        extra = self.extra_metrics
        if extra:
            yield ""
            yield "Additional metrics (not used for ranking)"
            for name, value in extra.items():
                yield f"  {name:<18}: {value:.4f}"

    def report_matrix(self) -> str:
        """sklearn's per-class classification report as text."""
        return classification_report(
            self.target_test,
            self._pred_test,
            zero_division=0,
            output_dict=False,
        )
