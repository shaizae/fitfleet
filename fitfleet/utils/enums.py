"""Enums shared across the pipeline, and a version-independent membership check."""
from __future__ import annotations

from enum import Enum, StrEnum
from typing import Any


def in_enum(enum_type: type[Enum], value: Any) -> bool:
    """`value in enum_type` with Python 3.12+ semantics on every version: True for a
    member or a member's value, False for anything else (3.11 raises TypeError for non-members)."""
    try:
        enum_type(value)
    except (ValueError, TypeError):
        return False
    return True


class ValidationType(StrEnum):
    """How a model was validated."""
    train_test_split = "train_test_split"
    k_folds = "k_folds"
    leave_one_out = "leave_one_out"
    time_series_split = "time_series_split"
    holdout = "holdout"  # time_series_split(holdout=) scored by score_holdout()


class FilteringCriteriaClassification(StrEnum):
    """Every classification metric fitfleet computes, to rank and filter results by.

    Metric(member) knows how to compute each one and whether higher is better (fitfleet.metrics).
    precision / recall / f1 are weighted by class support; the macro_ ones weight every class
    equally. roc_auc, average_precision and brier need a binary target, roc_auc_ovr a multiclass
    one, and those three plus log_loss a model with predict_proba."""
    accuracy = "accuracy"
    f1 = "f1"
    recall = "recall"
    precision = "precision"
    balanced_accuracy = "balanced_accuracy"
    macro_precision = "macro_precision"
    macro_recall = "macro_recall"
    macro_f1 = "macro_f1"
    mcc = "mcc"
    cohen_kappa = "cohen_kappa"
    roc_auc = "roc_auc"
    average_precision = "average_precision"
    brier = "brier"
    roc_auc_ovr = "roc_auc_ovr"
    log_loss = "log_loss"

    @property
    def maximize(self) -> bool:
        """Whether a higher value is better."""
        from fitfleet.metrics import Metric
        return Metric(self).maximize


class FilteringCriteriaRegression(StrEnum):
    """Every regression metric fitfleet computes, to rank and filter results by.

    Metric(member) knows how to compute each one and whether higher is better (fitfleet.metrics).
    mape needs a target that is never 0."""
    mae = "mae"
    mse = "mse"
    rmse = "rmse"
    r2 = "r2"
    explained_variance = "explained_variance"
    median_ae = "median_ae"
    max_error = "max_error"
    mape = "mape"

    @property
    def maximize(self) -> bool:
        """Whether a higher value is better (r2 and explained_variance; errors are minimized)."""
        from fitfleet.metrics import Metric
        return Metric(self).maximize


class ReportFormat(StrEnum):
    """File format of a saved report (save_report): a PDF, one self-contained HTML file with the
    same content, or dual = both, built from one rendering of the plots."""
    pdf = "pdf"
    html = "html"
    dual = "dual"

    @property
    def files(self) -> tuple[str, ...]:
        """The file extensions this format writes, PDF first: ("pdf",), ("html",) or ("pdf", "html")."""
        return ("pdf", "html") if self is ReportFormat.dual else (self.value,)

    @property
    def label(self) -> str:
        """"PDF", "HTML" or "PDF + HTML", for log and stage names."""
        return " + ".join(f.upper() for f in self.files)

    @classmethod
    def parse(cls, value: ReportFormat | str) -> ReportFormat:
        """A member, or its name in any case ("pdf", "HTML", "dual"); ValueError for anything else."""
        try:
            return cls(value.lower() if isinstance(value, str) else value)
        except ValueError:
            raise ValueError(f'report format must be ReportFormat.pdf, .html or .dual '
                             f'("pdf", "html" or "dual"), not {value!r}') from None
