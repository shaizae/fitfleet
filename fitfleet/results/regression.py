from __future__ import annotations

import math
from collections.abc import Iterator
from functools import partial
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from fitfleet.metrics import Metric
from fitfleet.results.base import BaseResults
from fitfleet.utils.enums import FilteringCriteriaRegression

if TYPE_CHECKING:
    from sklearn.base import BaseEstimator

_R = FilteringCriteriaRegression
# Built once: evaluate() runs in every worker task.
_R2, _MAE, _MSE, _MAPE = Metric(_R.r2), Metric(_R.mae), Metric(_R.mse), Metric(_R.mape)


class RegressionResults(BaseResults):
    """Results of a regressor: R², MAE, MSE, RMSE and MAPE."""

    def __init__(self, model: BaseEstimator) -> None:
        """Wrap the regressor `model`; all metrics start at 0."""
        super().__init__(model)
        self._r2 = 0.0
        self._mae = 0.0
        self._mse = 0.0
        self._rmse = 0.0
        self._mape = math.nan

    @property
    def metrics(self) -> dict[str, float]:
        """R², MAE, MSE, RMSE and MAPE, by name (MAPE is NaN when a target value is 0)."""
        return {"r2": self.r2, "mae": self.mae, "mse": self.mse, "rmse": self.rmse, "mape": self.mape}

    @property
    def r2(self) -> float:
        """Coefficient of determination."""
        return self._r2

    @property
    def mae(self) -> float:
        """Mean absolute error."""
        return self._mae

    @property
    def mse(self) -> float:
        """Mean squared error."""
        return self._mse

    @property
    def rmse(self) -> float:
        """Root mean squared error."""
        return self._rmse

    @property
    def mape(self) -> float:
        """Mean absolute percentage error, as a fraction (0.1 = 10%); NaN when a target value is 0."""
        return self._mape

    def _extra_metric_functions(self):
        """Every other built-in regression metric (fitfleet.metrics), and the mean residual (bias,
        reported only: it is best at 0, so it can't rank)."""
        out = [(c.value, partial(Metric(c).of, self)) for c in FilteringCriteriaRegression
               if c.value not in self.metrics]
        out.append(("mean_residual", lambda: float(np.average(np.asarray(self._target_test, dtype=float)
                                                             - np.asarray(self._pred_test, dtype=float),
                                                             weights=self._sample_weight))))
        return out

    def predict(self) -> None:
        """Predict features_test with self.model, then evaluate()."""
        self.evaluate(self.target_test, self.model.predict(self.features_test))

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray | None = None,
                 sample_weight: np.ndarray | None = None) -> None:
        """Store the predictions and row weights, compute the (weighted) metrics and drop
        features_test; `proba` is ignored."""
        self._target_test = y_true
        self._pred_test = y_pred
        self._sample_weight = sample_weight
        self._r2 = _R2.compute(y_true, y_pred, sample_weight=sample_weight)
        self._mae = _MAE.compute(y_true, y_pred, sample_weight=sample_weight)
        self._mse = _MSE.compute(y_true, y_pred, sample_weight=sample_weight)
        self._rmse = math.sqrt(self._mse) if math.isfinite(self._mse) else math.nan  # the rmse Metric's value
        self._mape = _MAPE.compute(y_true, y_pred, sample_weight=sample_weight)

        self._features_test = None

    def plot_prediction(self, show: bool = True) -> None:
        """Scatter predicted against actual values, with the identity line for reference."""
        plt.figure(figsize=(6, 6))

        plt.scatter(self.target_test, self._pred_test, alpha=0.7)

        minimum = min(self.target_test.min(), self._pred_test.min())
        maximum = max(self.target_test.max(), self._pred_test.max())

        plt.plot([minimum, maximum], [minimum, maximum], "r--")

        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.title(f"Predicted vs Actual - {self.name}")

        if show:
            plt.show()

    def plot_residuals(self, show: bool = True) -> None:
        """Scatter the residuals (actual - predicted) against the predictions."""
        residuals = self.target_test - self._pred_test

        plt.figure(figsize=(6, 4))
        plt.scatter(self._pred_test, residuals, alpha=0.7)
        plt.axhline(0, linestyle="--")

        plt.xlabel("Predicted")
        plt.ylabel("Residual")
        plt.title(f"Residual Plot - {self.name}")

        if show:
            plt.show()

    def report_lines(self) -> Iterator[str]:
        """Yield all report lines."""
        yield f"Regression Report - {self.name}"
        yield ""

        yield f"R² Score : {self.r2:.4f}"
        yield f"MAE      : {self.mae:.4f}"
        yield f"MSE      : {self.mse:.4f}"
        yield f"RMSE     : {self.rmse:.4f}"
        yield f"Validation type: {self.validation}"
        extra = self.extra_metrics
        if extra:
            yield ""
            yield "Additional metrics (not used for ranking)"
            for name, value in extra.items():
                yield f"  {name:<18}: {value:.4f}"

    def report_matrix(self) -> str:
        """The metrics as a two-column text table."""
        return (
            f"{'Metric':<20}{'Value'}\n"
            f"{'-' * 35}\n"
            f"{'R²':<20}{self.r2:.6f}\n"
            f"{'MAE':<20}{self.mae:.6f}\n"
            f"{'MSE':<20}{self.mse:.6f}\n"
            f"{'RMSE':<20}{self.rmse:.6f}"
        )

    def _report_title(self) -> str:
        """The title of this result's PDF / HTML report."""
        return f"Regression Report - {self.name}"

    def __str__(self) -> str:
        """The report lines followed by the metrics table."""
        return (
                "\n".join(self.report_lines())
                + "\n\n"
                + self.report_matrix()
        )
