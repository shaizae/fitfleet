import numpy as np
import pytest

from fitfleet.results.regression import RegressionResults
from tests.conftest import DummyModel
from fitfleet.utils import ValidationType


class TestEvaluate:

    def test_evaluate_updates_metrics(self):
        # errors 1, 0, -1, 2 -> every metric has a distinct, hand-computed value
        y = np.array([1.0, 2.0, 3.0, 4.0])
        pred = np.array([2.0, 2.0, 2.0, 6.0])

        r = RegressionResults(DummyModel())
        r.evaluate(y, pred)

        assert r.mae == pytest.approx(1.0)            # (1 + 0 + 1 + 2) / 4
        assert r.mse == pytest.approx(1.5)            # (1 + 0 + 1 + 4) / 4
        assert r.rmse == pytest.approx(np.sqrt(1.5))
        assert r.r2 == pytest.approx(-0.2)            # 1 - 6 / 5 (worse than predicting the mean)
        np.testing.assert_array_equal(r._pred_test, pred)


class TestReportLines:

    def test_contains_all_metrics(self):
        r = RegressionResults(DummyModel())

        r._r2 = 0.91
        r._mae = 2
        r._mse = 4
        r._rmse = 2
        r.validation = ValidationType.train_test_split

        lines = list(r.report_lines())

        assert any("Regression Report" in line for line in lines)
        assert any("R² Score" in line for line in lines)
        assert any("MAE" in line for line in lines)
        assert any("MSE" in line for line in lines)
        assert any("RMSE" in line for line in lines)
        assert any("Validation type" in line for line in lines)


class TestStr:

    def test_contains_metric_table(self):
        r = RegressionResults(DummyModel())

        r._r2 = 0.9
        r._mae = 1
        r._mse = 2
        r._rmse = np.sqrt(2)

        text = str(r)

        assert "Metric" in text  # the report_matrix table; the report lines are covered by TestReportLines
