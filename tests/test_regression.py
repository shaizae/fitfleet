import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from fitfleet.results.regression import RegressionResults
from fitfleet.utils import ValidationType


def test_train_test_split_regression(regression_class):
    results = regression_class.train_test_split(ratio=0.2)
    assert len(results) == 3
    for result in results:
        assert isinstance(result, RegressionResults )
        assert (result.validation == ValidationType.train_test_split)
        assert len(result.target_test) == 80  # ratio is the training fraction: 20 of the 100 rows
        assert result.rmse == pytest.approx(np.sqrt(result.mse))
        if result.name != "RandomForestRegressor":  # the target is linear: the linear models fit it well
            assert result.r2 > 0.9


def test_k_folds_regression(regression_class):
    results = regression_class.k_folds(n_splits=5)
    assert len(results) == 3
    for result in results:
        assert isinstance(result, RegressionResults, )
        assert (result.validation == ValidationType.k_folds)


def test_multiple_models_regression(regression_class):
    regression_class.set_hyper_parameters({"n_estimators": [5, 10, ], "max_depth": [2, 5, ], })
    results = regression_class.train_test_split()
    assert len(results) == 6


def test_regression_feature_selection_with_f_regression(regression_class):
    from sklearn.feature_selection import f_regression
    regression_class.feature_selection(f_regression, [2, 3])
    assert [len(i) for i in regression_class.features.features_index] == [2, 3]


def test_leave_one_out_regression(regression_data):
    X, y = regression_data
    from fitfleet.regression import Regression
    with Regression() as reg:
        reg.set(X.iloc[:20], y[:20], [LinearRegression()])
        (result,) = reg.leave_one_out()
    assert result.validation == ValidationType.leave_one_out
    assert len(result._pred_test) == 20
