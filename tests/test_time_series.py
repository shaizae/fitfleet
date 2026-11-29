"""time_series_split: walk-forward validation, a model never trains on rows after its test block."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris, make_regression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import TimeSeriesSplit

from fitfleet.classification import Classification
from fitfleet.regression import Regression
from fitfleet.train_data import KFoldsTrainData
from fitfleet.utils import ValidationType
from fitfleet.workers import _fold_splits


class _Shared:  # stands in for SharedMemory in direct calls to _fold_splits
    def __init__(self, array):
        self.array = array


def _splits(positions, time_splits):
    td = KFoldsTrainData(model=None, results_type=None, number_of_folds=len(time_splits), folds=_Shared(positions),
                         time_splits=time_splits)
    return list(_fold_splits(td))


@pytest.mark.parametrize("kwargs", [{}, {"gap": 3}, {"test_size": 10}, {"max_train_size": 20},
                                    {"gap": 2, "test_size": 8, "max_train_size": 30}])
def test_splits_match_sklearn(kwargs):
    n = 100
    positions, time_splits = Regression._time_series_folds(n, 5, kwargs.get("gap", 0), kwargs.get("test_size"),
                                                           kwargs.get("max_train_size"))
    ours = _splits(positions, time_splits)
    theirs = list(TimeSeriesSplit(n_splits=5, **kwargs).split(np.zeros(n)))
    assert len(ours) == len(theirs) == 5
    for (train, test), (sk_train, sk_test) in zip(ours, theirs):
        np.testing.assert_array_equal(train, sk_train)
        np.testing.assert_array_equal(test, sk_test)


def test_unused_rows_are_skipped():
    rows = np.arange(0, 60, 2)  # a halving round: every other row
    positions = np.full(60, -1, dtype=np.int64)
    positions[rows], time_splits = Regression._time_series_folds(len(rows), 3, 0, None, None)
    for train, test in _splits(positions, time_splits):
        assert np.isin(train, rows).all() and np.isin(test, rows).all()
        assert train.max() < test.min()


def test_groups_are_time_steps_and_never_split():
    days = np.repeat(np.arange(20), 5)  # 20 days, 5 rows each
    positions, time_splits = Regression._time_series_folds(len(days), 4, 1, None, None, days)
    for train, test in _splits(positions, time_splits):
        assert not np.isin(days[train], days[test]).any()
        assert days[train].max() < days[test].min() - 1  # gap of one day


def test_regression_run():
    X, y = make_regression(n_samples=120, n_features=4, noise=1, random_state=0)
    with Regression() as run:
        run.set(pd.DataFrame(X), y, [LinearRegression()])
        results = run.time_series_split(4, gap=2)
    assert results and all(r.validation == ValidationType.time_series_split for r in results)
    best = results[0]
    assert len(best.fold_sizes) == 4
    # the first block is never tested
    assert best.fold_sizes.sum() == 4 * (120 // 5)
    assert best.metrics["r2"] > 0.9


def test_classification_run_with_groups():
    data = load_iris()
    rng = np.random.default_rng(0)
    order = rng.permutation(len(data.target))
    X, y = pd.DataFrame(data.data[order]), data.target[order]
    weeks = np.repeat(np.arange(30), 5)
    with Classification() as run:
        run.set(X, y, [LogisticRegression(max_iter=500)], groups=weeks)
        results = run.time_series_split(5)
    assert results[0].validation == ValidationType.time_series_split
    assert results[0].fold_sizes.sum() == 5 * 5 * (30 // 6)


def test_halving_search():
    X, y = make_regression(n_samples=400, n_features=4, noise=1, random_state=0)
    with Regression() as run:
        run.set(pd.DataFrame(X), y, [LinearRegression()])
        run.set_hyper_parameters({"fit_intercept": [True, False]})
        run.search("halving", min_rows=60)
        results = run.time_series_split(3)
    assert results


def test_bad_arguments():
    X, y = make_regression(n_samples=30, n_features=2, random_state=0)
    run = Regression()
    run.set(pd.DataFrame(X), y, [LinearRegression()])
    with pytest.raises(ValueError, match="greater than 1"):
        run.time_series_split(1)
    with pytest.raises(ValueError, match="gap"):
        run.time_series_split(3, gap=-1)
    with pytest.raises(ValueError):  # too many splits for 30 rows
        run.time_series_split(10, test_size=5)
    run.close()
