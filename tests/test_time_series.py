"""time_series_split: walk-forward validation, a model never trains on rows after its test block."""
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris, make_regression
from sklearn.feature_selection import f_regression
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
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


@pytest.mark.parametrize("n_splits,gap", [(3, 0), (5, 3), (8, 30)])
def test_min_steps_is_the_smallest_that_splits(n_splits, gap):
    n = Regression._time_series_min_steps(n_splits, gap, None)
    list(TimeSeriesSplit(n_splits=n_splits, gap=gap).split(np.zeros(n)))
    with pytest.raises(ValueError):
        list(TimeSeriesSplit(n_splits=n_splits, gap=gap).split(np.zeros(n - 1)))


@pytest.mark.parametrize("use_groups", [False, True])
def test_halving_rounds_keep_enough_rows_for_the_gap(use_groups):
    # the first halving round (default min_rows) used to be too small for 6 splits with a gap
    X, y = make_regression(n_samples=600, n_features=4, noise=1, random_state=0)
    groups = np.repeat(np.arange(150), 4) if use_groups else None
    with Regression() as run:
        run.set(pd.DataFrame(X), y, [LinearRegression()], groups=groups)
        run.set_hyper_parameters({"fit_intercept": [True, False], "positive": [True, False]})
        run.search("halving", factor=2)
        results = run.time_series_split(6, gap=10)
        log = run.search_log
    assert results and len(log) >= 2
    assert log[0]["rows"] >= Regression._time_series_min_steps(6, 10, None)


def test_halving_min_rows_too_small_is_rejected_before_training():
    X, y = make_regression(n_samples=400, n_features=2, random_state=0)
    run = Regression()
    run.set(pd.DataFrame(X), y, [LinearRegression()])
    run.set_hyper_parameters({"fit_intercept": [True, False]})
    run.search("halving", min_rows=20)
    with pytest.raises(ValueError, match="min_rows"):
        run.time_series_split(5, gap=10)
    run.close()


# ---------------------------------------------------------------- set(time=): sorting and order warnings
def _dated(n=120, seed=0):
    X, y = make_regression(n_samples=n, n_features=3, noise=1, random_state=seed)
    frame = pd.DataFrame(X, columns=["a", "b", "c"])
    frame["date"] = pd.date_range("2024-01-01", periods=n, freq="D")
    order = np.random.default_rng(seed).permutation(n)
    return frame, y, order


def test_time_column_sorts_rows_target_and_groups():
    frame, y, order = _dated()
    weeks = np.arange(len(y)) // 7
    run = Regression()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run.set(frame.iloc[order].reset_index(drop=True), y[order], [LinearRegression()],
                groups=weeks[order], time="date")
    assert not [w for w in caught if "date columns" in str(w.message)]  # set(time=) knows the order
    assert pd.Series(run.time).is_monotonic_increasing
    np.testing.assert_allclose(run.targets.data, y)  # back in date order
    np.testing.assert_array_equal(run.groups, weeks)
    run.close()


def test_time_as_values_and_text_dates():
    frame, y, order = _dated(60)
    text = frame["date"].dt.strftime("%m/%d/%Y").to_numpy()  # sorts wrong as text
    run = Regression()
    run.set(frame[["a", "b", "c"]].iloc[order], y[order], [LinearRegression()], time=text[order])
    np.testing.assert_allclose(run.targets.data, y)
    run.close()


def test_bad_time():
    frame, y, _ = _dated(30)
    run = Regression()
    with pytest.raises(ValueError, match="not a column"):
        run.set(frame, y, [LinearRegression()], time="when")
    with pytest.raises(ValueError, match="one value per row"):
        run.set(frame, y, [LinearRegression()], time=np.arange(5))
    with pytest.raises(ValueError, match="missing"):
        run.set(frame, y, [LinearRegression()], time=np.r_[np.arange(29.0), np.nan])
    run.close()


def test_date_warning_points_to_time_series_split():
    frame, y, _ = _dated(30)
    run = Regression()
    with pytest.warns(UserWarning, match=r"time_series_split\(\)"):
        run.set(frame, y, [LinearRegression()])
    run.close()


def test_unsorted_date_column_warns_in_time_series_split():
    frame, y, order = _dated(80)
    with Regression() as run:
        with pytest.warns(UserWarning, match="date columns"):
            run.set(frame.iloc[order].reset_index(drop=True), y[order], [LinearRegression()])
        with pytest.warns(UserWarning, match="goes back in time"):
            run.time_series_split(3)


def test_repeated_times_without_groups_warn():
    frame, y, _ = _dated(80)
    with Regression() as run:
        run.set(frame, y, [LinearRegression()], time=np.arange(80) // 2)
        with pytest.warns(UserWarning, match="share a time"):
            run.time_series_split(3)


# ---------------------------------------------------------------- classification: classes per split
def test_split_that_trains_on_one_class_is_rejected_before_training():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 3)))
    y = np.r_[np.zeros(40, dtype=int), rng.integers(0, 2, 80)]  # the first third is all class 0
    run = Classification()
    run.set(X, y, [LogisticRegression()])
    with pytest.raises(ValueError, match="split 1 trains only on class 0"):
        run.time_series_split(5)
    assert run._pool is None  # nothing trained
    run.close()


def test_class_a_split_never_trained_on_warns():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(150, 3)))
    y = np.r_[rng.integers(0, 2, 100), rng.integers(0, 3, 50)]  # class 2 shows up late
    with Classification() as run:
        run.set(X, y, [LogisticRegression(max_iter=500)])
        with pytest.warns(UserWarning, match="training rows don't have"):
            results = run.time_series_split(5)
    assert results


# ---------------------------------------------------------------- per-split scores and trend
def test_fold_metrics_have_train_rows_and_trend():
    X, y = make_regression(n_samples=120, n_features=4, noise=1, random_state=0)
    with Regression() as run:
        run.set(pd.DataFrame(X), y, [LinearRegression()])
        best = run.time_series_split(4)[0]
        folds = best.fold_metrics()
        kfold = run.k_folds(4)[0]
    assert list(folds["train_rows"]) == [24, 48, 72, 96]  # training grows split by split
    assert list(folds["rows"]) == [24] * 4
    assert set(best.metric_trend()) == {"r2", "mae", "mse", "rmse", "mape"}
    assert "train_rows" not in kfold.fold_metrics() and kfold.metric_trend() is None


def test_drift_shows_as_a_falling_trend():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 1))
    y = x[:, 0] + rng.normal(size=300) * np.linspace(0.1, 3, 300)  # newer rows are ever noisier
    with Regression() as run:
        run.set(pd.DataFrame(x), y, [LinearRegression()])
        trend = run.time_series_split(5)[0].metric_trend()
    assert trend["r2"] < 0 and trend["mae"] > 0


def test_time_series_report_has_split_section(tmp_path):
    X, y = make_regression(n_samples=120, n_features=3, noise=1, random_state=0)
    with Regression() as run:
        run.set(pd.DataFrame(X), y, [LinearRegression()])
        best = run.refit(run.time_series_split(4)[:1])[0]
    paths = best.save_report(str(tmp_path), "html")
    html = paths[0].read_text(encoding="utf-8")
    assert "walk-forward split" in html and "train_rows" in html


# ---------------------------------------------------------------- hold-out
def test_holdout_is_kept_out_of_every_split_and_scored_once():
    X, y = make_regression(n_samples=150, n_features=4, noise=1, random_state=0)
    with Regression() as run:
        run.set(pd.DataFrame(X), y, [LinearRegression()])
        run.set_hyper_parameters({"fit_intercept": [True, False]})
        results = run.time_series_split(4, gap=3, holdout=30)
        assert all(r.fold_sizes.sum() == 4 * (120 // 5) for r in results)  # only the first 120 rows
        train, test = run._holdout
        np.testing.assert_array_equal(test, np.arange(120, 150))
        np.testing.assert_array_equal(train, np.arange(117))  # minus the gap
        scored, = run.score_holdout()
    assert scored.validation == ValidationType.holdout
    assert len(scored.target_test) == 30 and scored.metrics["r2"] > 0.9
    assert hasattr(scored.model, "predict")  # fitted, ready to use
    reference = clone(scored.model).fit(X[:117], y[:117])  # the same configuration, on the rows before
    np.testing.assert_allclose(scored._pred_test, reference.predict(X[120:]))


def test_holdout_share_and_groups():
    X, y = make_regression(n_samples=200, n_features=3, noise=1, random_state=0)
    days = np.repeat(np.arange(40), 5)
    with Regression() as run:
        run.set(pd.DataFrame(X), y, [LinearRegression(), Ridge()], groups=days)
        run.time_series_split(3, holdout=0.25)
        _, test = run._holdout
        assert set(days[test]) == set(range(30, 40))  # the newest 10 days, whole
        scored = run.score_holdout(run.results)
    assert len(scored) == len(run.results) == 2


def test_holdout_needs_a_time_series_run():
    X, y = make_regression(n_samples=60, n_features=2, random_state=0)
    with Regression() as run:
        run.set(pd.DataFrame(X), y, [LinearRegression()])
        with pytest.raises(ValueError, match="no hold-out"):
            run.score_holdout()
        run.time_series_split(3, holdout=10)
        run.k_folds(3)  # another run: the hold-out is gone
        with pytest.raises(ValueError, match="no hold-out"):
            run.score_holdout()
        for bad in (60, -1, 1.5):
            with pytest.raises(ValueError, match="holdout"):
                run.time_series_split(3, holdout=bad)


def test_holdout_with_halving():
    X, y = make_regression(n_samples=500, n_features=4, noise=1, random_state=0)
    with Regression() as run:
        run.set(pd.DataFrame(X), y, [LinearRegression()])
        run.set_hyper_parameters({"fit_intercept": [True, False], "positive": [True, False]})
        run.search("halving", factor=2)
        results = run.time_series_split(3, holdout=100)
        assert results and len(run.search_log) >= 2
        scored, = run.score_holdout()
    assert len(scored.target_test) == 100


# ---------------------------------------------------------------- feature_selection with time
def test_feature_selection_holds_out_the_oldest_rows_with_time():
    frame, y, _ = _dated(100)
    with Regression() as run:
        run.set(frame[["a", "b", "c"]], y, [LinearRegression()], time=frame["date"])
        run.feature_selection(f_regression, [2])
        assert run.time[0] == frame["date"].to_numpy()[10]  # the first 10 days were used for the selection
        np.testing.assert_allclose(run.targets.data, y[10:])
        assert run.time_series_split(3)
    with Regression() as run:  # no time: a random 10%, as before
        run.set(frame[["a", "b", "c"]], y, [LinearRegression()])
        run.feature_selection(f_regression, [2])
        assert not np.allclose(run.targets.data, y[10:])


def test_feature_selection_oldest_groups():
    X, y = make_regression(n_samples=200, n_features=3, random_state=0)
    days = np.repeat(np.arange(20), 10)
    with Regression() as run:
        run.set(pd.DataFrame(X), y, [LinearRegression()], groups=days)
        run.feature_selection(f_regression, [2], oldest=True)
        assert set(run.groups) == set(range(2, 20))  # days 0 and 1 held out, whole


@pytest.mark.filterwarnings("ignore:Only one class is present in y_true")  # the hold-out is all class 2
def test_score_holdout_classification_scores_probabilities():
    """A classifier scored on the hold-out gets probabilities, one column per class, aligned even when
    the rows before the hold-out lack a class."""
    data = load_iris()
    rng = np.random.default_rng(0)
    early = rng.permutation(np.flatnonzero(data.target < 2))  # classes 0 and 1, mixed
    order = np.concatenate([early, np.flatnonzero(data.target == 2)[:20]])  # the hold-out: class 2 only
    X, y = pd.DataFrame(data.data[order]), data.target[order]
    with Classification() as run:
        run.set(X, y, [LogisticRegression(max_iter=500)])
        run.time_series_split(3, holdout=20)
        scored, = run.score_holdout()
    assert scored.validation == ValidationType.holdout
    assert scored._predict_score.shape == (20, 3)
    np.testing.assert_allclose(scored._predict_score[:, 2], 0)  # class 2: never seen before the hold-out
    np.testing.assert_allclose(scored._predict_score.sum(axis=1), 1)
