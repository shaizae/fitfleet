"""One configuration that raises doesn't cost the run the others (BaseML.on_error), and set() takes NumPy."""
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from fitfleet import Classification
from fitfleet.base import MAX_FAILURE_RECORDS
from fitfleet.tracking import Status
from fitfleet.utils import SharedMemory


class UnpicklableError(Exception):
    def __init__(self, a, b):  # pickle rebuilds exceptions from args: this one can't be rebuilt
        super().__init__(f"{a} and {b}")


class RaisesUnpicklable(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        raise UnpicklableError("left", "right")


class FailsWithColumns(ClassifierMixin, BaseEstimator):
    """Fails on feature subsets of `bad` columns only."""
    def __init__(self, bad=4):
        self.bad = bad

    def fit(self, X, y):
        if X.shape[1] == self.bad:
            raise ValueError("too many columns")
        self.tree_ = DecisionTreeClassifier(random_state=0).fit(X, y)
        self.classes_ = self.tree_.classes_
        return self

    def predict(self, X):
        return self.tree_.predict(X)


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(Classification, "_process_limit", 2)
    data = load_iris()
    with Classification() as c:
        c.random_state = 0
        c.set(pd.DataFrame(data.data, columns=list("abcd")), data.target, [DecisionTreeClassifier(random_state=0)])
        yield c
    assert SharedMemory._shms == {}


def runs(c, how):
    return {"k_folds": lambda: c.k_folds(3), "split": lambda: c.train_test_split(0.7)}[how]()


@pytest.mark.parametrize("how", ["k_folds", "split"])
def test_bad_configuration_is_left_out(run, how):
    run.set_hyper_parameters({"max_depth": [1, -5, 3]})
    with pytest.warns(UserWarning, match=r"1 configuration\(s\) failed.*max_depth.*-5") as caught:
        results = runs(run, how)
    assert any(w.filename == __file__ for w in caught if "failed" in str(w.message))
    assert [r.candidate_id for r in results] == [0, 2]
    assert run.results is results
    (failed,) = run.failed_configurations
    assert failed["model"] == "DecisionTreeClassifier" and failed["params"] == {"max_depth": -5}
    assert failed["error"].startswith("InvalidParameterError: ")
    (cause,) = run._execution.log().root_causes()
    assert "#1" in cause.stage_name and "RemoteTraceback" in cause.traceback
    assert run._execution.status is Status.PASSED
    assert "CONTAINED FAILURE" in run.execution_log
    assert len(run.experiment_report().leaderboard) == 2
    pool = run._pool
    assert pool is not None

    run.set_hyper_parameters({"max_depth": [1, 3]})
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        good = runs(run, how)
    assert run.failed_configurations == [] and run._pool is pool
    assert [r.accuracy for r in good] == [r.accuracy for r in results]  # the failure changed nothing else


def test_time_series_split_skips_too(run):
    data = load_iris()
    order = np.random.default_rng(0).permutation(150)
    run.set(data.data[order], data.target[order], [DecisionTreeClassifier()])
    run.set_hyper_parameters({"max_depth": [-5, 3]})
    with pytest.warns(UserWarning, match="failed"):
        assert [r.candidate_id for r in run.time_series_split(3)] == [1]


@pytest.mark.parametrize("search", [{}, {"strategy": "halving", "min_rows": 30}])
def test_every_configuration_failing_raises_the_first_error(run, search):
    if search:
        run.search(**search)
    run.set_hyper_parameters({"max_depth": [-1, -2, -3, -4, -5]})
    with pytest.raises(ValueError, match="max_depth") as error:
        run.k_folds(3)
    assert "every configuration failed (5)" in error.value.__notes__[0]
    assert len(run.failed_configurations) == 5
    assert run._execution.status is Status.FAILED


def test_on_error_raise_stops_and_is_checked(run):
    run.set_hyper_parameters({"max_depth": [1, -5]})
    run.on_error = "raise"
    with pytest.raises(ValueError, match="max_depth"):
        run.k_folds(3)
    assert run._pool is None
    run.on_error = "ignore"
    with pytest.raises(ValueError, match="on_error"):
        run.k_folds(3)


def test_error_that_cannot_be_pickled(run):
    data = load_iris()
    run.set(data.data, data.target, [RaisesUnpicklable(), LogisticRegression(max_iter=300)])
    with pytest.warns(UserWarning, match="left and right"):
        assert len(run.k_folds(3)) == 1
    assert run.failed_configurations[0]["error"] == "RuntimeError: UnpicklableError: left and right"
    (cause,) = run._execution.log().root_causes()
    assert "in fit" in cause.traceback


def test_log_records_are_capped(run):
    n = MAX_FAILURE_RECORDS + 5
    run.set_hyper_parameters({"max_depth": [3, *range(-n, 0)]})
    with pytest.warns(UserWarning, match=f"{n} configuration"):
        run.train_test_split(0.7)
    assert len(run.failed_configurations) == n
    assert len(run._execution.log().root_causes()) == MAX_FAILURE_RECORDS


def test_halving_drops_failures(run):
    run.search("halving", min_rows=30, factor=2)
    run.set_hyper_parameters({"max_depth": [1, 2, 3, 4, -5, -6]})
    with pytest.warns(UserWarning, match="2 configuration"):
        results = run.k_folds(3)
    assert results and all(r.model.max_depth > 0 for r in results)


@pytest.mark.parametrize("direction, bad", [("forward", 2), ("backward", 4)])
def test_greedy_selection_goes_on(run, direction, bad):
    data = load_iris()
    run.set(data.data, data.target, [FailsWithColumns(bad)])
    run.forward_selection() if direction == "forward" else run.backward_elimination()
    with pytest.warns(UserWarning, match="too many columns"):
        results = run.k_folds(3)
    assert results and all(len(r.features_index) != bad for r in results)


@pytest.mark.parametrize("pruner", [None, "halving"])
def test_optuna_marks_the_trial_failed(run, pruner):
    optuna = pytest.importorskip("optuna")
    run.search("optuna", n_iter=6, batch=1, pruner=pruner, min_rows=30)
    run.set_hyper_parameters({"max_depth": [1, 2, 3, -5, -6, -7]})
    with pytest.warns(UserWarning, match="failed"):
        results = run.k_folds(3)
    assert all(r.model.max_depth > 0 for r in results)
    states = [t.state for t in run.study.trials]
    assert states.count(optuna.trial.TrialState.FAIL) >= len(run.failed_configurations) > 0


# ---------------------------------------------------------------- NumPy input

def test_numpy_features_score_like_a_dataframe(run):
    data = load_iris()
    run.k_folds(3)
    expected = run.results[0].accuracy
    run.set(data.data, data.target, [DecisionTreeClassifier(random_state=0)])
    assert list(run.features.columns) == ["x0", "x1", "x2", "x3"]
    assert np.shares_memory(run.features.raw_data, data.data)  # wrapped, not copied
    before = data.data.copy()
    run.features.standard_scaler()
    run.set(data.data, data.target, [DecisionTreeClassifier(random_state=0)])
    run.k_folds(3)
    assert run.results[0].accuracy == expected
    assert (data.data == before).all()
    (best,) = run.filter_by(top=1)
    assert len(best.model.predict(data.data)) == 150


def test_numpy_with_text_and_time_columns(run):
    rng = np.random.default_rng(0)
    X = np.empty((60, 2), dtype=object)
    X[:, 0], X[:, 1] = rng.permutation(60).astype(float), rng.choice(["red", "blue"], 60)
    y = np.array([0, 1] * 30)
    run.set(X, y, [DecisionTreeClassifier()], time="x0")
    assert run.features.schema.categorical_index == [1]
    assert (run.features.raw_data[:, 0] == np.arange(60)).all()
    assert (run.targets.data == y[np.argsort(X[:, 0].astype(float))]).all()


def test_features_of_the_wrong_shape_or_type():
    c = Classification()
    with pytest.raises(ValueError, match="2-D"):
        c.set(np.arange(5), np.arange(5), [])
    with pytest.raises(TypeError, match="DataFrame or a 2-D numpy array, not list"):
        c.set([[1], [2]], np.arange(2), [])
