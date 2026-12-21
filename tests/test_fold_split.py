"""k_folds splits a configuration's folds over several tasks when there are too few configurations
to keep every worker busy (BaseML.split_folds), and joins the parts into the result one task gives."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from fitfleet import Classification, Regression, SaveSettings
from fitfleet.results.classification import ClassificationResults
from fitfleet.train_data import KFoldsTrainData, TrainData
from fitfleet.utils import create_shared_memory
from fitfleet.workers import _fold_splits


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(n_samples=160, n_features=5, n_informative=3, random_state=0)
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(5)]), y


def _models():
    return [LogisticRegression(max_iter=500), DecisionTreeClassifier(random_state=0), DummyClassifier()]


def _spy_tasks(monkeypatch, cls=Classification):
    sent = []
    original = cls._run

    def spy(self, func, tasks, desc):
        sent.append(sorted((t.candidate_id, t.fold_range) for t in tasks))
        return original(self, func, tasks, desc)

    monkeypatch.setattr(cls, "_run", spy)
    return sent


def _run(task, X, y, models, split, repeats=1, save=None, search=None):
    with task() as run:
        run.random_state = 0
        run.split_folds = split
        run.set(X, y, models)
        if search:
            run.search(search, min_rows=40)
        return run.k_folds(4, repeats=repeats, save=save)


def _assert_same(split, whole):
    assert len(split) == len(whole)
    for a, b in zip(split, whole):
        assert a.name == b.name and a.n_repeats == b.n_repeats
        np.testing.assert_array_equal(a.target_test, b.target_test)
        np.testing.assert_array_equal(a._pred_test, b._pred_test)
        np.testing.assert_array_equal(a.fold_sizes, b.fold_sizes)
        if getattr(b, "_predict_score", None) is not None:  # classification probabilities
            np.testing.assert_allclose(a._predict_score, b._predict_score)
        assert a.metrics == pytest.approx(b.metrics, nan_ok=True)
        assert a.evaluation_rows() == b.evaluation_rows()
        assert a.fit_time > 0 and not hasattr(a, "fold_start")


@pytest.mark.parametrize("repeats", [1, 2])
def test_split_folds_give_the_result_of_one_task_per_configuration(data, repeats):
    X, y = data
    Classification.process_limit(2)  # 3 configurations, 2 workers x 4 tasks: 3 fold ranges each
    _assert_same(_run(Classification, X, y, _models(), True, repeats),
                 _run(Classification, X, y, _models(), False, repeats))


def test_split_folds_regression():
    X, y = make_regression(n_samples=120, n_features=3, noise=5, random_state=0)
    X = pd.DataFrame(X)
    Regression.process_limit(2)
    models = [LinearRegression(), DecisionTreeRegressor(random_state=0)]
    _assert_same(_run(Regression, X, y, models, True, 2), _run(Regression, X, y, models, False, 2))


def test_split_folds_with_halving_search(data):
    """Halving rounds train on part of the rows (fold id -1 for the others): split the same way."""
    X, y = data
    Classification.process_limit(2)
    _assert_same(_run(Classification, X, y, _models(), True, search="halving"),
                 _run(Classification, X, y, _models(), False, search="halving"))


@pytest.mark.parametrize("task", [Classification, Regression])
def test_parts_are_scored_once_after_they_are_joined(data, monkeypatch, task):
    """The workers send back each part's predictions unscored; weights still reach the metrics."""
    X, y = data
    task.process_limit(2)
    parts, original = [], task._run

    def spy(self, func, tasks, desc):
        results = original(self, func, tasks, desc)
        parts.extend(results)
        return results

    monkeypatch.setattr(task, "_run", spy)
    models = [DecisionTreeClassifier(random_state=0) if task is Classification else DecisionTreeRegressor(random_state=0)]
    weights, scored = np.linspace(0.5, 2, len(y)), []
    for split in (True, False):
        with task() as run:
            run.random_state, run.split_folds = 0, split
            run.set(X, y, models, sample_weight=weights)
            scored.append(run.k_folds(4))
    unscored = task.results_type(models[0]).metrics
    assert len(parts) == 4 + 1
    assert all(p.metrics == pytest.approx(unscored, nan_ok=True) for p in parts[:4])
    assert all(p._pred_test is not None and p._sample_weight is not None for p in parts[:4])
    _assert_same(*scored)


def test_few_configurations_split_their_folds(data, monkeypatch):
    X, y = data
    Classification.process_limit(2)
    sent = _spy_tasks(monkeypatch)
    _run(Classification, X, y, _models(), True, repeats=2)
    # 3 configurations, 2 workers x 4 tasks -> ceil(8 / 3) = 3 ranges of the 4 folds x 2 repeats;
    # a range may cross from one repeat into the next
    ranges = [(0, 3), (3, 6), (6, 8)]
    assert sent == [[(c, r) for c in range(3) for r in ranges]]


def test_very_few_configurations_train_one_fold_per_task(data, monkeypatch):
    X, y = data
    Classification.process_limit(2)
    sent = _spy_tasks(monkeypatch)
    with Classification() as run:
        run.random_state = 0
        run.set(X, y, [LogisticRegression(max_iter=500)])  # 1 configuration, 2 workers x 4 tasks
        run.k_folds(4, repeats=2)
    assert sent == [[(0, (k, k + 1)) for k in range(8)]]


def test_enough_configurations_are_not_split(data, monkeypatch):
    X, y = data
    Classification.process_limit(1)
    sent = _spy_tasks(monkeypatch)
    with Classification() as run:
        run.random_state = 0
        run.tasks_per_worker = 2  # 3 configurations >= 1 worker x 2 tasks
        run.set(X, y, _models())
        run.k_folds(4)
    assert sent == [[(c, None) for c in range(3)]]


def test_saving_tasks_keep_every_fold(data, monkeypatch, tmp_path):
    """A saved model and report need every fold: such a task is never split."""
    X, y = data
    Classification.process_limit(2)
    sent = _spy_tasks(monkeypatch)
    saved = _run(Classification, X, y, _models(), True, save=SaveSettings(tmp_path, None))
    assert sent == [[(c, None) for c in range(3)]]
    _assert_same(_run(Classification, X, y, _models(), True), saved)


@pytest.mark.parametrize("configurations, workers, per_worker, splits, repeats, pieces", [
    (14, 16, 4, 5, 1, 5),     # too few configurations: one fold per task
    (100, 16, 4, 5, 1, 1),    # enough already: unchanged
    (20, 16, 4, 5, 1, 4),     # in between: 4 fold ranges of 5 folds
    (100, 16, 4, 5, 3, 3),    # repeats always train in parallel
    (2, 4, 4, 150, 1, 8),     # leave-one-out style: no more pieces than needed
])
def test_fold_pieces(configurations, workers, per_worker, splits, repeats, pieces):
    run = Classification()
    run._process_limit, run.tasks_per_worker = workers, per_worker
    assert run._fold_pieces(configurations, splits, repeats) == pieces
    run.split_folds = False
    assert run._fold_pieces(configurations, splits, repeats) == repeats


@pytest.mark.parametrize("repeats", [1, 2])
def test_fold_range_runs_only_its_folds(repeats):
    rng = np.random.default_rng(0)
    ids = rng.integers(-1, 3, size=(repeats, 90) if repeats > 1 else 90)  # -1 = row not used
    folds = create_shared_memory(ids, f"fold_range_test_{repeats}")
    try:
        common = dict(model=None, results_type=ClassificationResults, features=None, target=None,
                      number_of_folds=3, folds=folds, repeats=repeats)
        every = list(_fold_splits(KFoldsTrainData(**common)))
        assert len(every) == 3 * repeats
        for start, stop in [(0, 1), (1, 3), (2, 3 * repeats)]:
            part = list(_fold_splits(KFoldsTrainData(**common, fold_range=(start, stop))))
            assert len(part) == stop - start
            for (train_a, test_a), (train_b, test_b) in zip(part, every[start:stop]):
                np.testing.assert_array_equal(train_a, train_b)
                np.testing.assert_array_equal(test_a, test_b)
    finally:
        folds.unlink()


def test_cost_counts_the_folds_of_the_range():
    one = TrainData(DecisionTreeClassifier(), ClassificationResults).cost()
    task = KFoldsTrainData(DecisionTreeClassifier(), ClassificationResults, number_of_folds=5, repeats=3)
    assert task.cost() == 15 * one
    assert KFoldsTrainData(DecisionTreeClassifier(), ClassificationResults, number_of_folds=5, repeats=3,
                           fold_range=(4, 6)).cost() == 2 * one
