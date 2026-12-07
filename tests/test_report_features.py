"""Reports and results name the features each configuration used (feature selection's choice)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from fitfleet import Classification, ReportFormat, SaveSettings


def iris():
    d = load_iris()
    names = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    return pd.DataFrame(d.data, columns=names), pd.Series(d.target)


@pytest.fixture(scope="module")
def brute_force_run():
    X, y = iris()
    with Classification() as run:
        run.random_state = 0
        run.set(X, y, [DecisionTreeClassifier(random_state=0)])
        run.brute_force_features()
        run.k_folds(3)
        yield run, list(X.columns)


def test_every_result_names_its_features_without_refit(brute_force_run):
    run, columns = brute_force_run
    for r in run.results:
        names = r.feature_names()
        if r.features_index is None:
            assert names is None and r.features_text() == "all (4)"
        else:
            assert names == [columns[i] for i in r.features_index]
            assert r.features_text() == f"{len(names)}: " + ", ".join(names)


def test_filter_by_results_name_their_features(brute_force_run):
    run, columns = brute_force_run
    for best in run.filter_by(top=3):
        expected = None if best.features_index is None else [columns[i] for i in best.features_index]
        assert best.feature_names() == expected


def test_experiment_text_report_lists_the_features(brute_force_run):
    run, _ = brute_force_run
    report = run.experiment_report()
    table = report.leaderboard_table(top=20)
    assert "features" in table.splitlines()[0]
    for features in report.leaderboard["features"].head(20):
        assert features in table


def test_experiment_html_report_lists_the_features(brute_force_run, tmp_path):
    run, _ = brute_force_run
    report = run.experiment_report()
    paths = report.save_report(tmp_path, ReportFormat.html)
    html = next(p for p in paths if str(p).endswith(".html")).read_text(encoding="utf-8")
    for features in report.leaderboard["features"].head(10):
        assert features in html


def test_result_report_has_a_features_row(brute_force_run, tmp_path):
    run, _ = brute_force_run
    best, = run.filter_by(top=1)
    paths = best.save_report(tmp_path, ReportFormat.html)
    html = next(p for p in paths if str(p).endswith(".html")).read_text(encoding="utf-8")
    assert best.features_text() in html


def test_report_saved_by_a_worker_names_the_features(tmp_path):
    X, y = iris()
    with Classification() as run:
        run.random_state = 0
        run.set(X, y, [LogisticRegression(max_iter=500)])
        run.brute_force_features()
        results = run.train_test_split(save=SaveSettings(tmp_path, ReportFormat.html, model=False))
    one_feature = next(r for r in results if r.features_index is not None and len(r.features_index) == 1)
    expected = one_feature.features_text()
    assert expected.startswith("1: ")
    pages = [p.read_text(encoding="utf-8") for p in tmp_path.rglob("*.html")]
    assert any(expected in page for page in pages)


def test_features_after_polynomial_expansion_are_x_indexes():
    X, y = iris()
    with Classification() as run:
        run.random_state = 0
        run.set(X, y, [DecisionTreeClassifier(random_state=0)])
        run.features.polynomial_features(2)
        run.feature_selection(f_classif, [3, 5])
        run.train_test_split()
        picked = [r for r in run.results if r.features_index is not None]
    assert picked
    for r in picked:
        assert r.feature_names() == [f"x{i}" for i in r.features_index]


def test_results_pickled_before_n_columns_existed_fall_back_to_x_indexes():
    from fitfleet.results.classification import ClassificationResults
    r = ClassificationResults(LogisticRegression())
    r.features_index = [0, 2]
    r.feature_columns = ["a", "b", "c"]
    del r.__dict__["n_columns"]
    assert r.feature_names() == ["x0", "x2"]
    assert r.features_text() == "2: x0, x2"
