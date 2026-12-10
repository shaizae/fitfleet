"""Save -> load -> predict with fitfleet.SavedModel."""
import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LinearRegression, LogisticRegression

import fitfleet
from fitfleet import Classification, FilteringCriteriaClassification, FilteringCriteriaRegression, Regression


@pytest.fixture(scope="module")
def iris_named():
    data = load_iris(as_frame=True)
    y = data.target.map(dict(enumerate(data.target_names)))  # "setosa", ...
    return data.data, y


@pytest.fixture(scope="module")
def best_classifier(iris_named):
    X, y = iris_named
    with Classification() as run:
        run.random_state = 0
        run.set(X, y, [LogisticRegression(max_iter=500), RandomForestClassifier(n_estimators=20, random_state=0)])
        run.features.standard_scaler()
        run.feature_selection(f_classif, [2, 4])
        run.k_folds(3)
        return run.filter_by(FilteringCriteriaClassification.accuracy)[0]


def test_round_trip_predicts_original_labels(best_classifier, iris_named, tmp_path):
    X, y = iris_named
    path = best_classifier.save_model(str(tmp_path))
    model = fitfleet.load(path)
    assert model.task == "classification"
    assert model.feature_columns == list(X.columns)
    assert sorted(model.class_names) == sorted(y.unique())
    pred = model.predict(X)
    assert set(pred) <= set(y.unique())
    assert (pred == y.to_numpy()).mean() > 0.9
    assert set(model.metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc", "roc_auc_ovr", "log_loss"}
    assert model.fitfleet_version == fitfleet.__version__


def test_predict_picks_columns_by_name(best_classifier, iris_named):
    X, _ = iris_named
    model = best_classifier.to_model()
    shuffled = X[X.columns[::-1]].assign(extra=1)
    np.testing.assert_array_equal(model.predict(shuffled), model.predict(X))


def test_predict_reports_missing_columns(best_classifier, iris_named):
    X, _ = iris_named
    with pytest.raises(KeyError, match="missing"):
        best_classifier.to_model().predict(X.drop(columns=X.columns[0]))


def test_predict_proba_has_a_column_per_class(best_classifier, iris_named):
    X, y = iris_named
    proba = best_classifier.to_model().predict_proba(X.head(5))
    assert sorted(proba.columns) == sorted(y.unique())
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    assert list(proba.index) == list(X.head(5).index)


def test_save_to_explicit_file(best_classifier, tmp_path):
    path = best_classifier.to_model().save(tmp_path / "sub" / "best.joblib")
    assert path == tmp_path / "sub" / "best.joblib" and path.exists()


def test_regression_round_trip(regression_data, tmp_path):
    X, y = regression_data
    with Regression() as run:
        run.set(X, y, [LinearRegression()])
        run.train_test_split(0.8)
        best = run.filter_by(FilteringCriteriaRegression.r2)[0]
    model = fitfleet.load(best.save_model(str(tmp_path)))
    assert model.task == "regression" and model.class_names is None
    np.testing.assert_allclose(model.predict(X), best.model.predict(X.to_numpy()))
    assert "r2" in model.metrics


def test_load_accepts_a_bare_estimator(tmp_path):
    import joblib
    est = LinearRegression().fit([[0], [1]], [0, 1])
    joblib.dump(est, tmp_path / "old.joblib")
    model = fitfleet.load(tmp_path / "old.joblib")
    assert model.task == "regression"
    np.testing.assert_allclose(model.predict(np.array([[2.0]])), [2.0])


def test_predict_takes_a_numpy_array_and_a_single_row(best_classifier, iris_named):
    X, _ = iris_named
    model = best_classifier.to_model()
    rows = X.to_numpy()
    np.testing.assert_array_equal(model.predict(rows), model.predict(X))
    assert list(model.predict(rows[0])) == [model.predict(X).tolist()[0]]  # one 1-D row
    with pytest.raises(ValueError, match="expected 4 columns"):
        model.predict(rows[:, :3])
    assert model.predict_proba(rows[:2]).index.tolist() == [0, 1]  # an array has no index to keep


def test_str_names_the_model_task_validation_and_metrics(best_classifier):
    text = str(best_classifier.to_model())
    assert text.startswith(f"{best_classifier.to_model().name} (classification, ")
    assert "accuracy=" in text


def test_predict_proba_of_a_model_without_it_says_so(regression_data):
    X, y = regression_data
    with Regression() as run:
        run.set(X, y, [LinearRegression()])
        run.k_folds(3)
        result, = run.filter_by()
    with pytest.raises(AttributeError, match="has no predict_proba"):
        result.to_model().predict_proba(X)


def test_mixed_table_model_takes_numpy_rows():
    """A model trained on a mixed table encodes array rows with its schema, like DataFrame rows."""
    import pandas as pd
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"size": rng.normal(size=120), "color": rng.choice(["red", "green", "blue"], 120)})
    y = (X["size"] > 0).astype(int)
    with Classification() as run:
        run.set(X, y, [LogisticRegression()])
        run.k_folds(3)
        result, = run.filter_by()
    model = result.to_model()
    rows = X.to_numpy(dtype=object)
    np.testing.assert_array_equal(model.predict(rows), model.predict(X))
    assert len(model.predict(rows[0])) == 1
    with pytest.raises(ValueError, match="expected 2 columns"):
        model.predict(rows[:, :1])
