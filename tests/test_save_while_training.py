"""save=SaveSettings(...) on train_test_split / k_folds: workers save each configuration's model and report
as soon as it is trained, so nothing waits for the whole run."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

import fitfleet
from fitfleet import ReportFormat, SaveSettings
from fitfleet.classification import Classification
from fitfleet.regression import Regression


def _folders(run):
    return sorted(p for p in run.save_folder.iterdir() if p.is_dir())


def test_train_test_split_saves_every_configuration(classifier, iris_data, tmp_path):
    X, y = iris_data
    results = classifier.train_test_split(0.8, save=SaveSettings(tmp_path, ReportFormat.pdf))

    folders = _folders(classifier)
    assert run_folder_is_under(classifier, tmp_path)
    assert [f.name for f in folders] == ["0001_RandomForestClassifier", "0002_SVC"]
    for result in results:
        assert not result.save_errors
        kinds = sorted(p.suffix for p in result.saved_files)
        assert kinds == [".joblib", ".pdf"]
        assert all(p.exists() for p in result.saved_files)
        # the run's results stay light: the fitted model was saved, not shipped back
        assert not hasattr(result.model, "estimators_") and not hasattr(result.model, "support_")

    model = fitfleet.load(next(p for p in results[0].saved_files if p.suffix == ".joblib"))
    assert model.feature_columns == list(X.columns)
    assert len(model.predict(X)) == len(X)


def test_train_test_split_saved_model_matches_refit(iris_data, tmp_path):
    X, y = iris_data
    with Classification() as run:
        run.random_state = 0
        run.set(X, y, [LogisticRegression(max_iter=500)])
        results = run.train_test_split(0.7, save=SaveSettings(tmp_path, None))
        saved = fitfleet.load(results[0].saved_files[0])
        refitted = run.refit(results)[0].to_model()
    np.testing.assert_array_equal(saved.predict(X), refitted.predict(X))


def test_k_folds_saves_models_fitted_on_all_rows(regression_data, tmp_path):
    X, y = regression_data
    with Regression() as run:
        run.set(X, y, [LinearRegression()])
        run.features.standard_scaler()  # the saved model carries the scaler (a Pipeline)
        results = run.k_folds(3, save=SaveSettings(tmp_path, "html"))
        saved = fitfleet.load(next(p for p in results[0].saved_files if p.suffix == ".joblib"))
        refitted = run.refit(results)[0].to_model()
    assert sorted(p.suffix for p in results[0].saved_files) == [".html", ".joblib"]
    np.testing.assert_allclose(saved.predict(X), refitted.predict(X))


def test_time_series_split_saves_models_fitted_on_all_rows(regression_data, tmp_path):
    X, y = regression_data
    with Regression() as run:
        run.set(X, y, [LinearRegression()])
        results = run.time_series_split(3, holdout=10, save=SaveSettings(tmp_path, None))
        assert run.save_folder.name.startswith("Regression_time_series_split_")
        saved = fitfleet.load(results[0].saved_files[0])
        refitted = run.refit(results)[0].to_model()
    assert [p.suffix for p in results[0].saved_files] == [".joblib"]
    np.testing.assert_allclose(saved.predict(X), refitted.predict(X))


def test_models_only_and_no_saving_by_default(classifier, tmp_path):
    results = classifier.k_folds(3)
    assert classifier.save_folder is None
    assert all(r.saved_files is None for r in results)

    results = classifier.k_folds(3, save=SaveSettings(tmp_path, None))
    assert all([p.suffix for p in r.saved_files] == [".joblib"] for r in results)


def test_halving_saves_only_the_last_round(iris_data, tmp_path):
    X, y = iris_data
    with Classification() as run:
        run.set(X, y, [RandomForestClassifier(n_estimators=5, random_state=0)])
        run.set_hyper_parameters({"max_depth": [1, 2, 3, 4, 5, 6, 7, 8, 9]})
        run.search("halving", factor=3, min_rows=30)
        results = run.k_folds(3, save=SaveSettings(tmp_path, None))
        last_round = run.search_log[-1]["configurations"]
    assert len(run.search_log) > 1
    assert len(_folders(run)) == last_round == len(results[-last_round:])


def test_mixed_table_saved_model_predicts_raw_rows(tmp_path):
    rng = np.random.default_rng(0)
    n = 120
    X = pd.DataFrame({"city": rng.choice(["Rome", "Paris", "Oslo"], n), "income": rng.normal(50, 10, n)})
    y = (X["city"] == "Rome").astype(int)
    with Classification() as run:
        run.set(X, y, [LogisticRegression(max_iter=500)])
        results = run.k_folds(3, save=SaveSettings(tmp_path, None))
    model = fitfleet.load(results[0].saved_files[0])
    assert len(model.predict(X.head(5))) == 5


def test_report_only(classifier, tmp_path):
    results = classifier.k_folds(3, save=SaveSettings(tmp_path, ReportFormat.html, model=False))
    assert all([p.suffix for p in r.saved_files] == [".html"] for r in results)


def test_leave_one_out_takes_save(iris_data, tmp_path):
    X, y = iris_data
    with Classification() as run:
        run.set(X.iloc[::5], y.iloc[::5], [LogisticRegression(max_iter=500)])
        results = run.leave_one_out(SaveSettings(tmp_path, None))
    assert [p.suffix for p in results[0].saved_files] == [".joblib"]


def test_save_settings_needs_something_to_save(classifier, tmp_path):
    with pytest.raises(ValueError, match="saves nothing"):
        SaveSettings(tmp_path, None, model=False)
    with pytest.raises(ValueError, match="report format"):
        SaveSettings(tmp_path, "docx")
    with pytest.raises(TypeError):
        SaveSettings(tmp_path)  # report_format is required
    with pytest.raises(TypeError, match="SaveSettings"):
        classifier.k_folds(3, save=str(tmp_path))


def run_folder_is_under(run, root) -> bool:
    return run.save_folder.parent == root and run.save_folder.name.startswith("Classification_train_test_split_")
