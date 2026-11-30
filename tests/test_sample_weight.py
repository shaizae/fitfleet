"""set(sample_weight=): every fit gets its rows' weights and every metric is weighted."""
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.feature_selection import f_regression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, r2_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

import fitfleet
from fitfleet import Classification, Metric, Regression, SaveSettings
from fitfleet import FilteringCriteriaClassification as C
from fitfleet.train_data import fit_weighted, full_estimator, weight_key


@pytest.fixture(scope="module")
def data():
    X, y = make_regression(n_samples=120, n_features=3, noise=10, random_state=0)
    w = np.random.default_rng(0).uniform(0.1, 5, 120)
    return pd.DataFrame(X, columns=["a", "b", "c"]), y, w


def _by_hand(X, y, w, n_splits=3):
    """Weighted fits per fold; weighted r2 of the pooled out-of-fold predictions."""
    truths, preds, weights = [], [], []
    for train, test in KFold(n_splits).split(X):
        model = LinearRegression().fit(X[train], y[train], sample_weight=w[train])
        truths.append(y[test])
        preds.append(model.predict(X[test]))
        weights.append(w[test])
    return r2_score(np.concatenate(truths), np.concatenate(preds), sample_weight=np.concatenate(weights))


def test_k_folds_fits_and_scores_with_weights(data):
    X, y, w = data
    with Regression() as run:
        run.set(X, y, [LinearRegression()], sample_weight=w)
        result, = run.k_folds(3, shuffle=False)
        refitted, = run.refit([result])
    assert result.r2 == pytest.approx(_by_hand(X.to_numpy(), y, w))
    np.testing.assert_allclose(refitted.model.coef_, LinearRegression().fit(X, y, sample_weight=w).coef_)
    assert result.evaluation_rows().endswith(", weighted")
    folds = result.fold_metrics()
    first = slice(0, 40)
    assert folds.loc[1, "r2"] == pytest.approx(
        r2_score(result.target_test[first], result._pred_test[first], sample_weight=result._sample_weight[first]))


def test_weights_change_the_scores(data):
    X, y, w = data
    with Regression() as run:
        run.set(X, y, [LinearRegression()])
        plain, = run.k_folds(3, shuffle=False)
    with Regression() as run:
        run.set(X, y, [LinearRegression()], sample_weight=w)
        weighted, = run.k_folds(3, shuffle=False)
    assert plain.r2 != pytest.approx(weighted.r2)
    assert plain._sample_weight is None


def test_classification_metrics_are_weighted():
    X, y = make_classification(n_samples=200, n_features=5, random_state=0)
    w = np.where(y == 1, 3.0, 1.0)
    with Classification() as run:
        run.set(pd.DataFrame(X), y, [LogisticRegression()], sample_weight=w)
        result, = run.k_folds(4)
    expected = accuracy_score(result.target_test, result._pred_test, sample_weight=result._sample_weight)
    assert result.accuracy == pytest.approx(expected)
    assert result.f1 == pytest.approx(f1_score(result.target_test, result._pred_test, average="weighted",
                                               sample_weight=result._sample_weight))
    assert result.roc_auc == pytest.approx(roc_auc_score(result.target_test, result._predict_score[:, 1],
                                                         sample_weight=result._sample_weight))
    assert Metric(C.roc_auc).of(result) == result.roc_auc
    assert np.allclose(np.sort(result._sample_weight), np.sort(w))  # every row scored once, with its weight


def test_model_without_sample_weight_trains_with_a_warning(data):
    X, y, w = data
    with Regression() as run:
        run.set(X, y, [LinearRegression(), KNeighborsRegressor()], sample_weight=w)
        with pytest.warns(UserWarning, match="KNeighborsRegressor can't take sample_weight"):
            results = run.k_folds(3)
    assert {r.name for r in results} == {"LinearRegression", "KNeighborsRegressor"}
    knn = next(r for r in results if r.name == "KNeighborsRegressor")
    assert knn._sample_weight is not None  # scored with the weights all the same
    with Regression() as run:  # no weights: no warning
        run.set(X, y, [KNeighborsRegressor()])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            run.k_folds(3)


def test_weight_key_through_pipelines():
    assert weight_key(LinearRegression()) == "sample_weight"
    assert weight_key(KNeighborsClassifier()) is None
    pipeline = full_estimator(LinearRegression(), [StandardScaler()], None, 3)
    assert weight_key(pipeline) == "model__sample_weight"
    X, y = np.random.default_rng(0).normal(size=(30, 3)), np.arange(30.0)
    w = np.r_[np.zeros(15), np.ones(15)]
    fitted = fit_weighted(pipeline, X, y, w)
    direct = LinearRegression().fit(StandardScaler().fit_transform(X), y, sample_weight=w)
    np.testing.assert_allclose(fitted.steps[-1][1].coef_, direct.coef_)


def test_weights_with_preprocessing(data):
    X, y, w = data
    with Regression() as run:
        run.set(X, y, [LinearRegression()], sample_weight=w)
        run.features.standard_scaler()
        result, = run.k_folds(3, shuffle=False)
    assert result.r2 == pytest.approx(_by_hand(X.to_numpy(), y, w))  # scaling doesn't change a linear fit


def test_weights_follow_time_sorting_and_feature_selection(data):
    X, y, w = data
    order = np.random.default_rng(1).permutation(len(y))
    days = pd.date_range("2024-01-01", periods=len(y), freq="D")
    with Regression() as run:
        run.set(X.iloc[order], y[order], [LinearRegression()], time=days[order], sample_weight=w[order])
        np.testing.assert_allclose(run.sample_weight, w)  # sorted back into date order with the rows
        run.feature_selection(f_regression, [2])  # holds out the oldest 12 rows
        np.testing.assert_allclose(run.sample_weight, w[12:])
        assert run.time_series_split(3)


def test_halving_train_test_split_and_holdout(data):
    X, y, w = data
    with Regression() as run:
        run.set(X, y, [LinearRegression()], sample_weight=w)
        run.set_hyper_parameters({"fit_intercept": [True, False], "positive": [True, False]})
        run.search("halving", factor=2, min_rows=40)
        assert run.k_folds(3)
        run.search("grid")
        split = run.train_test_split(0.75)[0]
        assert len(split._sample_weight) == 30
        run.time_series_split(3, holdout=20)
        scored, = run.score_holdout()
    np.testing.assert_allclose(scored._sample_weight, w[100:])
    model = LinearRegression(**{k: v for k, v in scored.params.items() if k in ("fit_intercept", "positive")})
    model.fit(X[:100], y[:100], sample_weight=w[:100])
    assert scored.r2 == pytest.approx(r2_score(y[100:], model.predict(X[100:]), sample_weight=w[100:]))


def test_saved_models_are_fitted_with_weights(data, tmp_path):
    X, y, w = data
    with Regression() as run:
        run.set(X, y, [LinearRegression()], sample_weight=w)
        result, = run.k_folds(3, save=SaveSettings(tmp_path, None))
    saved = fitfleet.load(result.saved_files[0])
    np.testing.assert_allclose(saved.predict(X), LinearRegression().fit(X, y, sample_weight=w).predict(X))


def test_custom_metric_gets_the_weights(data):
    X, y, w = data
    seen = []
    total_weight = Metric("total_weight", lambda y_true, pred, proba, weights: seen.append(weights) or 0.0)
    with Regression() as run:
        run.set(X, y, [LinearRegression()], sample_weight=w)
        run.k_folds(3)
        run.filter_by(total_weight, refit=False)
    assert seen and np.allclose(np.sort(seen[0]), np.sort(w))


@pytest.mark.parametrize("weights, message", [
    (np.ones(5), "one value per row"), (np.r_[np.ones(119), np.nan], "missing"), (np.r_[np.ones(119), -1.0], "negative"),
    (np.zeros(120), "0 for every row"), (np.array(["a"] * 120), "numbers"),
])
def test_bad_weights(data, weights, message):
    X, y, _ = data
    with pytest.raises(ValueError, match=message):
        Regression().set(X, y, [LinearRegression()], sample_weight=weights)
    with pytest.raises(TypeError):
        Regression().set(X, y, [LinearRegression()], sample_weight=[1.0] * 120)
