"""Metric: every built-in metric from the FilteringCriteria enums, your own metrics, and ranking /
filtering by any of them."""
import math

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as sk
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from fitfleet import Classification, Metric, Regression
from fitfleet import FilteringCriteriaClassification as C, FilteringCriteriaRegression as R
from fitfleet.metrics import resolve
from sklearn_compat import logistic_strength

Y = np.array([0, 0, 1, 1, 1, 0])
PRED = np.array([0, 1, 1, 1, 0, 0])
PROBA = np.array([[.9, .1], [.4, .6], [.2, .8], [.3, .7], [.6, .4], [.8, .2]])
Y3 = np.array([0, 1, 2, 2, 1, 0])
PROBA3 = np.array([[.7, .2, .1], [.2, .6, .2], [.1, .2, .7], [.2, .3, .5], [.5, .4, .1], [.6, .3, .1]])
YR, PR = np.array([3., 1., 4., 1., 5.]), np.array([2.5, 1.5, 3., 1., 6.])


@pytest.mark.parametrize("criteria, expected", [
    (C.accuracy, sk.accuracy_score(Y, PRED)),
    (C.f1, sk.f1_score(Y, PRED, average="weighted")),
    (C.balanced_accuracy, sk.balanced_accuracy_score(Y, PRED)),
    (C.macro_f1, sk.f1_score(Y, PRED, average="macro")),
    (C.mcc, sk.matthews_corrcoef(Y, PRED)),
    (C.cohen_kappa, sk.cohen_kappa_score(Y, PRED)),
    (C.roc_auc, sk.roc_auc_score(Y, PROBA[:, 1])),
    (C.average_precision, sk.average_precision_score(Y, PROBA[:, 1])),
    (C.brier, sk.brier_score_loss(Y, PROBA[:, 1])),
    (C.log_loss, sk.log_loss(Y, PROBA)),
])
def test_every_binary_metric_matches_sklearn(criteria, expected):
    assert Metric(criteria).compute(Y, PRED, PROBA) == pytest.approx(expected)


def test_multiclass_and_probability_rules():
    pred3 = PROBA3.argmax(1)
    assert Metric(C.roc_auc_ovr).compute(Y3, pred3, PROBA3) == pytest.approx(
        sk.roc_auc_score(Y3, PROBA3, multi_class="ovr", average="macro"))
    assert math.isnan(Metric(C.roc_auc).compute(Y3, pred3, PROBA3))  # binary only
    assert math.isnan(Metric(C.roc_auc_ovr).compute(Y, PRED, PROBA))  # multiclass only
    assert math.isnan(Metric(C.log_loss).compute(Y, PRED))  # no predict_proba


@pytest.mark.parametrize("criteria, expected", [
    (R.r2, sk.r2_score(YR, PR)), (R.mae, sk.mean_absolute_error(YR, PR)),
    (R.rmse, math.sqrt(sk.mean_squared_error(YR, PR))), (R.median_ae, sk.median_absolute_error(YR, PR)),
    (R.max_error, sk.max_error(YR, PR)), (R.mape, sk.mean_absolute_percentage_error(YR, PR)),
    (R.explained_variance, sk.explained_variance_score(YR, PR)),
])
def test_every_regression_metric_matches_sklearn(criteria, expected):
    assert Metric(criteria).compute(YR, PR) == pytest.approx(expected)
    assert math.isnan(Metric(R.mape).compute(np.array([0., 1.]), np.array([1., 1.])))  # a target of 0


def test_directions():
    assert {c for c in C if not c.maximize} == {C.brier, C.log_loss}
    assert {r for r in R if r.maximize} == {R.r2, R.explained_variance}


def test_every_enum_member_is_built_in():
    for criteria in [*C, *R]:
        assert Metric(criteria).name == criteria.value


def test_custom_metric():
    errors = Metric("errors", lambda y, pred, proba, w: float((y != pred).sum()), maximize=False)
    assert errors.compute(Y, PRED) == 2 and not errors.maximize
    assert math.isnan(Metric("broken", lambda y, pred, proba, w: 1 / 0).compute(Y, PRED))
    with pytest.raises(TypeError):
        Metric("no_function")
    with pytest.raises(TypeError):
        Metric(C.mcc, lambda y, pred, proba, w: 0)


def test_resolve():
    assert resolve("mcc", "classification") == C.mcc
    assert resolve(R.mae, "regression").name == "mae"
    with pytest.raises(ValueError, match="is a regression metric"):
        resolve("r2", "classification")
    with pytest.raises(ValueError, match="is a classification metric"):
        resolve(Metric(C.roc_auc), "regression")
    with pytest.raises(ValueError, match="not a classification metric"):
        resolve("nope", "classification")
    with pytest.raises(TypeError):
        resolve(5, "classification")


# ---------------------------------------------------------------- runs
@pytest.fixture(scope="module")
def imbalanced():
    X, y = make_classification(n_samples=300, n_features=6, weights=[0.85], random_state=0)
    return pd.DataFrame(X), y


@pytest.fixture
def run(imbalanced):
    X, y = imbalanced
    with Classification() as run:
        run.random_state = 0
        # SVC has no predict_proba: probability metrics are NaN for it
        run.set(X, y, [LogisticRegression(), DecisionTreeClassifier(random_state=0), SVC()])
        run.set_hyper_parameters({**logistic_strength(0.01, 1.0), "max_depth": [1, 4]})
        run.k_folds(3)
        yield run


def test_result_extra_metrics_come_from_metric(run):
    result = run.filter_by(C.roc_auc, refit=False)[0]
    extra = result.extra_metrics
    assert set(extra) >= {"balanced_accuracy", "mcc"} and not {"roc_auc", "log_loss"} & set(extra)  # main metrics
    assert result.roc_auc == pytest.approx(sk.roc_auc_score(result.target_test, result._predict_score[:, 1]))
    assert result.log_loss == pytest.approx(sk.log_loss(result.target_test, result._predict_score))
    assert extra["mcc"] == pytest.approx(sk.matthews_corrcoef(result.target_test, result._pred_test))


def test_filter_by_any_metric(run):
    ranked = run.filter_by("roc_auc", top=100, refit=False)
    aucs = [sk.roc_auc_score(r.target_test, r._predict_score[:, 1]) for r in ranked]
    assert aucs == sorted(aucs, reverse=True)
    assert all(r.name != "SVC" for r in ranked)  # no predict_proba: left out
    good = run.filter_by(C.roc_auc, at_least=aucs[1], refit=False)
    assert len(good) >= 2
    assert len(run.filter_by(C.log_loss, at_most=0.5, top=1, refit=False)) <= 1
    assert run.filter_by(C.accuracy, at_least=2.0, refit=False) == []


@pytest.mark.parametrize("task, criteria, values, best", [
    ("classification", C.accuracy, (0.7, 0.9), 1),
    ("regression", R.r2, (0.5, 0.8), 1),
    ("regression", R.mae, (0.5, 0.2), 1),  # lower is better
    ("regression", R.mae, (0.1, 0.2), 0),
])
def test_filter_by_follows_the_metric_direction(classifier, regression_class, task, criteria, values, best):
    from fitfleet.results.classification import ClassificationResults
    from fitfleet.results.regression import RegressionResults
    run, results_type = ((classifier, ClassificationResults) if task == "classification"
                         else (regression_class, RegressionResults))
    results = [results_type(LinearRegression()) for _ in values]
    for result, value in zip(results, values):
        setattr(result, f"_{criteria.value}", value)
    run._results = results
    assert run.filter_by(criteria) == [results[best]]


def test_filter_by_default_is_the_best_and_refits(run):
    best = run.filter_by()
    assert best and all(hasattr(r.model, "predict") and r.accuracy == best[0].accuracy for r in best)


def test_filter_by_custom_metric(run):
    minority_recall = Metric("minority_recall",
                             lambda y, pred, proba, w: float(((pred == 1) & (y == 1)).sum() / (y == 1).sum()))
    top = run.filter_by(minority_recall, top=3, refit=False)
    values = [minority_recall.of(r) for r in top]
    assert values == sorted(values, reverse=True)


def test_filter_by_computes_a_custom_metric_once_per_result(run):
    """filter_by ranks with the values it already computed: a custom metric (no cached value
    in the results) runs once per result, not again inside rank()."""
    calls = []

    def errors(y, pred, proba, w):
        calls.append(1)
        return float((y != pred).sum())

    run.filter_by(Metric("errors", errors, maximize=False), top=3, refit=False)
    assert len(calls) == len(run.results)


def test_filter_by_errors(run):
    with pytest.raises(ValueError, match="top"):
        run.filter_by(C.mcc, top=0)
    run._results = [r for r in run.results if r.name == "SVC"]
    with pytest.raises(ValueError, match="can't be computed"):
        run.filter_by(C.roc_auc)


def test_halving_selects_by_any_metric(imbalanced):
    X, y = imbalanced
    with Classification() as run:
        run.random_state = 0
        run.set(X, y, [LogisticRegression(), DecisionTreeClassifier(random_state=0)])
        run.set_hyper_parameters({**logistic_strength(0.001, 0.01, 0.1, 1.0), "max_depth": [1, 2, 3, 6]})
        run.search("halving", select_by=C.balanced_accuracy, factor=2)
        results = run.k_folds(3)
    assert results and run._search.criteria == C.balanced_accuracy
    with pytest.raises(ValueError, match="select_by"):
        Classification().search("halving", select_by="mae")


def test_experiment_report_by_any_metric(run, tmp_path):
    report = run.experiment_report(C.mcc)
    board = report.leaderboard
    assert "mcc" in board.columns and list(board["mcc"]) == sorted(board["mcc"], reverse=True)
    assert "best_mcc" in report.summary.columns
    assert "Ranked by       : mcc (higher is better)" in str(report)
    assert "mcc" in report.save_report(str(tmp_path), "html")[0].read_text(encoding="utf-8")
    custom = run.experiment_report(Metric("errors", lambda y, pred, proba, w: float((y != pred).sum()), maximize=False))
    assert list(custom.leaderboard["errors"]) == sorted(custom.leaderboard["errors"])


def test_regression_any_metric():
    X, y = make_regression(n_samples=150, n_features=4, noise=5, random_state=0)
    with Regression() as run:
        run.set(pd.DataFrame(X), y, [LinearRegression(), Ridge()])
        run.set_hyper_parameters({"alpha": [0.1, 100.0]})
        run.k_folds(3)
        ranked = run.filter_by(R.median_ae, top=3, refit=False)
        values = [np.median(np.abs(r.target_test - r._pred_test)) for r in ranked]
        assert values == sorted(values)
        assert "mean_residual" in ranked[0].extra_metrics  # reported, not rankable
        board = run.experiment_report("max_error").leaderboard
    assert list(board["max_error"]) == sorted(board["max_error"])


def test_score_holdout_by_any_metric():
    X, y = make_regression(n_samples=150, n_features=4, noise=5, random_state=0)
    with Regression() as run:
        run.set(pd.DataFrame(X), y, [LinearRegression(), Ridge()])
        run.set_hyper_parameters({"alpha": [0.1, 100.0]})
        run.time_series_split(3, holdout=30)
        scored, = run.score_holdout(criteria=R.median_ae)
    assert len(scored.target_test) == 30


# ---------------------------------------------------------------- roc_auc_ovr, log_loss and mape are main metrics
def test_multiclass_results_have_roc_auc_ovr_and_log_loss(tmp_path):
    from sklearn.datasets import load_iris
    X, y = load_iris(return_X_y=True)
    with Classification() as run:
        run.set(pd.DataFrame(X), y, [LogisticRegression(max_iter=500), SVC()])
        results = run.k_folds(3)
        logistic = next(r for r in results if r.name == "LogisticRegression")
        svc = next(r for r in results if r.name == "SVC")
        report = run.experiment_report()
        assert {"roc_auc_ovr", "log_loss"} <= set(report.leaderboard.columns)
        best = run.refit([logistic])[0]
    assert logistic.roc_auc_ovr == pytest.approx(
        sk.roc_auc_score(logistic.target_test, logistic._predict_score, multi_class="ovr"))
    assert logistic.log_loss == pytest.approx(sk.log_loss(logistic.target_test, logistic._predict_score))
    assert math.isnan(svc.log_loss) and math.isnan(svc.roc_auc_ovr)  # no predict_proba
    assert math.isnan(logistic.roc_auc)  # binary only
    html = best.save_report(str(tmp_path), "html")[0].read_text(encoding="utf-8")
    assert "roc_auc_ovr" in html and "log_loss" in html


def test_binary_roc_auc_ovr_is_not_applicable_in_the_report(tmp_path, imbalanced):
    X, y = imbalanced
    with Classification() as run:
        run.set(X, y, [LogisticRegression()])
        result, = run.refit(run.k_folds(3))
    assert math.isnan(result.roc_auc_ovr) and math.isfinite(result.roc_auc) and math.isfinite(result.log_loss)
    html = result.save_report(str(tmp_path), "html")[0].read_text(encoding="utf-8")
    assert "n/a (multiclass targets with predict_proba only)" in html


def test_regression_results_have_mape(tmp_path):
    X, y = make_regression(n_samples=120, n_features=3, noise=5, random_state=0)
    y = y + 500  # no target is 0
    with Regression() as run:
        run.set(pd.DataFrame(X), y, [LinearRegression()])
        result, = run.refit(run.k_folds(3))
        assert "mape" in run.experiment_report().leaderboard.columns
    assert result.mape == pytest.approx(sk.mean_absolute_percentage_error(result.target_test, result._pred_test))
    assert "mape" not in result.extra_metrics  # a main metric now
    assert "mape" in result.save_report(str(tmp_path), "html")[0].read_text(encoding="utf-8")
    zero = Regression()
    zero.set(pd.DataFrame(X), np.r_[0.0, y[1:]], [LinearRegression()])
    with zero:
        assert math.isnan(zero.k_folds(3)[0].mape)


@pytest.mark.parametrize("weighted", [False, True])
def test_evaluate_matches_every_metric_definition(weighted):
    """evaluate() computes precision / recall / F1 in one pass and rmse from mse: the values must
    be exactly what Metric(member).compute gives, weighted or not, and NaN for no rows."""
    from fitfleet.results.classification import ClassificationResults
    from fitfleet.results.regression import RegressionResults
    rng = np.random.default_rng(0)
    w = rng.uniform(0.1, 2, 300) if weighted else None
    y, pred = rng.integers(0, 3, 300), rng.integers(0, 3, 300)
    pred[:5] = 3  # a class the truth never has: zero_division applies
    r = ClassificationResults(None)
    r.evaluate(y, pred, None, w)
    for name in ("accuracy", "precision", "recall", "f1"):
        assert r.metrics[name] == Metric(C(name)).compute(y, pred, sample_weight=w)
    yr = rng.normal(size=300)
    pr = yr + rng.normal(size=300)
    rr = RegressionResults(None)
    rr.evaluate(yr, pr, None, w)
    for name in ("r2", "mae", "mse", "rmse", "mape"):
        assert rr.metrics[name] == pytest.approx(Metric(R(name)).compute(yr, pr, sample_weight=w), rel=1e-12)
    empty = ClassificationResults(None)
    empty.evaluate(y[:0], pred[:0])
    assert all(math.isnan(empty.metrics[m]) for m in ("accuracy", "precision", "recall", "f1"))
    empty = RegressionResults(None)
    empty.evaluate(yr[:0], pr[:0])
    assert math.isnan(empty.rmse) and math.isnan(empty.mse)


def _my_score(y_true, y_pred, proba=None):
    return float(np.mean(y_true == y_pred))


def test_metric_pickles_compares_and_hashes():
    """A metric goes to the worker processes pickled: a built-in one as its member, your own as is."""
    import pickle
    built_in = Metric(C.mcc)
    mine = Metric("my_score", _my_score, maximize=True)
    assert pickle.loads(pickle.dumps(built_in)) == built_in == C.mcc
    copy = pickle.loads(pickle.dumps(mine))
    assert copy == mine and copy.maximize and copy.function is _my_score
    assert mine != C.accuracy and built_in != Metric(C.accuracy)
    assert len({built_in, Metric(C.mcc), mine}) == 2
    assert str(built_in) == "mcc" and repr(built_in) == f"Metric({C.mcc!r})"
    assert repr(mine).startswith("Metric('my_score', ") and str(mine) == "my_score"
