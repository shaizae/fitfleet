"""Ranges of hyper-parameter values (fitfleet.distributions) and the optuna search strategy."""
import json
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris, make_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from fitfleet import Classification, Regression
from fitfleet.distributions import Distribution, integers, loguniform, uniform, values_text
from fitfleet.search import CandidateSpace, SearchSettings
from fitfleet.optuna_search import model_labels, pruning_rungs


@pytest.fixture(scope="module")
def iris():
    d = load_iris()
    return pd.DataFrame(d.data, columns=d.feature_names), pd.Series(d.target)


def iris_run(iris, models=None):
    run = Classification()
    run.random_state = 0
    run.set(*iris, models or [LogisticRegression(max_iter=500), DecisionTreeClassifier(random_state=0)])
    return run


# ---------------------------------------------------------------------- ranges
def test_ranges_sample_inside_their_bounds():
    rng = np.random.default_rng(0)
    c = [loguniform(1e-3, 1e2).sample(rng) for _ in range(500)]
    assert all(1e-3 <= v <= 1e2 for v in c)
    assert sum(v < 1 for v in c) > 250  # a log scale: 3 of the 5 decades are below 1
    depth = {integers(2, 5).sample(rng) for _ in range(200)}
    assert depth == {2, 3, 4, 5}  # both ends included
    assert all(isinstance(v, int) for v in depth)
    assert all(10 <= integers(10, 1000, log=True).sample(rng) <= 1000 for _ in range(100))
    assert all(0.2 <= uniform(0.2, 0.4).sample(rng) <= 0.4 for _ in range(100))


def test_ranges_check_their_bounds():
    with pytest.raises(ValueError, match="low < high"):
        uniform(1, 1)
    with pytest.raises(ValueError, match="low > 0"):
        loguniform(0, 1)
    with pytest.raises(ValueError, match="whole numbers"):
        integers(1.5, 3)
    with pytest.raises(TypeError, match="two numbers"):
        uniform("a", 2)


def test_ranges_are_shown_by_name():
    assert str(loguniform(0.001, 100)) == "loguniform(0.001, 100.0)"
    assert str(integers(2, 12)) == "integers(2, 12)"
    assert str(integers(2, 64, log=True)) == "integers(2, 64, log=True)"
    assert values_text(uniform(0, 1)) == "uniform(0.0, 1.0)"
    assert values_text([1, None, "a"]) == '[1, null, "a"]'
    assert loguniform(1, 2) == Distribution(1.0, 2.0, log=True)


def test_set_hyper_parameters_checks_the_values(iris):
    run = iris_run(iris)
    with pytest.raises(TypeError, match="list of values or a range"):
        run.set_hyper_parameters({"C": 1.0})
    with pytest.raises(TypeError, match="list of values or a range"):
        run.set_hyper_parameters({"solver": "lbfgs"})
    with pytest.raises(ValueError, match="not a range"):
        run.set_hyper_parameters({"categorical_encoding": uniform(0, 1)})


def test_candidate_space_draws_a_value_from_each_range():
    space = CandidateSpace([LogisticRegression(), DecisionTreeClassifier()], [[0], [1]],
                           {"C": loguniform(0.01, 10), "max_depth": [2, 4], "fit_intercept": [True]})
    assert space.has_ranges and len(space) == 2 * 1 + 2 * 2  # ranges are not counted
    drawn = space.sample(30, np.random.default_rng(0))
    assert len(drawn) == 30
    logistic = [c for c in drawn if c.model == 0]
    assert logistic and all(0.01 <= c.params["C"] <= 10 and c.params["fit_intercept"] is True for c in logistic)
    assert len({c.params["C"] for c in logistic}) == len(logistic)  # a draw per candidate
    assert all("C" not in c.params for c in drawn if c.model == 1)
    with pytest.raises(ValueError, match="can't be listed"):
        space.all()
    with pytest.raises(ValueError, match="give lists"):
        space.tracks()


def test_a_range_needs_a_strategy_that_samples(iris):
    run = iris_run(iris)
    run.set_hyper_parameters({"C": loguniform(0.01, 10)})
    with pytest.raises(ValueError, match="can't be listed"):
        run.k_folds(3)  # grid
    run.search("halving")
    with pytest.raises(ValueError, match="can't be listed"):
        run.k_folds(3)
    run.search("grid").forward_selection()
    with pytest.raises(ValueError, match="give lists"):
        run.k_folds(3)


def test_random_and_halving_search_draw_from_ranges(iris):
    with iris_run(iris) as run:
        run.set_hyper_parameters({"C": loguniform(0.01, 10), "max_depth": integers(1, 6)})
        run.search("random", n_iter=6)
        results = run.k_folds(3)
        assert len(results) == 6
        assert all(0.01 <= r.params["C"] <= 10 for r in results if "C" in r.params)
        assert all(r.params["max_depth"] in range(1, 7) for r in results if "max_depth" in r.params)
        again = run.k_folds(3)  # same random_state: same draws
        assert [r.params for r in again] == [r.params for r in results]
        run.search("halving", n_iter=9, min_rows=30)
        assert len(run.k_folds(3)) == 3


# ---------------------------------------------------------------------- settings
def test_optuna_settings_are_checked():
    with pytest.raises(ValueError, match="optuna search needs n_iter"):
        SearchSettings("optuna").validate()
    with pytest.raises(ValueError, match="settings of the optuna strategy"):
        SearchSettings("random", n_iter=5, batch=4).validate()
    with pytest.raises(ValueError, match="batch"):
        SearchSettings("optuna", n_iter=5, batch=0).validate()
    with pytest.raises(ValueError, match="pruner must be one of"):
        SearchSettings("optuna", n_iter=5, pruner="median").validate()
    with pytest.raises(TypeError, match="optuna pruner"):
        SearchSettings("optuna", n_iter=5, pruner=3).validate()
    assert SearchSettings("optuna", n_iter=5, pruner="halving").subsamples
    assert not SearchSettings("optuna", n_iter=5).subsamples


def test_pruning_rungs_match_optunas_rungs():
    assert pruning_rungs(1000, 30, 3) == [30, 90, 270, 810, 1000]
    assert pruning_rungs(90, 30, 3) == [30, 90]
    assert pruning_rungs(30, 30, 3) == [30]  # too few rows to prune: one rung, every row


def test_model_labels_number_repeated_models():
    assert model_labels(["Ridge", "Lasso", "Ridge"]) == ["Ridge#1", "Lasso", "Ridge#2"]


def test_missing_optuna_says_how_to_install(iris, monkeypatch):
    monkeypatch.setitem(sys.modules, "optuna", None)  # import optuna -> ImportError
    run = iris_run(iris)
    run.search("optuna", n_iter=3)
    with pytest.raises(ImportError, match=r"fitfleet\[optuna\]"):
        run.k_folds(3)


# ---------------------------------------------------------------------- optuna
optuna = pytest.importorskip("optuna")


def test_optuna_trains_n_iter_trials_and_keeps_the_study(iris):
    with iris_run(iris) as run:
        run.set_hyper_parameters({"C": loguniform(1e-3, 1e2), "max_depth": integers(1, 8),
                                  "criterion": ["gini", "entropy"]})
        run.search("optuna", n_iter=12, batch=4)
        results = run.k_folds(3)
        study = run.study
    assert len(study.trials) == 12
    assert [step["trials"] for step in run.search_log] == [4, 4, 4]
    # each configuration trained once: a trial that repeats one gets its score without training
    assert len(results) == len({json.dumps([r.name, r.params], sort_keys=True) for r in results})
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    assert len(complete) == 12
    assert study.best_value == pytest.approx(max(r.accuracy for r in results))
    assert run.search_log[-1]["best"] == pytest.approx(study.best_value, abs=1e-4)
    for r in results:  # r.params holds every parameter of the model; the searched ones are in range
        if r.name == "LogisticRegression":
            assert 1e-3 <= r.params["C"] <= 1e2
        else:
            assert r.params["max_depth"] in range(1, 9) and r.params["criterion"] in ("gini", "entropy")
    names = {name for t in study.trials for name in t.params}
    assert names <= {"model", "LogisticRegression.C", "DecisionTreeClassifier.max_depth",
                     "DecisionTreeClassifier.criterion"}


def test_optuna_is_reproducible_with_random_state(iris):
    def params():
        with iris_run(iris) as run:
            run.set_hyper_parameters({"C": loguniform(1e-3, 1e2), "max_depth": integers(1, 8)})
            run.search("optuna", n_iter=8, batch=4)
            return [r.params for r in run.k_folds(3)]
    assert params() == params()


def test_optuna_stops_when_every_configuration_is_tried(iris):
    with iris_run(iris, [KNeighborsClassifier()]) as run:
        run.set_hyper_parameters({"n_neighbors": [1, 5, 9]})
        run.search("optuna", n_iter=50, batch=2)
        results = run.k_folds(3)
    assert sorted(r.params["n_neighbors"] for r in results) == [1, 5, 9]
    assert len(run.study.trials) < 50


def test_optuna_searches_feature_subsets(iris):
    with iris_run(iris, [LogisticRegression(max_iter=500)]) as run:
        run.brute_force_features()
        run.search("optuna", n_iter=10, batch=5)
        results = run.k_folds(3)
    assert len({tuple(r.features_index) for r in results}) > 1
    assert all("features" in t.params for t in run.study.trials)


def test_optuna_pruner_stops_weak_trials_on_a_share_of_the_rows():
    X, y = make_regression(n_samples=600, n_features=6, noise=10, random_state=0)
    with Regression() as run:
        run.random_state = 0
        run.set(pd.DataFrame(X), y, [Ridge(), DecisionTreeRegressor(random_state=0)])
        run.set_hyper_parameters({"alpha": loguniform(1e-3, 1e3), "max_depth": integers(1, 3)})
        run.search("optuna", n_iter=24, batch=8, pruner="halving", min_rows=60, select_by="mae")
        results = run.k_folds(3)
        study = run.study
    states = [t.state for t in study.trials]
    assert states.count(optuna.trial.TrialState.PRUNED) > 0
    assert sum(step["pruned"] for step in run.search_log) > 0
    trained = sum(step["configurations"] for step in run.search_log)
    assert len(results) == trained - sum(step["pruned"] for step in run.search_log)  # pruned ones aren't results
    # the log shows the real (lower is better) metric: optuna maximizes its negative
    assert run.search_log[-1]["best"] == pytest.approx(min(r.mae for r in results), abs=1e-4)
    rungs = {step for t in study.trials for step in t.intermediate_values}
    assert rungs <= {60, 180, 540}  # 600 rows: rungs of 60, 180 and 540, then every row


def test_optuna_hyperband_and_a_pruner_object(iris):
    for pruner in ("hyperband", optuna.pruners.MedianPruner(n_startup_trials=2)):
        with iris_run(iris) as run:
            run.set_hyper_parameters({"C": loguniform(1e-3, 1e2), "max_depth": integers(1, 8)})
            run.search("optuna", n_iter=8, batch=4, pruner=pruner, min_rows=30)
            assert run.k_folds(3)


def test_optuna_with_train_test_split_and_time_series_split(iris):
    X, y = iris
    shuffled = X.sample(frac=1, random_state=0)  # iris is sorted by class: time-ordered splits need mixed rows
    with iris_run((shuffled.reset_index(drop=True), y[shuffled.index].reset_index(drop=True))) as run:
        run.set_hyper_parameters({"C": loguniform(1e-3, 1e2), "max_depth": integers(1, 8)})
        run.search("optuna", n_iter=6, batch=3, pruner="halving", min_rows=40)
        assert run.train_test_split(0.8)
        run.search("optuna", n_iter=6, batch=3)
        assert run.time_series_split(3)


def test_optuna_pruner_needs_a_split_that_can_shrink(iris):
    run = iris_run(iris)
    run.search("optuna", n_iter=4, pruner="halving")
    with pytest.raises(ValueError, match="optuna search with a pruner needs k_folds"):
        run.leave_one_out()


def test_a_custom_sampler_is_used(iris):
    with iris_run(iris) as run:
        run.set_hyper_parameters({"C": loguniform(1e-3, 1e2), "max_depth": integers(1, 8)})
        sampler = optuna.samplers.RandomSampler(seed=1)
        run.search("optuna", n_iter=5, sampler=sampler)
        run.k_folds(3)
        assert run.study.sampler is sampler


def test_the_experiment_report_shows_ranges_and_plots_sampled_values(iris, tmp_path):
    with iris_run(iris) as run:
        run.set_hyper_parameters({"C": loguniform(1e-3, 1e2), "max_depth": integers(1, 8)})
        run.search("optuna", n_iter=12, batch=6)
        run.k_folds(3)
        report = run.experiment_report()
    assert "loguniform(0.001, 100.0)" in str(report)
    viz = report.visualize()
    assert not viz.failed, [(r.key, r.reason) for r in viz.failed]
    assert any(r.key == "hp_sensitivity:C" and r.ok for r in viz)
    assert report.save_report(str(tmp_path), "pdf")
