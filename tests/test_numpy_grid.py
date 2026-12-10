"""Hyper-parameter grids with numpy values (np.logspace, np.arange, ...) in the leaderboard and its plots."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from fitfleet import Classification
from fitfleet.visualization.plots._common import grid_order, plain, value_key
from sklearn_compat import LOGISTIC_STRENGTH, logistic_strength


@pytest.fixture(scope="module")
def numpy_grid_report():
    X, y = make_classification(n_samples=120, n_features=4, random_state=0)
    with Classification() as run:
        run.random_state = 0
        run.set(pd.DataFrame(X), y, [LogisticRegression(max_iter=500), DecisionTreeClassifier(random_state=0)])
        run.set_hyper_parameters({**logistic_strength(*np.round(np.logspace(-2, 1, 4), 4)),  # np.float64
                                  "max_depth": list(np.arange(1, 4)) + [None],         # np.int64 and None
                                  "min_samples_leaf": list(np.arange(1, 3)),
                                  "fit_intercept": [np.True_, np.False_]})             # np.bool_
        run.k_folds(3)
        return run.experiment_report()


def test_leaderboard_stores_numpy_values_as_numbers(numpy_grid_report):
    params = [json.loads(p) for p in numpy_grid_report.leaderboard["params"]]
    tree = [p for p in params if "max_depth" in p]
    assert {p["max_depth"] for p in tree} == {1, 2, 3, None}  # numbers, not "1", "2", "3"
    assert {type(p["min_samples_leaf"]) for p in tree} == {int}
    logistic = [p for p in params if LOGISTIC_STRENGTH in p]
    assert {p["fit_intercept"] for p in logistic} == {True, False}
    assert {type(p[LOGISTIC_STRENGTH]) for p in logistic} == {float}


def test_sensitivity_and_heatmap_plots_draw_with_a_numpy_grid(numpy_grid_report):
    viz = numpy_grid_report.visualize()
    by_key = {r.key: r for r in viz}
    for key in (f"hp_sensitivity:{LOGISTIC_STRENGTH}", "hp_sensitivity:max_depth",
                "hp_sensitivity:min_samples_leaf",
                "hp_sensitivity:fit_intercept", "hp_heatmap:DecisionTreeClassifier",
                "hp_heatmap:LogisticRegression"):
        assert key in by_key and by_key[key].ok, (key, by_key.get(key) and by_key[key].reason)
    assert not viz.failed, [(r.key, r.reason) for r in viz.failed]
    # the best value is named as the grid gives it, in plain numbers
    best = by_key[f"hp_sensitivity:{LOGISTIC_STRENGTH}"].metrics[f"LogisticRegression best {LOGISTIC_STRENGTH}"]
    grid = numpy_grid_report.hyper_parameters[LOGISTIC_STRENGTH]
    assert best.split(" (")[0] in {str(float(v)) for v in grid}


def test_sensitivity_points_follow_the_grid_order(numpy_grid_report):
    viz = {r.key: r for r in numpy_grid_report.visualize()}
    texts = [s["t"] for s in viz["hp_sensitivity:max_depth"].hover]
    assert [t.split("max_depth=")[1].split(":")[0] for t in texts] == ["1", "2", "3", "None"]


@pytest.mark.parametrize("a, b", [(np.float64(0.001), 0.001), (np.int64(5), 5), (np.True_, True),
                                  (None, None), ("gini", "gini"), (np.str_("gini"), "gini")])
def test_value_key_matches_numpy_and_json_values(a, b):
    assert value_key(a) == value_key(b) == value_key(json.loads(json.dumps(plain(a))))


def test_value_key_keeps_different_values_apart():
    assert len({value_key(v) for v in (1, 1.5, "1", True, None, 0)}) == 6
    assert value_key(None) != value_key("None")


def test_grid_order():
    grid = [np.float64(10), np.float64(0.1), np.float64(1)]
    assert grid_order(grid, [1.0, 0.1, 10.0, 1.0]) == [10.0, 0.1, 1.0]   # grid order, each value once
    assert grid_order(grid, [0.1, 99]) == [0.1, 99]                       # values the grid doesn't list come last
    assert all(type(v) is float for v in grid_order(grid, [1.0, 10.0]))
