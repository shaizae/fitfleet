"""k_folds(repeats=) and the significance test against #1 (fitfleet.significance)."""
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.datasets import make_classification, make_regression
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

from fitfleet import Classification, Metric, Regression, SaveSettings
from fitfleet import FilteringCriteriaClassification as C
from fitfleet.significance import compare_to_best, corrected_ttest, fold_scores


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(n_samples=150, n_features=5, n_informative=3, random_state=0)
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(5)]), y


def _models():
    # two identical configurations: always tied; a dummy: always far worse
    return [LogisticRegression(max_iter=500), LogisticRegression(max_iter=500),
            DecisionTreeClassifier(random_state=0), DummyClassifier()]


@pytest.fixture(scope="module")
def repeated(data):
    X, y = data
    with Classification() as run:
        run.random_state = 0
        run.set(X, y, _models())
        results = run.k_folds(5, repeats=3)
        report = run.experiment_report()
        tied = run.filter_by(tied=True, refit=False)
        tied_log_loss = run.filter_by(C.log_loss, tied=True, refit=False)
    return results, report, tied, tied_log_loss


# ------------------------------------------------------------------ repeated folds
def test_every_repeat_covers_every_row_once(repeated, data):
    _, y = data
    result = repeated[0][0]
    assert result.n_repeats == 3
    assert len(result.fold_sizes) == 15
    assert len(result.target_test) == 3 * len(y)
    for k in range(3):
        part = result.target_test[k * len(y):(k + 1) * len(y)]
        np.testing.assert_array_equal(np.sort(part), np.sort(y))


def test_pooled_metrics_use_every_repeat(repeated):
    result = repeated[0][0]
    assert result.accuracy == pytest.approx(accuracy_score(result.target_test, result._pred_test))


def test_repeats_use_different_folds(repeated, data):
    _, y = data
    result = repeated[0][0]
    n = len(y)
    first, second = result.target_test[:n], result.target_test[n:2 * n]
    assert not np.array_equal(first, second)  # rows come back in fold order: other folds, other order


def test_first_repeat_is_the_plain_k_fold(repeated, data):
    X, y = data
    with Classification() as run:
        run.random_state = 0
        run.set(X, y, [LogisticRegression(max_iter=500)])
        plain, = run.k_folds(5)
    result = repeated[0][0]
    n = len(y)
    np.testing.assert_array_equal(result.target_test[:n], plain.target_test)
    np.testing.assert_array_equal(result._pred_test[:n], plain._pred_test)
    assert plain.n_repeats == 1


def test_fold_metrics_and_rows_text(repeated):
    result = repeated[0][0]
    folds = result.fold_metrics()
    assert len(folds) == 15
    assert list(folds["repeat"]) == [1] * 5 + [2] * 5 + [3] * 5
    assert result.evaluation_rows() == "150 rows x 3 repeats in 15 folds (5 per repeat, 30 rows each)"


def test_same_folds_for_every_model(repeated):
    results = repeated[0]
    for r in results[1:]:
        np.testing.assert_array_equal(r.target_test, results[0].target_test)
        np.testing.assert_array_equal(r.fold_sizes, results[0].fold_sizes)


def test_parallel_repeats_match_one_task_per_configuration(repeated, data, tmp_path):
    """Without save= every repeat is its own task, joined in the parent; with save= one task runs every
    repeat (its report needs all of them). Both must give the same result."""
    X, y = data
    with Classification() as run:
        run.random_state = 0
        run.set(X, y, _models())
        saved = run.k_folds(5, repeats=3, save=SaveSettings(tmp_path, None))
    for split, whole in zip(repeated[0], saved):
        assert split.name == whole.name and split.n_repeats == whole.n_repeats == 3
        np.testing.assert_array_equal(split.target_test, whole.target_test)
        np.testing.assert_array_equal(split._pred_test, whole._pred_test)
        np.testing.assert_array_equal(split.fold_sizes, whole.fold_sizes)
        if whole._predict_score is not None:
            np.testing.assert_allclose(split._predict_score, whole._predict_score)
        assert split.metrics == pytest.approx(whole.metrics, nan_ok=True)
        assert split.fit_time > 0 and not hasattr(split, "repeat_index")


def test_repeats_run_as_separate_tasks(data, monkeypatch):
    X, y = data
    sent = []
    original = Classification._run

    def spy(self, func, tasks, desc):
        sent.append(sorted((t.candidate_id, t.fold_range) for t in tasks))
        return original(self, func, tasks, desc)

    monkeypatch.setattr(Classification, "_run", spy)
    with Classification() as run:
        run.random_state = 0
        run.split_folds = False  # no finer split: one task per repeat
        run.set(X, y, [LogisticRegression(max_iter=500), DummyClassifier()])
        results = run.k_folds(5, repeats=3)
    # 2 configurations x 3 repeats, each repeat's 5 folds in one task
    assert sent == [[(c, r) for c in range(2) for r in [(0, 5), (5, 10), (10, 15)]]]
    assert len(results) == 2 and all(r.n_repeats == 3 for r in results)


def test_regression_repeats():
    X, y = make_regression(n_samples=80, n_features=3, noise=5, random_state=0)
    with Regression() as run:
        run.random_state = 1
        run.set(pd.DataFrame(X), y, [LinearRegression(), DummyRegressor()])
        results = run.k_folds(4, repeats=2)
        board = run.experiment_report().leaderboard
    assert all(r.n_repeats == 2 and len(r.fold_sizes) == 8 for r in results)
    assert board.loc[1, "model"] == "LinearRegression"
    assert board.loc[2, "tied_with_best"] is False or board.loc[2, "tied_with_best"] == False  # noqa: E712


def test_groups_stay_together_in_every_repeat(data):
    X, y = data
    groups = np.repeat(np.arange(30), 5)
    with Classification() as run:
        run.random_state = 0
        run.set(X, y, [LogisticRegression(max_iter=500)], groups=groups)
        ids = run._repeated_fold_ids(5, True, run._repeat_seeds(0, 3), y, run.groups)
        result, = run.k_folds(5, repeats=3)
    assert ids.shape == (3, len(y))
    for row in ids:
        for g in np.unique(groups):
            assert len(np.unique(row[groups == g])) == 1
    assert not np.array_equal(ids[0], ids[1])
    assert result.n_repeats == 3


def test_halving_with_repeats(data):
    X, y = data
    with Classification() as run:
        run.random_state = 0
        run.set(X, y, _models())
        run.search("halving", factor=2, min_rows=40)
        results = run.k_folds(3, repeats=2)
        run.experiment_report()  # earlier rounds are scored on other rows: compared only where possible
    assert all(r.n_repeats == 2 for r in results)


@pytest.mark.parametrize("kwargs, message", [
    ({"repeats": 0}, "whole number"),
    ({"repeats": 1.5}, "whole number"),
    ({"repeats": True}, "whole number"),
    ({"repeats": 2, "shuffle": False}, "shuffle=True"),
])
def test_bad_repeats(data, kwargs, message):
    X, y = data
    with Classification() as run:
        run.set(X, y, [LogisticRegression()])
        with pytest.raises(ValueError, match=message):
            run.k_folds(5, **kwargs)


def test_repeats_need_shuffled_folds(data):
    X, y = data
    with Classification() as run:
        run.set(X.iloc[:20], y[:20], [LogisticRegression()])
        with pytest.raises(ValueError, match="leave-one-out"):
            run.k_folds(20, repeats=2)
    with Classification() as run:
        run.set(X, y, [LogisticRegression()], groups=np.repeat(np.arange(5), 30))
        with pytest.raises(ValueError, match="leave-one-group-out"):
            run.k_folds(5, repeats=2)


# ------------------------------------------------------------------ the test itself
def test_corrected_ttest_by_hand():
    d = np.array([0.02, 0.05, -0.01, 0.03, 0.04, 0.00, 0.06, 0.01, 0.02, 0.03])
    ratio = 1 / 4  # 5 folds: test rows / training rows
    t = d.mean() / math.sqrt((1 / len(d) + ratio) * d.var(ddof=1))
    assert corrected_ttest(d, ratio) == pytest.approx(2 * stats.t.sf(abs(t), len(d) - 1))
    # the correction makes the test more careful than the plain paired t-test
    assert corrected_ttest(d, ratio) > stats.ttest_1samp(d, 0).pvalue


def test_corrected_ttest_edge_cases():
    assert corrected_ttest(np.zeros(5), 0.25) == 1.0
    assert corrected_ttest(np.full(5, 0.1), 0.25) == 0.0
    assert math.isnan(corrected_ttest(np.array([0.1]), 0.25))
    assert corrected_ttest(np.array([0.1, np.nan, 0.2, 0.0]), 0.25) == corrected_ttest(np.array([0.1, 0.2, 0.0]), 0.25)


def test_fold_scores_match_fold_metrics(repeated):
    result = repeated[0][0]
    np.testing.assert_allclose(fold_scores(result, Metric(C.accuracy)), result.fold_metrics()["accuracy"])


def test_leaderboard_columns(repeated):
    board = repeated[1].leaderboard
    assert math.isnan(board.loc[1, "p_vs_best"])
    assert board.loc[1, "tied_with_best"] is True
    dummy = board[board["model"] == "DummyClassifier"].iloc[0]
    assert dummy["p_vs_best"] < 0.05 and dummy["tied_with_best"] is False
    twins = board[board["model"] == "LogisticRegression"]
    if twins.index[0] == 1:  # identical twin of #1: no difference on any fold
        assert twins.iloc[1]["p_vs_best"] == 1.0
    assert repeated[1].compared and "Tied with #1" in str(repeated[1])


def test_filter_by_tied(repeated):
    _, report, tied, tied_log_loss = repeated
    board = report.leaderboard
    assert len(tied) == int((board["tied_with_best"] == True).sum())  # noqa: E712
    assert "DummyClassifier" not in [r.name for r in tied]
    assert "DummyClassifier" not in [r.name for r in tied_log_loss]  # lower is better: sign handled
    assert sum(r.name == "LogisticRegression" for r in tied_log_loss) in (0, 2)  # twins go together


def test_minimized_metric_direction(repeated):
    results = repeated[0]
    from fitfleet.search import rank
    metric = Metric(C.log_loss)
    ranked = rank(results, metric, 5)
    p, tied = compare_to_best(ranked, metric)
    assert ranked[0].name == "LogisticRegression"  # lowest log loss
    assert tied[0] is True and np.isnan(p[0])
    dummy = [i for i, r in enumerate(ranked) if r.name == "DummyClassifier"][0]
    assert p[dummy] < 0.05 and tied[dummy] is False


def test_no_test_without_folds(data):
    X, y = data
    with Classification() as run:
        run.set(X, y, _models())
        run.train_test_split(0.8)
        report = run.experiment_report()
        assert "p_vs_best" not in report.leaderboard and not report.compared
        with pytest.raises(ValueError, match="k_folds"):
            run.filter_by(tied=True)


def test_single_k_fold_still_compares(data):
    X, y = data
    with Classification() as run:
        run.random_state = 0
        run.set(X, y, _models())
        run.k_folds(5)
        board = run.experiment_report(alpha=0.01).leaderboard
    assert "tied_with_best" in board and board["p_vs_best"].iloc[1:].notna().all()


def test_bad_alpha(data):
    X, y = data
    with Classification() as run:
        run.set(X, y, [LogisticRegression(max_iter=500), DummyClassifier()])
        run.k_folds(3)
        with pytest.raises(ValueError, match="alpha"):
            run.experiment_report(alpha=1.5)
        with pytest.raises(ValueError, match="alpha"):
            run.filter_by(tied=True, alpha=0)


def test_report_shows_the_test(repeated, tmp_path):
    paths = repeated[1].save_report(tmp_path, "html")
    text = paths[0].read_text(encoding="utf-8")
    assert "tied with #1" in text and "p_vs_best" in text and "Nadeau" in text
