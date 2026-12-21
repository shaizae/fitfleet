"""Helpers of fitfleet/workers.py that a normal run reaches only in rare cases."""
import gc
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fitfleet.base import _MP_CONTEXT
from fitfleet.workers import _restore_n_jobs, _single_threaded, _write_saved, init_worker, predict_with_proba


def test_restore_n_jobs_gives_the_saved_model_the_users_n_jobs():
    """Workers train single-threaded; the saved model gets back the n_jobs the user set."""
    original = RandomForestClassifier(n_jobs=4)
    trained = _single_threaded(RandomForestClassifier(n_jobs=4))
    assert trained.n_jobs == 1
    _restore_n_jobs(trained, original)
    assert trained.n_jobs == 4


def test_restore_n_jobs_reaches_the_last_step_of_a_pipeline():
    pipeline = make_pipeline(StandardScaler(), RandomForestClassifier(n_jobs=1))
    _restore_n_jobs(pipeline, RandomForestClassifier(n_jobs=-1))
    assert pipeline.steps[-1][1].n_jobs == -1


def test_restore_n_jobs_leaves_other_models_alone():
    trained = RandomForestClassifier(n_jobs=1)
    _restore_n_jobs(trained, ExtraTreesClassifier(n_jobs=3))  # a different model type: not the user's model
    assert trained.n_jobs == 1
    _restore_n_jobs(trained, object())  # no get_params
    assert trained.n_jobs == 1
    _restore_n_jobs(trained, RandomForestClassifier())  # the user left n_jobs at None
    assert trained.n_jobs == 1


def test_write_saved_records_a_folder_it_cannot_create(tmp_path):
    """Saving never stops the run: when the configuration's folder can't be made, the error is
    recorded on the result and nothing is written."""
    blocker = tmp_path / "taken"
    blocker.write_text("a file where the run folder should be")
    save = SimpleNamespace(folder=blocker, feature_columns=None, n_columns=0, class_names=None,
                           model=True, report_format=None)
    train_data = SimpleNamespace(features_index=None, save_name="model_1", mixed=False, schema=None)
    result = SimpleNamespace()
    _write_saved(result, train_data, save)
    assert result.saved_files == []
    assert len(result.save_errors) == 1
    assert str(blocker / "model_1") in result.save_errors[0]
    assert blocker.is_file()


def test_garbage_collector_skips_the_imports_in_workers_only():
    """A worker's forced collections must not walk everything the imports created; the user's own
    process keeps its collector as it was."""
    before = gc.get_freeze_count()
    init_worker()
    assert gc.get_freeze_count() == before
    with _MP_CONTEXT.Pool(1, initializer=init_worker) as pool:
        assert pool.apply(gc.get_freeze_count) > 10_000


def _halve_in_place(distances):
    distances *= 0.5  # a user's function that changes its input
    return 1 / (1 + distances)


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("algorithm", ["brute", "kd_tree"])
@pytest.mark.parametrize("weights", ["uniform", "distance", _halve_in_place])
def test_knn_searches_the_neighbors_once_with_the_same_results(monkeypatch, weights, algorithm, scaled):
    rng = np.random.default_rng(0)
    x = rng.integers(0, 4, (400, 3)).astype(float)  # a coarse grid: many tied votes and zero distances
    y = rng.integers(0, 3, 400) * 2  # classes 0, 2, 4
    model = KNeighborsClassifier(6, weights=weights, algorithm=algorithm)
    estimator = (make_pipeline(StandardScaler(), model) if scaled else model).fit(x[:300], y[:300])
    pred, proba = estimator.predict(x[300:]), estimator.predict_proba(x[300:])

    searches = []
    for name in ("kneighbors", "predict_proba"):
        def counted(self, *args, _method=getattr(KNeighborsClassifier, name), _name=name, **kwargs):
            searches.append(_name)
            return _method(self, *args, **kwargs)
        monkeypatch.setattr(KNeighborsClassifier, name, counted)
    got_pred, got_proba = predict_with_proba(estimator, x[300:], np.arange(5))

    np.testing.assert_array_equal(got_pred, pred)
    np.testing.assert_array_equal(got_proba[:, [0, 2, 4]], proba)
    assert not got_proba[:, [1, 3]].any()  # classes the training rows miss
    assert searches.count("kneighbors") <= 1 and searches.count("predict_proba") == 1
    assert not {"kneighbors", "predict_proba"} & set(vars(model))  # nothing left on the model
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(estimator)).predict(x[:300]), estimator.predict(x[:300]))


def test_knn_is_restored_when_predicting_fails():
    model = KNeighborsClassifier(3).fit(np.eye(4), [0, 1, 0, 1])
    with pytest.raises(ValueError):
        predict_with_proba(model, np.ones((2, 9)), np.arange(2))
    assert not {"kneighbors", "predict_proba"} & set(vars(model))
