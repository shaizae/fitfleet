"""Helpers of fitfleet/workers.py that a normal run reaches only in rare cases."""
from types import SimpleNamespace

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fitfleet.workers import _restore_n_jobs, _single_threaded, _write_saved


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
    _restore_n_jobs(trained, LogisticRegression(n_jobs=3))  # a different model type: not the user's model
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
