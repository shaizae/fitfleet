import time
import warnings
from itertools import islice

import numpy as np
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from fitfleet.utils import force_gc, ValidationType, features_unpackage
from fitfleet.train_data import TrainData, KFoldsTrainData, build_estimator, fit_weighted, full_estimator

def init_worker():
    """Pool initializer: the pool already runs one process per core, so stop
    BLAS/OpenMP inside each worker from starting its own threads on top. sklearn's
    FutureWarnings are silenced here, in the worker processes only: a filter set at import
    would hide them from the user's whole program."""
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
    threadpool_limits(limits=1)


def _single_threaded(model):
    """Force n_jobs=1 on the worker's copy (joblib threads ignore threadpoolctl)."""
    if hasattr(model, "get_params") and model.get_params(deep=False).get("n_jobs") not in (None, 1):
        model.set_params(n_jobs=1)
    return model


def _strip_fitted_model(result, original_model, features_index, candidate_id=None, train_data=None):
    """Ship back metrics and predictions only; the fitted model is the bulk of the
    pickle. BaseML.refit() rebuilds it in the parent for the results you keep."""
    result.model = original_model
    result.features_index = features_index
    result.candidate_id = candidate_id
    if train_data is not None and train_data.encoding_searched:
        result.categorical_encoding = train_data.encoding
    return result


def _full_estimator(train_data: TrainData):
    """The estimator refit() would fit for this configuration (takes raw rows with every column)."""
    model = _single_threaded(clone(train_data.model, safe=False))
    return full_estimator(model, train_data.preprocessing, train_data.features_index, train_data.save.n_columns,
                          train_data.schema if train_data.mixed else None, train_data.encoding,
                          train_data.encoder_options)


def _fit_predict(train_data: TrainData, train_index, test_index, classes=None, full: bool = False):
    """Fit a fresh copy of the model on the training rows, predict the test rows; returns
    (pred, proba, fitted estimator).

    Without preprocessing the columns are cut straight out of shared memory (one copy).
    With preprocessing the raw rows go through a Pipeline that fits the scalers on the
    training rows only, then selects columns of the transformed matrix.
    `full`: fit the estimator refit() builds instead (raw rows, every column), so it can be saved.
    """
    model = None if full else _single_threaded(clone(train_data.model, safe=False))
    if full:
        estimator = _full_estimator(train_data)
        x_train = features_unpackage(train_data.features, train_index)
        x_test = features_unpackage(train_data.features, test_index)
    elif train_data.mixed:
        # selection comes first for mixed tables: cut the columns straight out of shared memory
        estimator = build_estimator(model, train_data.preprocessing, train_data.features_index,
                                    train_data.schema, train_data.encoding, preselected=True,
                                    encoder_options=train_data.encoder_options)
        columns = train_data.features_index
        if columns is not None:  # original columns -> matrix columns (a text column takes several)
            columns = train_data.schema.matrix_index(columns)
        x_train = features_unpackage(train_data.features, train_index, columns)
        x_test = features_unpackage(train_data.features, test_index, columns)
    elif train_data.preprocessing:
        estimator = build_estimator(model, train_data.preprocessing, train_data.features_index)
        x_train = features_unpackage(train_data.features, train_index)
        x_test = features_unpackage(train_data.features, test_index)
    else:
        estimator = model
        x_train = features_unpackage(train_data.features, train_index, train_data.features_index)
        x_test = features_unpackage(train_data.features, test_index, train_data.features_index)

    y = train_data.target.array
    fit_weighted(estimator, x_train, y[train_index], _weights(train_data, train_index))
    pred = estimator.predict(x_test)

    proba = None
    if classes is not None and hasattr(estimator, "predict_proba"):
        fold_proba = estimator.predict_proba(x_test)
        # A fold's training rows may miss a class: align columns to all classes.
        proba = np.zeros((len(test_index), len(classes)))
        proba[:, np.searchsorted(classes, estimator.classes_)] = fold_proba
    return pred, proba, estimator


def _weights(train_data: TrainData, rows):
    """The weights of these rows, or None without weights."""
    return None if train_data.weights is None else train_data.weights.array[rows]


def _restore_n_jobs(estimator, original_model):
    """Give the saved model back the n_jobs the user set (workers train single-threaded)."""
    final = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
    if not hasattr(original_model, "get_params") or type(final) is not type(original_model):
        return
    n_jobs = original_model.get_params(deep=False).get("n_jobs")
    if n_jobs is not None and "n_jobs" in final.get_params(deep=False):
        final.set_params(n_jobs=n_jobs)


def _save_finished(result, train_data: TrainData, estimator) -> None:
    """Write this configuration's model and / or report now, instead of after the whole run.
    Never raises: a failed save is logged and recorded, the run goes on."""
    save = train_data.save
    _restore_n_jobs(estimator, train_data.model)
    unfitted, result.model = result.model, estimator
    try:
        _write_saved(result, train_data, save)
    finally:
        result.model = unfitted  # ship back metrics only; the fitted model is on disk


def _write_saved(result, train_data: TrainData, save) -> None:
    """Into save.folder/<save_name>/: the model file and / or the report; records saved_files / save_errors."""
    from pathlib import Path

    from fitfleet.visualization.core import safe_call
    result.features_index = train_data.features_index  # the report names them (set again when shipped back)
    result.feature_columns = save.feature_columns
    result.n_columns = save.n_columns
    result.class_names = save.class_names
    result.schema = train_data.schema if train_data.mixed else None
    folder = Path(save.folder) / train_data.save_name
    files, errors = [], []
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        result.saved_files, result.save_errors = [], [f"{folder}: {type(e).__name__}: {e}"]
        return
    if save.model:
        path, error = safe_call(result.save_model, folder, what=f"saving the model {train_data.save_name}")
        files += [] if path is None else [Path(path)]
        errors += [] if error is None else [f"model: {type(error).__name__}: {error}"]
    if save.report_format is not None:
        paths, error = safe_call(result.save_report, str(folder), save.report_format,
                                 what=f"{save.report_format.label} report of {train_data.save_name}")
        files += [Path(p) for p in paths or []]
        errors += [] if error is None else [f"report: {type(error).__name__}: {error}"]
    result.last_visualizations = None  # statuses of the plots in the saved report: not needed in the parent
    result.saved_files, result.save_errors = files, errors


def _is_classification(train_data: TrainData) -> bool:
    return getattr(train_data.results_type, "is_classification", False)


def _classes(train_data: TrainData) -> np.ndarray | None:
    """Every class code of the target (classification), or None. The run finds them once and
    sends them with every task; a task built without them finds them itself."""
    if train_data.classes is not None:
        return train_data.classes
    return np.unique(train_data.target.array) if _is_classification(train_data) else None


@force_gc
def train_test_split_mc(train_data: TrainData):
    classes = _classes(train_data)
    save = train_data.save is not None
    start = time.perf_counter()
    # when saving, fit the estimator refit() would build: same rows, so it is the model to save
    pred, proba, estimator = _fit_predict(train_data, train_data.train_index, train_data.test_index, classes,
                                          full=save)
    fit_time = time.perf_counter() - start

    result = train_data.results_type(clone(train_data.model, safe=False))
    result.evaluate(train_data.target.array[train_data.test_index], pred, proba,
                    _weights(train_data, train_data.test_index))
    result.validation = ValidationType.train_test_split
    result.fit_time = fit_time
    if save:
        _save_finished(result, train_data, estimator)
    return _strip_fitted_model(result, result.model, train_data.features_index, train_data.candidate_id, train_data)


def _fold_splits(train_data: KFoldsTrainData):
    """(train, test) row indexes per fold; only the folds of train_data.fold_range when it is set."""
    splits = _every_fold_split(train_data)
    if train_data.fold_range is None:
        return splits
    start, stop = train_data.fold_range
    return islice(splits, start, stop)  # the folds before start cost an index concatenation each, no fit


def _every_fold_split(train_data: KFoldsTrainData):
    """(train, test) row indexes of every fold of the task, repeat 1's first."""
    if train_data.folds is None:  # direct call without precomputed folds
        kf = KFold(n_splits=train_data.number_of_folds, shuffle=train_data.shuffle,
                   random_state=train_data.random_state if train_data.shuffle else None)
        yield from kf.split(np.empty(train_data.target.shape[0]))
        return
    folds = train_data.folds.array
    # the stable sort order of the ids, precomputed by the run (None: sorted here, once per task)
    order = None if train_data.fold_order is None else train_data.fold_order.array
    if train_data.time_splits is not None:  # folds = time position of every row; train comes before test
        if order is None:
            order = np.argsort(folds, kind="stable")
        positions = folds[order]
        for bounds in train_data.time_splits:
            train_start, train_stop, test_start, test_stop = np.searchsorted(positions, bounds)
            yield order[train_start:train_stop], order[test_start:test_stop]
        return
    # k_folds(repeats=): one row of fold ids per repeat; the folds of repeat 1 come first
    if folds.ndim == 2 and train_data.repeat_index is not None:  # this task runs one repeat only
        folds = folds[train_data.repeat_index]
        order = None if order is None else order[train_data.repeat_index]
    if folds.ndim == 1:
        folds, order = folds[np.newaxis], None if order is None else order[np.newaxis]
    for k, ids in enumerate(folds):
        yield from _k_fold_splits(ids, train_data.number_of_folds, None if order is None else order[k])


def _k_fold_splits(folds: np.ndarray, number_of_folds: int, order: np.ndarray | None = None):
    """(train, test) row indexes of each fold, from the fold id of every row. `order`: the ids'
    stable sort order, when it is already known."""
    if order is None:
        order = np.argsort(folds, kind="stable")
    # rows with fold id -1 (left out of a halving round) sort first and are skipped
    bounds = np.searchsorted(folds[order], np.arange(number_of_folds + 1))
    for k in range(number_of_folds):
        test = order[bounds[k]:bounds[k + 1]]
        train = np.concatenate([order[bounds[0]:bounds[k]], order[bounds[k + 1]:]])
        yield train, test


@force_gc
def train_k_folds_mc(train_data: KFoldsTrainData):
    """Each fold's own model predicts that fold's test rows; the out-of-fold
    predictions are concatenated once and scored together."""
    classes = _classes(train_data)
    y = train_data.target.array
    preds, truths, probas, train_sizes, weights = [], [], [], [], []
    start = time.perf_counter()
    for train_index, test_index in _fold_splits(train_data):
        train_sizes.append(len(train_index))
        pred, proba, _ = _fit_predict(train_data, train_index, test_index, classes)
        preds.append(pred)
        truths.append(y[test_index])
        weights.append(_weights(train_data, test_index))
        if proba is not None:
            probas.append(proba)
    fit_time = time.perf_counter() - start

    result = train_data.results_type(clone(train_data.model, safe=False))
    result.evaluate(np.concatenate(truths), np.concatenate(preds),
                    np.concatenate(probas) if probas else None,
                    None if train_data.weights is None else np.concatenate(weights))
    # Measurements for the report: folds are concatenated in order, so fold k is the
    # k-th block of fold_sizes[k] rows of the pooled predictions.
    result.fit_time = fit_time
    result.fold_sizes = np.array([len(t) for t in truths], dtype=np.int64)
    if train_data.fold_range is not None:  # some folds of a configuration: BaseML joins its parts
        result.fold_start = train_data.fold_range[0]
    elif train_data.repeat_index is None:
        result.repeats = train_data.repeats  # fold_sizes lists every repeat's folds, repeat 1 first
    else:  # one repeat of several: BaseML joins the repeats of this configuration
        result.repeat_index = train_data.repeat_index
    if train_data.time_splits is not None:  # walk-forward: training grows split by split
        result.train_sizes = np.array(train_sizes, dtype=np.int64)

    if train_data.validation is not None:
        result.validation = train_data.validation
    elif train_data.number_of_folds == train_data.target.shape[0]:
        result.validation = ValidationType.leave_one_out
    else:
        result.validation = ValidationType.k_folds
    if train_data.save is not None:
        # like refit(): the saved model is fitted on every row (not counted in fit_time)
        estimator = _full_estimator(train_data)
        every_row = np.arange(len(y))
        fit_weighted(estimator, features_unpackage(train_data.features, every_row), y,  # a copy, not a view
                     _weights(train_data, every_row))
        _save_finished(result, train_data, estimator)
    return _strip_fitted_model(result, result.model, train_data.features_index, train_data.candidate_id, train_data)


def select_k_best_many(algorithm, features: np.ndarray, target: np.ndarray, ks) -> list:
    """Top-k feature indexes for every k in `ks` from a single scoring pass.

    SelectKBest's scores don't depend on k, so score once and re-read the support
    mask per k (same tie-breaking as fitting SelectKBest per k).
    """
    n_features = features.shape[1]
    select = SelectKBest(algorithm, k="all").fit(features, target)
    out, seen = [], set()
    for k in ks:
        if k >= n_features:
            idx = list(range(n_features))
        else:
            select.k = k
            idx = np.where(select.get_support())[0]
        key = tuple(int(i) for i in idx)
        if key not in seen:  # k values above the feature count all give the full set
            seen.add(key)
            out.append(idx)
    return out
