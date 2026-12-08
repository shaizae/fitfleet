import datetime as dt
import multiprocessing
import os
import sys
import uuid
import warnings
import weakref
from abc import ABC, abstractmethod
from dataclasses import replace
from functools import partial, wraps
from itertools import count
from multiprocessing.pool import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas import DataFrame, Series
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import GroupShuffleSplit, TimeSeriesSplit, train_test_split as sk_train_test_split
from tqdm import tqdm

from fitfleet.encoding import ENCODING_PARAM, ENCODINGS, MAX_ONEHOT
from fitfleet.features import Features
from fitfleet.metrics import Metric, resolve as resolve_metric
from fitfleet.schema import ColumnSchema, id_like_columns, to_pandas
from fitfleet.search import (Candidate, CandidateSpace, FeatureSearch, SearchSettings, greedy_features, rank,
                            successive_halving)
from fitfleet.significance import DEFAULT_ALPHA, compare_to_best
from fitfleet.target import Target
from fitfleet.tracking import TrackedTask, current_stage, execution, stage, tracked
from fitfleet.workers import init_worker, train_k_folds_mc, train_test_split_mc, select_k_best_many
from fitfleet.train_data import TrainData, KFoldsTrainData, SaveSettings, fit_weighted, full_estimator, weight_key
from fitfleet.utils import ReportFormat, Sound, ValidationType, is_fitted, create_shared_memory, cleanup_shared_memory, run_block_name, \
    SharedMemory
from fitfleet.utils.feature_selection import brute_force, fill_missing, select_k_best_columns
from fitfleet.utils.postgres import read_postgres
from fitfleet.utils.sound import play_wav


# Start workers as fresh interpreters on every OS. Linux defaults to fork(), which can deadlock
# when the pool is created from a threaded program (e.g. a threaded caller).
_MP_CONTEXT = multiprocessing.get_context("spawn")


def _tracked_run(name: str, operation: str):
    """Track a training run: a stage of the active execution, or an execution of its own (kept in
    `self._execution`, console off) when nothing is tracked. Failures are recorded and re-raised."""
    def decorate(method):
        @wraps(method)
        def wrapper(self, *args, **kwargs):
            arguments = {k: v for k, v in kwargs.items() if isinstance(v, (int, float, bool, str))}
            arguments.update({f"arg{i}": v for i, v in enumerate(args) if isinstance(v, (int, float, bool, str))})
            with execution(name, module=__name__, operation=operation, console=False,
                           metadata={**self._run_metadata(), **arguments}) as tracker:
                self._execution = tracker
                return method(self, *args, **kwargs)
        return wrapper
    return decorate


class BaseML(ABC):
    """Runs every model x feature subset x hyper-parameter combination in a process pool.

    The pool is created on first use and reused by later runs on the same object
    (starting worker processes costs seconds on Windows). Call close(), or use the
    object as a context manager, to stop the workers early; otherwise they stop when
    the object is garbage-collected or the interpreter exits.

    `sound` (a Sound) plays once when the object goes out of scope - the end of its
    `with` block, or garbage collection - if at least one training run finished.
    """
    _process_limit: int = max(1, (os.cpu_count() or 1) // 2)  # cpu_count() is None when unknown
    random_state = None
    # Restart each worker after this many tasks (None = never). Restarting re-imports
    # sklearn (~1 s per worker on Windows); only set it if workers leak memory.
    max_tasks_per_child: int | None = None
    # k_folds: when there are too few configurations to give every worker several tasks, split each
    # configuration's folds over several tasks (one fold each, at most), joined into one result in the
    # parent - identical to one task running every fold. False: one task per configuration (per repeat).
    split_folds: bool = True
    # tasks per worker k_folds aims for when it splits folds: enough that a slow task doesn't leave
    # the others idle at the end
    tasks_per_worker: int = 4
    # brute_force_features() refuses more subsets than this (2^n - 1 grows fast).
    max_feature_combinations: int = 50_000
    # e.g. np.float32: halves shared memory and copy time; may change results slightly.
    features_dtype = None
    # How categorical columns are encoded for each model: "auto" (one-hot for linear / distance
    # models, codes for tree models, native categories for HistGradientBoosting), "onehot" or
    # "ordinal" (codes for every model) or "target" (target encoding for every model). See fitfleet.encoding.
    categorical_encoding = "auto"
    # auto encoding: categorical columns with more categories than this are target encoded
    # (instead of one-hot) for models that are not trees.
    max_onehot_categories = MAX_ONEHOT

    # set by subclasses
    results_type = None
    default_criteria = None  # metric search() compares candidates with unless told otherwise
    _encode_target = True

    def __init__(self, sound: Sound | str = Sound.none, log_dir: str | Path = "logs"):
        """log_dir: folder that save_pdf_log / save_html_log / save_json_log write the execution log into."""
        self.sound = Sound(sound)
        self._log_dir = Path(log_dir)
        self._sound_finalizer = None
        self._features_index: list[list[int]] = None
        self._all_features = True  # use every column of the (transformed) data
        self._hyper_parameter: dict[str, list[Any]] = {}
        self.features = None
        self.targets = None
        self._train_data = None
        self._train_index = None  # rows used for training by the last train_test_split
        self._groups = None  # group code (0..n_groups-1) of every row, or None (no groups given to set())
        self._group_labels = None  # the group of every row as set() got it, or None
        self._weights = None  # set(sample_weight=): the weight of every row, or None
        self._weights_shared = None  # the weights in shared memory during a run
        self._run_classes = None  # classification: the class codes, found once per run for every task
        self._time = None  # set(time=...): the time of every row (rows are sorted by it), or None
        self._unsorted_dates: list[str] = []  # date columns whose values are not in row order
        self._holdout = None  # (train rows, hold-out rows) of the last time_series_split(holdout=)
        self._results = None
        self._run_id = None
        self._pool = None
        self._pool_size = None
        self._pool_finalizer = None
        self._search = SearchSettings()
        self._feature_search: FeatureSearch | None = None
        self.search_log: list[dict] = []  # one entry per round of the last run
        # ExecutionTracker of the last run (its own one, or the enclosing tracker when the run was
        # started inside a tracked execution). Users see it only through the three log properties.
        self._execution = None
        self.save_folder: Path | None = None  # where the last run's save= files went

    # ------------------------------------------------------------------ setup
    def set(self, features: DataFrame, target: np.ndarray | Series, models: list[BaseEstimator],
            categorical: list[str] | None = None, numeric: list[str] | None = None,
            ordinal: dict[str, list] | None = None, datetime: list[str] | None = None,
            text: list[str] | None = None, drop_ids: bool = True, groups: np.ndarray | Series | None = None,
            time: str | np.ndarray | Series | None = None, sample_weight: np.ndarray | Series | None = None):
        """The data and the models to try.

        `features` may mix numeric, boolean, categorical (text / pandas category), ordinal and
        date and free-text columns and hold missing values; see fitfleet.schema and fitfleet.encoding.
        pandas or polars input. Kinds are detected; declare them to override: `categorical` (e.g.
        codes stored as numbers), `numeric`, `ordinal` ({column: [values, lowest first]}),
        `datetime` (text to parse as dates) and `text` (free text, embedded as numbers).

        drop_ids: leave out text columns where (almost) every row has its own value (ids, keys),
        with a warning - as categories they can't generalize. Declared columns are always kept.

        groups: optional. Rows that belong together (e.g. the same patient, user or store): a
        NumPy array or a pandas / polars Series with one value per row. When given,
        a group is never split between training and testing: k_folds uses StratifiedGroupKFold
        (classification) / GroupKFold (regression), train_test_split, halving rounds and
        feature_selection pick whole groups, and leave_one_group_out() is available.
        None (the default) = every row stands alone, as before.

        time: optional. When each row happened, for time_series_split(): the name of a column of
        `features` (it stays a feature) or one value per row (dates, timestamps or numbers). The
        rows (with their target and groups) are sorted by it, oldest first, so the time order
        doesn't depend on the order the rows came in. feature_selection() then holds out the
        oldest rows instead of random ones.

        sample_weight: optional. How much each row counts, one non-negative value per row (a
        NumPy array or Series). Every model is fitted with the weights of its training rows (a
        model whose fit() takes no sample_weight trains unweighted, with a warning), and every
        metric is weighted by the weights of the rows it scores. The weights follow the rows:
        time= sorting, feature_selection's hold-out and halving rounds keep them aligned."""
        features, target = to_pandas(features), to_pandas(target)
        if isinstance(target, Series):
            target = target.to_numpy(copy=True)
        group_values = None
        if groups is not None:
            groups = to_pandas(groups)
            if not isinstance(groups, (np.ndarray, Series)):
                raise TypeError(f"groups must be a numpy array or a Series, not {type(groups).__name__}")
            group_values = np.asarray(groups)
        weights = self._weight_values(sample_weight, len(target))
        self._time, self._holdout, self._unsorted_dates = None, None, []
        if time is not None:
            times = self._time_values(time, features, len(target))
            order = np.argsort(times, kind="stable")  # equal times keep their order
            if (order != np.arange(len(order))).any():
                features = (features.iloc[order].reset_index(drop=True) if isinstance(features, DataFrame)
                            else np.asarray(features)[order])
                target = np.asarray(target)[order]
                if group_values is not None:
                    group_values = group_values[order]
                if weights is not None:
                    weights = weights[order]
            self._time = times[order]
        self._groups = self._group_codes(group_values, len(target))
        self._weights = weights
        self._group_labels = None if self._groups is None else np.asarray(group_values).copy()

        schema = None
        if isinstance(features, DataFrame):
            declared = {*(categorical or ()), *(numeric or ()), *(ordinal or {}), *(datetime or ()), *(text or ())}
            ids = [c for c in id_like_columns(features) if c not in declared] if drop_ids else []
            if ids and len(ids) < features.shape[1]:
                warnings.warn(f"left out id-like columns {ids}: almost every row has its own value, so they "
                              f"can't generalize (declare them categorical, or set drop_ids=False, to keep them)",
                              stacklevel=2)
                features = features.drop(columns=ids)
            schema = ColumnSchema.infer(features, categorical, numeric, ordinal, datetime, text,
                                        random_state=self.random_state)
            dates = [schema.columns[i] for i in schema.datetime_index]
            if dates and time is None:
                self._unsorted_dates = [c for c in dates if not self._in_time_order(features[c])]
                warnings.warn(f"date columns {dates}: when rows are ordered in time, shuffled folds let models "
                              f"learn from the future and scores come out optimistic - consider "
                              f"set(..., time={str(dates[0])!r}) and time_series_split(), which trains only on "
                              f"rows before the ones it tests", stacklevel=2)
        self.features = Features()
        self.features.load_new_data(features, schema)

        self.targets = Target(encode=self._encode_target)
        self.targets.load_new_data(target)

        self._features_index = [list(range(self.features.n_selectable))]
        self._all_features = True
        self._feature_search = None
        self._train_data = [TrainData(model, self.results_type) for model in models]

    @staticmethod
    def _group_codes(values, n_rows: int) -> np.ndarray | None:
        """Group labels as codes 0..n_groups-1 (None stays None)."""
        if values is None:
            return None
        values = np.asarray(values)
        if values.ndim != 1 or len(values) != n_rows:
            raise ValueError(f"groups must have one value per row ({n_rows}), not shape {values.shape}")
        codes, uniques = pd.factorize(values)
        if (codes < 0).any():
            raise ValueError("groups has missing values: every row needs a group")
        if len(uniques) < 2:
            raise ValueError("groups needs at least 2 different groups")
        return codes.astype(np.int64)

    @staticmethod
    def _weight_values(sample_weight, n_rows: int) -> np.ndarray | None:
        """set(sample_weight=...) as a float array, checked: one finite value >= 0 per row, not all 0."""
        if sample_weight is None:
            return None
        values = to_pandas(sample_weight)
        if not isinstance(values, (np.ndarray, Series)):
            raise TypeError(f"sample_weight must be a numpy array or a Series, not {type(values).__name__}")
        try:
            values = np.asarray(values, dtype=float)
        except (TypeError, ValueError):
            raise ValueError("sample_weight must hold numbers") from None
        if values.ndim != 1 or len(values) != n_rows:
            raise ValueError(f"sample_weight must have one value per row ({n_rows}), not shape {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError("sample_weight has missing or infinite values: every row needs a weight")
        if (values < 0).any():
            raise ValueError("sample_weight can't be negative")
        if not (values > 0).any():
            raise ValueError("sample_weight is 0 for every row")
        return values.copy()

    @property
    def sample_weight(self) -> np.ndarray | None:
        """The weight of every row from set(sample_weight=...), or None. A copy; rows that
        feature_selection held out are no longer included."""
        return None if self._weights is None else self._weights.copy()

    @staticmethod
    def _time_values(time, features, n_rows: int) -> np.ndarray:
        """set(time=...) as one sortable value per row: a column name of `features`, or values."""
        if isinstance(time, str):
            if not isinstance(features, DataFrame) or time not in features.columns:
                raise ValueError(f"time={time!r} is not a column of features")
            values = features[time]
        else:
            values = to_pandas(time)
            if not isinstance(values, (np.ndarray, Series, pd.Index)):
                raise TypeError(f"time must be a column name, a numpy array, a Series or an Index, not {type(values).__name__}")
            values = np.asarray(values)
            if values.ndim != 1 or len(values) != n_rows:
                raise ValueError(f"time must have one value per row ({n_rows}), not shape {values.shape}")
            values = Series(values)
        if values.dtype == object or pd.api.types.is_string_dtype(values):
            try:  # dates as text sort as dates, not as text ("2/1" after "10/1")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    values = pd.to_datetime(values, format="mixed")
            except (ValueError, TypeError):
                pass
        if values.isna().any():
            raise ValueError("time has missing values: every row needs a time")
        return values.to_numpy()

    @staticmethod
    def _in_time_order(column: Series) -> bool:
        """Whether a date column's values (missing ones left out) never go back in time."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                dates = pd.to_datetime(column, errors="coerce", format="mixed")
            except (ValueError, TypeError):
                return True  # can't tell
        return bool(dates.dropna().is_monotonic_increasing)

    @property
    def time(self) -> np.ndarray | None:
        """The time of every row from set(time=...) (rows are sorted by it), or None. A copy."""
        return None if self._time is None else self._time.copy()

    @property
    def groups(self) -> np.ndarray | None:
        """The group of every row, as set() got it (labels, not codes), or None when set() got
        no groups. Rows that feature_selection held out are no longer included. A copy."""
        return None if self._group_labels is None else self._group_labels.copy()

    @property
    def n_groups(self) -> int | None:
        """How many groups set() got, or None when it got no groups."""
        return None if self._groups is None else int(self._groups.max()) + 1

    def postgres_set(self, connection: str | dict, features_query: str, target_query: str,
                     models: list[BaseEstimator], params: Any = None, **set_kwargs):
        """Like set(), but the features and the target are read from PostgreSQL (needs psycopg:
        pip install fitfleet[postgres]).

        connection: a URL ('postgresql://user:password@host:5432/dbname') or a dict of psycopg
        connect arguments ({"host", "port", "dbname", "user", "password", ...}).
        features_query: a SELECT returning one column per feature.
        target_query: a SELECT returning exactly one column: the target, for the same rows in the
        same order as features_query (give both the same ORDER BY).
        params: optional query parameters, passed with both queries (e.g. %(name)s placeholders).
        Other keyword arguments (categorical, numeric, ordinal, datetime, text, drop_ids, groups, time,
        sample_weight) go to
        set()."""
        features, target = read_postgres(connection, features_query, target_query, params)
        if features.shape[1] == 0 or len(features) == 0:
            raise ValueError("features_query returned no data")
        if target.shape[1] != 1:
            raise ValueError(f"target_query must return exactly one column, not {list(target.columns)}")
        if len(target) != len(features):
            raise ValueError(f"features_query returned {len(features)} rows but target_query {len(target)}: "
                             f"both must return the same rows in the same order (use the same ORDER BY)")
        self.set(features, target.iloc[:, 0], models, **set_kwargs)

    @staticmethod
    def process_limit(new_limit: int):
        if new_limit < 1:
            raise ValueError("limit must be greater than 0")
        BaseML._process_limit = min(new_limit, os.cpu_count() or 1)

    def set_hyper_parameters(self, hyper_parameter: dict[str, list[Any]]):
        """Values to try per parameter name; each applies to the models that have that parameter.
        "categorical_encoding" (e.g. ["onehot", "target"]) applies to every model: the encodings of
        a mixed table's categorical columns are then compared on the same folds."""
        bad = [v for v in hyper_parameter.get(ENCODING_PARAM, []) if v not in ENCODINGS]
        if bad:
            raise ValueError(f"{ENCODING_PARAM} values must be in {list(ENCODINGS)}, not {bad}")
        self._hyper_parameter = hyper_parameter

    def search(self, strategy: str = "grid", n_iter: int | None = None, factor: float = 3,
               min_rows: int | None = None, select_by=None):
        """How the next k_folds / train_test_split chooses what to train.

        grid    every model x feature subset x hyper-parameter combination (default).
        random  n_iter combinations drawn at random from that grid.
        halving successive halving: all combinations (or a random n_iter of them) on a
                small share of the rows, the best 1/factor on factor x more rows, ...,
                the last round on all rows. min_rows = rows in the first round.
        select_by is the metric that decides who goes on (default accuracy / r2): a
        FilteringCriteria member, its name ("roc_auc", "mcc", ...) or a Metric - see fitfleet.metrics.
        """
        criteria = self._metric(select_by if select_by is not None else self.default_criteria, "select_by")
        settings = SearchSettings(strategy, n_iter, factor, min_rows, criteria)
        settings.validate()
        self._search = settings
        return self

    @property
    def results(self):
        return self._results

    # ------------------------------------------------------------------ pool
    def _get_pool(self) -> Pool:
        if self._pool is not None and self._pool_size == self._process_limit:
            return self._pool
        self.close()  # process limit changed: start a pool of the new size
        pool = Pool(processes=self._process_limit, initializer=init_worker,
                    maxtasksperchild=self.max_tasks_per_child, context=_MP_CONTEXT)
        self._pool, self._pool_size = pool, self._process_limit
        self._pool_finalizer = weakref.finalize(self, pool.terminate)
        return pool

    def close(self):
        """Stop the worker processes."""
        if self._pool is None:
            return
        self._pool_finalizer.detach()
        self._pool.terminate()
        self._pool.join()
        self._pool = self._pool_size = self._pool_finalizer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        if self._sound_finalizer is not None:
            self._sound_finalizer()  # plays now; a finalizer runs at most once

    # ------------------------------------------------------------------ sound
    def _training_finished(self):
        """Arm the end sound: it plays when this object goes out of scope."""
        if self._sound_finalizer is not None:
            self._sound_finalizer.detach()
        self._sound_finalizer = (weakref.finalize(self, _play_end_sound, self.sound)
                                 if self.sound is not Sound.none else None)

    @staticmethod
    def play_sound(sound: Sound | str):
        """Play `sound`; never raises (no sound device -> silently skipped).

        The sound is rendered as a WAV and played with winsound (Windows), afplay (macOS) or
        paplay / aplay (Linux); if none of those work, the terminal bell rings instead.
        """
        try:
            sound = Sound(sound)
            if sound is Sound.none:
                return
            if sound is not Sound.bell and play_wav(sound.wav_bytes()):
                return
            sys.stdout.write("\a")
            sys.stdout.flush()
        except Exception:
            pass

    def _run(self, func, tasks: list, desc: str) -> list:
        # Longest tasks first, so one slow model doesn't start last and leave the
        # other workers idle at the end.
        tasks = sorted(tasks, key=lambda task: task.cost(), reverse=True)
        pool = self._get_pool()
        # Batch small tasks to cut inter-process round trips; keep ~4 batches per worker
        # so the load still balances.
        chunksize = max(1, len(tasks) // (self._pool_size * 4))
        tracker, stage_id = current_stage()
        if tracker is not None:  # tasks report their pid / timing, and failures say which configuration
            func = TrackedTask(func, tracker.execution_id, stage_id)
        try:
            outcomes = list(tqdm(pool.imap_unordered(func, tasks, chunksize=chunksize),
                                 total=len(tasks), desc=desc))
        except BaseException as e:
            self.close()  # a worker may be stuck mid-task: start clean next run
            if tracker is not None:
                tracker.task_failed(e, parent=stage_id)
            raise
        return outcomes if tracker is None else tracker.tasks_done(outcomes, parent=stage_id)

    # ------------------------------------------------------------------ data
    def _start_run(self) -> str:
        self._holdout = None  # time_series_split sets it again after this
        self._run_id = uuid.uuid4().hex[:12]
        return self._run_id

    def _share_data(self) -> tuple[SharedMemory, SharedMemory]:
        """Features and target in shared memory for the workers."""
        with stage("Share data with workers", operation="copy features and target into shared memory") as s:
            X = self._share(self._training_features(), "features")
            y = self._share(self.targets.data, "target")
            self._weights_shared = None if self._weights is None else self._share(self._weights, "weights")
            # every task needs the class list (to align predict_proba columns): find it once here
            self._run_classes = (np.unique(self.targets.data)
                                 if getattr(self.results_type, "is_classification", False) else None)
            s.annotate(rows=int(X.shape[0]), columns=int(X.shape[1]) if len(X.shape) > 1 else 1,
                       megabytes=round((X.array.nbytes + y.array.nbytes) / 2 ** 20, 3),
                       weighted=self._weights is not None)
        self._warn_unweighted_models()
        return X, y

    def _warn_unweighted_models(self):
        """With sample_weight: warn once per run about models whose fit() can't take weights."""
        if self._weights is None:
            return
        names = sorted({type(td.model).__name__ for td in self._train_data if weight_key(td.model) is None})
        if names:
            warnings.warn(f"{', '.join(names)} can't take sample_weight in fit(): "
                          f"{'it trains' if len(names) == 1 else 'they train'} without the weights "
                          f"(the scores are still weighted)", stacklevel=4)

    def _run_metadata(self) -> dict:
        """What a run trains, for its execution record (shapes and names only, never data)."""
        try:
            return {"task": type(self).__name__, "rows": int(self.features.data.shape[0]),
                    "columns": int(self.features.data.shape[1]),
                    "models": [type(td.model).__name__ for td in self._train_data],
                    "hyper_parameters": sorted(self._hyper_parameter), "search": self._search.strategy,
                    "feature_search": None if self._feature_search is None else self._feature_search.direction,
                    "processes": self._process_limit}
        except Exception:  # noqa: BLE001 - not set up yet; the run itself will say what is missing
            return {"task": type(self).__name__}

    def _share(self, array: np.ndarray, kind: str) -> SharedMemory:
        return create_shared_memory(array, run_block_name(self._run_id or self._start_run(), kind))

    def _share_folds(self, ids: np.ndarray, name: str) -> tuple[SharedMemory, SharedMemory]:
        """Fold ids (or time positions) and their stable sort order, both in shared memory. Every
        task splits the rows from the same ids: sorting them once here spares each task a sort of
        every row (see workers._fold_splits). `name` is "folds" or "folds<round>"."""
        order = np.argsort(ids, axis=-1, kind="stable")
        return self._share(ids, name), self._share(order, name.replace("folds", "order"))

    def _training_features(self) -> np.ndarray:
        """Raw features: recorded preprocessing is refitted inside every split."""
        features = self.features.raw_data
        if self.features_dtype is not None:
            features = features.astype(self.features_dtype, copy=False)
        return np.ascontiguousarray(features)

    def _feature_sets(self) -> list:
        if self._all_features:
            return [list(range(self.features.n_selectable))]
        return self._features_index

    def _space(self) -> CandidateSpace:
        if ENCODING_PARAM in self._hyper_parameter and not self.features.mixed:
            raise ValueError(f"{ENCODING_PARAM} is searched only for tables with categorical, date, text "
                             f"columns or missing values; this table is purely numeric")
        return CandidateSpace([td.model for td in self._train_data], self._feature_sets(), self._hyper_parameter)

    def _task(self, candidate: Candidate, candidate_id: int, X: SharedMemory, y: SharedMemory,
              preprocessing: list) -> TrainData:
        td = self._train_data[candidate.model].copy()
        td.set_features_and_targets(X, y)
        td.set_features_selection(list(candidate.features) if candidate.features is not None else None)
        td.preprocessing = preprocessing
        td.candidate_id = candidate_id
        td.weights = self._weights_shared
        td.classes = self._run_classes
        params = dict(candidate.params or {})
        encoding = params.pop(ENCODING_PARAM, None)
        if self.features.mixed:
            td.schema = self.features.schema
            td.encoding = encoding or self.categorical_encoding
            td.encoding_searched = encoding is not None
            td.encoder_options = self._encoder_options()
        if params:
            td.model.set_params(**params)
        return td

    # ------------------------------------------------------------------ search
    def _criteria(self) -> Metric:
        return self._search.criteria if self._search.criteria is not None else Metric(self.default_criteria)

    @property
    @abstractmethod
    def _task_name(self) -> str:
        """"classification" or "regression": which metrics apply (see fitfleet.metrics)."""
        ...

    def _metric(self, criteria, what: str = "criteria"):
        """A FilteringCriteria member, its name or a Metric (see fitfleet.metrics) as a Metric."""
        return resolve_metric(criteria, self._task_name, what=what)

    def _default_min_rows(self, n_splits: int) -> int:
        """Smallest first halving round: two rows per fold (per class, for classification)."""
        y = self.targets.data
        n_classes = len(np.unique(y)) if self._stratify_labels(y) is not None else 1
        return max(2 * n_splits * n_classes, 20)

    def _subsample(self, rows: np.ndarray, n: int, rng: np.random.Generator, min_groups: int = 2) -> np.ndarray:
        """n of `rows`, stratified for classification. With groups: whole groups, in random
        order, until at least n rows (and at least min_groups groups) are picked."""
        if n >= len(rows):
            return rows
        if self._groups is not None:
            groups = self._groups[rows]
            order = rng.permutation(np.unique(groups))
            sizes = np.bincount(groups, minlength=self.n_groups)[order]
            k = max(int(np.searchsorted(np.cumsum(sizes), n)) + 1, min_groups)
            return np.sort(rows[np.isin(groups, order[:k])])
        stratify = self._stratify_labels(self.targets.data[rows])
        seed = int(rng.integers(2 ** 31 - 1))
        try:
            picked, _ = sk_train_test_split(rows, train_size=n, random_state=seed, stratify=stratify)
        except ValueError:
            if stratify is None:
                raise
            picked, _ = sk_train_test_split(rows, train_size=n, random_state=seed)
        return np.sort(picked)

    def _execute(self, evaluate, rows: np.ndarray, n_splits: int, min_steps: int | None = None) -> list:
        """Run the configured search. evaluate(candidates, rows, desc) trains one batch;
        `rows` are the rows a halving round may subsample from. min_steps: the fewest rows
        (groups, with groups) every halving round must keep - a time series split needs some."""
        strategy = (f"{self._feature_search.direction} feature selection" if self._feature_search is not None
                    else f"{self._search.strategy} search")
        with stage(f"Search ({strategy})", operation=f"choose and train configurations: {strategy}") as s:
            results = self._execute_search(evaluate, rows, n_splits, min_steps)
            for result in results:  # so a result's own report can name its features without refit()
                self._describe_data(result)
            s.annotate(configurations_trained=len(results), rounds=len(self.search_log) or 1)
            return results

    def _execute_search(self, evaluate, rows: np.ndarray, n_splits: int, min_steps: int | None = None) -> list:
        self.search_log = []
        settings, criteria = self._search, self._criteria()
        n_columns = self.features.n_selectable
        space = self._space()
        if self._feature_search is not None:
            if settings.strategy != "grid":
                raise ValueError(f"{self._feature_search.direction} feature selection can't be combined with "
                                 f"{settings.strategy} search")
            return greedy_features(evaluate, space.tracks(), n_columns, self._feature_search, criteria,
                                   self.search_log)
        rng = np.random.default_rng(self.random_state)
        if settings.n_iter is not None and settings.strategy in ("random", "halving"):
            candidates = space.sample(settings.n_iter, rng)
        else:
            candidates = space.all()
        if settings.strategy != "halving":
            return evaluate(candidates, None, "training")
        min_rows = settings.min_rows or self._default_min_rows(n_splits)
        min_groups = n_splits
        if min_steps is not None:
            min_groups = max(min_groups, min_steps)
            if self._groups is None:
                min_rows = max(min_rows, min_steps)
        min_rows = min(min_rows, len(rows))
        return successive_halving(evaluate, candidates, lambda n: self._subsample(rows, n, rng, min_groups), len(rows),
                                  min_rows, settings.factor, criteria, n_columns, self.search_log)

    def _fold_pieces(self, n_configurations: int, n_splits: int, repeats: int) -> int:
        """How many tasks k_folds splits each configuration's n_splits x repeats folds into: enough for
        tasks_per_worker tasks per worker, at most one fold each, and at least one per repeat (repeats
        always train in parallel)."""
        if not self.split_folds:
            return repeats
        wanted = -(-self.tasks_per_worker * self._process_limit // max(1, n_configurations))  # ceil
        return max(repeats, min(n_splits * repeats, wanted))

    @staticmethod
    def _join_parts(parts: list, pieces: int, repeats: int) -> list:
        """The results of a batch whose configurations were split into `pieces` fold ranges each
        (sorted by configuration, then first fold) joined into one result per configuration."""
        joined = []
        for start in range(0, len(parts), pieces):
            group = parts[start:start + pieces]
            if len({r.candidate_id for r in group}) != 1 or len(group) != pieces:
                raise RuntimeError("k-fold: the parts of a configuration did not all come back")
            joined.append(type(group[0]).join_parts(group, repeats))
        return joined

    def _evaluate_batch(self, func, tasks: list, desc: str) -> list:
        n_configurations = len({td.candidate_id for td in tasks})
        split = len(tasks) // max(1, n_configurations) if n_configurations < len(tasks) else 1
        what = f"{n_configurations} configuration(s)" + (f" x {split} fold ranges" if split > 1 else "")
        with stage(f"Train batch: {desc}", operation=f"train {what} in the process pool",
                   configurations=n_configurations, tasks=len(tasks), processes=self._process_limit):
            results = self._run(func, tasks, desc)
        # arrival order varies; keep runs reproducible (the parts of a configuration in fold order)
        results.sort(key=lambda r: (r.candidate_id, getattr(r, "repeat_index", 0) or 0,
                                    getattr(r, "fold_start", 0) or 0))
        return results

    # ------------------------------------------------------------------ splitting
    def _stratify_labels(self, y: np.ndarray):
        """Labels to stratify on, or None (regression)."""
        return None

    @abstractmethod
    def _make_splitter(self, n_splits: int, shuffle: bool, seed, y: np.ndarray = None, groups: np.ndarray = None):
        """The scikit-learn splitter for k_folds; a group splitter when `groups` is not None."""
        ...

    @staticmethod
    def _shared_seed(shuffle: bool, random_state):
        """One seed for all tasks, so every model is scored on the same folds."""
        if not shuffle:
            return None
        return random_state if random_state is not None else int(np.random.randint(2 ** 31 - 1))

    def _split_rows(self, ratio: float, y: np.ndarray, groups: np.ndarray = None):
        rows = np.arange(len(y))
        if groups is not None:  # ratio = fraction of the groups that go to training
            splitter = GroupShuffleSplit(n_splits=1, train_size=ratio, random_state=self.random_state)
            return next(splitter.split(rows, y, groups))
        stratify = self._stratify_labels(y)
        try:
            return sk_train_test_split(rows, train_size=ratio, random_state=self.random_state, stratify=stratify)
        except ValueError:
            if stratify is None:
                raise
            # a class too small to appear on both sides: fall back to a plain split
            return sk_train_test_split(rows, train_size=ratio, random_state=self.random_state)

    def _fold_ids(self, n_splits: int, shuffle: bool, seed, y: np.ndarray, groups: np.ndarray = None) -> np.ndarray:
        n = len(y)
        if groups is not None:
            groups = np.unique(groups, return_inverse=True)[1]  # codes 0..k-1 of the groups present
            if n_splits == groups.max() + 1:  # leave-one-group-out: every group is its own fold
                return groups.astype(np.int64)
        elif n_splits == n:  # leave-one-out: every row is its own fold
            return np.arange(n)
        ids = np.empty(n, dtype=np.int64)
        splitter = self._make_splitter(n_splits, shuffle, seed, y, groups)
        for fold, (_, test) in enumerate(splitter.split(np.zeros(n), y, groups)):
            ids[test] = fold
        return ids

    @staticmethod
    def _repeat_seeds(seed, repeats: int) -> list:
        """One shuffle seed per repeat: the first is `seed` (so repeats=1 makes the folds it always
        made), the others are drawn from it."""
        if repeats == 1 or seed is None:
            return [seed] * repeats
        rng = np.random.default_rng(seed)
        return [seed] + [int(s) for s in rng.integers(2 ** 31 - 1, size=repeats - 1)]

    def _repeated_fold_ids(self, n_splits: int, shuffle: bool, seeds: list, y: np.ndarray,
                           groups: np.ndarray = None) -> np.ndarray:
        """Fold id of every row: shape (n_rows,) for one repeat, (repeats, n_rows) for several."""
        if len(seeds) == 1:
            return self._fold_ids(n_splits, shuffle, seeds[0], y, groups)
        return np.stack([self._fold_ids(n_splits, shuffle, s, y, groups) for s in seeds])

    @staticmethod
    def _time_series_folds(n_rows: int, n_splits: int, gap: int, test_size: int | None,
                           max_train_size: int | None, groups: np.ndarray = None):
        """(time position of every row, splits) for a time series split. Without groups the position
        is the row's index; with groups it is the group's order of first appearance, so a group
        (e.g. one day) is never split. splits[k] = (train_start, train_stop, test_start, test_stop)
        of split k in positions, from scikit-learn's TimeSeriesSplit."""
        positions = np.arange(n_rows) if groups is None else pd.factorize(np.asarray(groups))[0]
        n_positions = int(positions.max()) + 1
        splitter = TimeSeriesSplit(n_splits=n_splits, gap=gap, test_size=test_size, max_train_size=max_train_size)
        splits = [(train[0], train[-1] + 1, test[0], test[-1] + 1)
                  for train, test in splitter.split(np.zeros(n_positions))]
        return positions.astype(np.int64), np.array(splits, dtype=np.int64)

    @staticmethod
    def _time_series_min_steps(n_splits: int, gap: int, test_size: int | None) -> int:
        """Fewest time steps (rows, or groups with groups) TimeSeriesSplit can split: every split
        needs at least one training step before its gap and test block."""
        n = n_splits + 1
        while n - gap - n_splits * (test_size or n // (n_splits + 1)) <= 0:
            n += 1
        return n

    # ------------------------------------------------------------------ runs
    @_tracked_run("train_test_split", "train and score every configuration on one train / test split")
    @cleanup_shared_memory
    def train_test_split(self, ratio: float = 0.8, save: SaveSettings | None = None):
        """ratio = fraction of rows used for training (0.8 -> 80% train, 20% test).

        save: a SaveSettings; each configuration's fitted model and report are written by its
        worker as soon as that configuration is trained, so you don't wait for the whole run (see
        _save_settings). None (the default) saves nothing."""
        if not 0 < ratio < 1:
            raise ValueError("ratio (fraction of rows used for training) must be between 0 and 1")
        self._start_run()
        save = self._save_settings(save, "train_test_split")
        save_number = count(1)
        X, y = self._share_data()
        with stage("Split rows", operation=f"split rows {ratio:.0%} train / {1 - ratio:.0%} test"):
            train_index, test_index = self._split_rows(ratio, y.array, self._groups)
        self._train_index = train_index
        preprocessing = self.features.preprocessing

        def evaluate(candidates, rows, desc):
            # a halving round trains on part of the training rows; the test rows stay the same
            train = train_index if rows is None else rows
            tasks = []
            for i, candidate in enumerate(candidates):
                td = self._task(candidate, i, X, y, preprocessing)
                td.set_indexes(train, test_index)
                if rows is None:  # halving rounds on part of the rows are not saved, only the last one
                    self._set_save(td, save, save_number)
                tasks.append(td)
            return self._evaluate_batch(train_test_split_mc, tasks, desc)

        self._results = self._execute(evaluate, np.sort(train_index), n_splits=5)
        self._training_finished()
        return self._results

    @_tracked_run("k_folds", "train and score every configuration with k-fold cross-validation")
    @cleanup_shared_memory
    def k_folds(self, n_splits: int = 5, shuffle: bool = True, save: SaveSettings | None = None,
                repeats: int = 1):
        """Score every configuration with n_splits-fold cross-validation.

        repeats: run the cross-validation this many times, each time with the rows shuffled into
        new folds (every model still gets the same folds). Each result pools the predictions of
        every repeat, so its metrics are steadier, and has repeats * n_splits fold scores, which
        makes the significance test of experiment_report() and filter_by(tied=True) much more
        reliable. Needs shuffle=True; costs repeats times the training.

        save: a SaveSettings; each configuration's model (fitted on all rows, as refit() does) and
        report are written by its worker as soon as that configuration is scored (see
        _save_settings). None (the default) saves nothing."""
        if n_splits <= 1:
            raise ValueError("n_splits must be greater than 1")
        if n_splits > len(self.targets.data):
            raise ValueError("n_splits must be less than dataset size")
        groups = self._groups
        if groups is not None and n_splits > self.n_groups:
            raise ValueError(f"n_splits ({n_splits}) can't be more than the number of groups ({self.n_groups})")
        leave_one_out = n_splits == len(self.targets.data)
        if isinstance(repeats, bool) or not isinstance(repeats, (int, np.integer)) or repeats < 1:
            raise ValueError("repeats must be a whole number >= 1")
        if repeats > 1 and not shuffle:
            raise ValueError("repeats > 1 needs shuffle=True: without shuffling every repeat makes the same folds")
        if repeats > 1 and (leave_one_out or (groups is not None and n_splits == self.n_groups)):
            raise ValueError("repeats > 1 needs k_folds: leave-one-out and leave-one-group-out always make "
                             "the same folds")
        if leave_one_out and self._search.strategy == "halving" and self._feature_search is None:
            raise ValueError("halving search needs k_folds or train_test_split, not leave-one-out")
        self._start_run()
        save = self._save_settings(save, "leave_one_out" if leave_one_out else "k_folds")
        save_number = count(1)
        X, y = self._share_data()
        seed = self._shared_seed(shuffle, self.random_state)
        seeds = self._repeat_seeds(seed, repeats)
        # Folds are computed once here, so every model is scored on identical folds.
        what = f"assign every row to one of {n_splits} folds" + (f", {repeats} times" if repeats > 1 else "")
        with stage("Compute folds", operation=what, n_splits=n_splits, repeats=repeats):
            folds, order = self._share_folds(self._repeated_fold_ids(n_splits, shuffle, seeds, y.array, groups),
                                             "folds")
        validation = ValidationType.leave_one_out if leave_one_out else ValidationType.k_folds
        preprocessing = self.features.preprocessing
        round_number = count(1)

        def evaluate(candidates, rows, desc):
            round_folds, round_order = folds, order
            if rows is not None:  # halving round: fold ids for these rows only, -1 = row not used
                ids = np.full(folds.shape, -1, dtype=np.int64)
                ids[..., rows] = self._repeated_fold_ids(n_splits, shuffle, seeds, y.array[rows],
                                                         None if groups is None else groups[rows])
                round_folds, round_order = self._share_folds(ids, f"folds{next(round_number)}")
            tasks = [KFoldsTrainData.set_from_train_data(self._task(c, i, X, y, preprocessing),
                                                         number_of_folds=n_splits, shuffle=shuffle,
                                                         random_state=seed, folds=round_folds,
                                                         validation=validation, repeats=repeats,
                                                         fold_order=round_order)
                     for i, c in enumerate(candidates)]
            if rows is None:  # halving rounds on part of the rows are not saved, only the last one
                for td in tasks:
                    self._set_save(td, save, save_number)
            pieces = self._fold_pieces(len(tasks), n_splits, repeats)
            if pieces > 1 and all(td.save is None for td in tasks):
                # each configuration's folds over several tasks, so they train in parallel; a saving task
                # keeps every fold, because its model and report need all of them
                ranges = [(int(r[0]), int(r[-1]) + 1) for r in np.array_split(np.arange(n_splits * repeats), pieces)]
                tasks = [replace(td, fold_range=r) for td in tasks for r in ranges]
                return self._join_parts(self._evaluate_batch(train_k_folds_mc, tasks, desc), pieces, repeats)
            return self._evaluate_batch(train_k_folds_mc, tasks, desc)

        self._results = self._execute(evaluate, np.arange(len(y.array)), n_splits)
        self._training_finished()
        return self._results

    def leave_one_out(self, save: SaveSettings | None = None):
        """k_folds with one row per fold. save: a SaveSettings, as in k_folds."""
        if self._groups is not None:
            raise ValueError("set() got groups: use leave_one_group_out(), which keeps each group together")
        return self.k_folds(n_splits=len(self.targets.data), save=save)

    def leave_one_group_out(self, save: SaveSettings | None = None):
        """k_folds with one fold per group: each group is tested by models trained on all the others.
        Needs groups in set(). save: a SaveSettings, as in k_folds."""
        if self._groups is None:
            raise ValueError("leave_one_group_out needs groups: pass groups= to set()")
        return self.k_folds(n_splits=self.n_groups, shuffle=False, save=save)

    # ------------------------------------------------------------------ saving while training
    def _save_settings(self, save: SaveSettings | None, validation: str) -> SaveSettings | None:
        """The SaveSettings the workers get: the user's, with this run's folder, columns and class
        names filled in; None when there is nothing to save.

        Files go to save.folder/<Task>_<validation>_<date>_<run id>/<NNNN>_<Model>/: the model
        (model_*.joblib, load it with fitfleet.load) and the report (report_*.pdf / .html), the same
        files result.save_results() writes. NNNN numbers the configurations in the order they were
        sent; each result's `saved_files` lists its files. With halving search only the last round
        (all rows) is saved; with forward / backward selection every subset tried is saved.
        Saving costs time: one more fit per configuration for k_folds (on all rows) and the plots of
        every report. A failed save is logged and listed in `save_errors`; it never stops the run."""
        self.save_folder = None
        if save is None:
            return None
        if not isinstance(save, SaveSettings):
            raise TypeError(f"save must be a SaveSettings, not {type(save).__name__}")
        folder = (Path(save.folder) / f"{type(self).__name__}_{validation}_"
                                  f"{dt.datetime.now():%Y-%m-%d_%H-%M-%S}_{self._run_id}")
        folder.mkdir(parents=True, exist_ok=True)
        self.save_folder = folder
        columns = self.features.columns
        classes = self.targets.classes
        return replace(save, folder=str(folder), n_columns=self.features.n_selectable,
                       feature_columns=None if columns is None else list(columns),
                       class_names=None if classes is None else list(classes))

    @staticmethod
    def _set_save(td: TrainData, save: SaveSettings | None, number) -> None:
        if save is not None:
            td.save = save
            td.save_name = f"{next(number):04d}_{td.name}"

    @_tracked_run("time_series_split", "train and score every configuration on time-ordered splits")
    @cleanup_shared_memory
    def time_series_split(self, n_splits: int = 5, gap: int = 0, test_size: int | None = None,
                          max_train_size: int | None = None, holdout: int | float = 0,
                          save: SaveSettings | None = None):
        """Walk-forward validation (scikit-learn's TimeSeriesSplit): the rows must be in time order
        (set(..., time=) sorts them). Split k trains on everything before its test block and tests
        on the next block, so a model never sees the future. The first block is only trained on.

        gap: rows left out between the training rows and the test block of each split.
        test_size: rows in each test block (default: n_rows // (n_splits + 1)).
        max_train_size: train on at most this many of the latest rows (default: all earlier rows).
        holdout: the newest rows (an int) or share of the rows (a float below 1) kept out of every
        split; after the run, score_holdout() fits configurations on the rows before them (minus
        `gap`) and scores them there once - a last check on data no choice was made with.
        With groups in set(), a group is one time step (e.g. a day or a week): groups are ordered
        by first appearance, never split, and gap / test_size / max_train_size / holdout count groups.

        For classification every split's training rows must hold at least two classes; a class a
        split tests but never trained on gives a warning. Result.fold_metrics() scores each split,
        oldest first, and also gives its training rows.

        save: a SaveSettings, as in k_folds; each configuration's saved model is fitted on every
        row, hold-out included, as refit() does (score_holdout() fits on the rows before it)."""
        if n_splits <= 1:
            raise ValueError("n_splits must be greater than 1")
        if gap < 0:
            raise ValueError("gap must be 0 or more")
        if test_size is not None and self._search.strategy == "halving" and self._feature_search is None:
            raise ValueError("halving search trains on fewer rows each round: leave test_size at None")
        groups = self._groups
        n_rows = len(self.targets.data)
        self._warn_time_order()
        steps = np.arange(n_rows) if groups is None else pd.factorize(groups)[0]  # time step of every row
        n_steps = int(steps.max()) + 1
        n_holdout = self._holdout_steps(holdout, n_steps)
        first_holdout = n_steps - n_holdout
        cv_rows = np.flatnonzero(steps < first_holdout)
        if n_holdout and not (steps < first_holdout - gap).any():
            raise ValueError(f"gap={gap} leaves no rows to train on before the hold-out")
        # checked before training starts: TimeSeriesSplit raises when the splits don't fit
        positions, splits = self._time_series_folds(len(cv_rows), n_splits, gap, test_size, max_train_size,
                                                    None if groups is None else groups[cv_rows])
        self._check_time_series_classes(cv_rows, positions, splits)
        min_steps = self._time_series_min_steps(n_splits, gap, test_size)
        min_rows = self._search.min_rows
        if (self._search.strategy == "halving" and self._feature_search is None and groups is None
                and min_rows is not None and min_rows < min_steps):
            raise ValueError(f"halving min_rows={min_rows} is too few for {n_splits} time series splits with "
                             f"gap={gap}: use min_rows >= {min_steps}")
        self._start_run()
        save = self._save_settings(save, "time_series_split")
        save_number = count(1)
        self._holdout = None
        if n_holdout:
            self._holdout = (np.flatnonzero(steps < first_holdout - gap), np.flatnonzero(steps >= first_holdout))
        X, y = self._share_data()
        preprocessing = self.features.preprocessing
        round_number = count(1)

        def share_folds(rows, name):
            positions = np.full(len(y.array), -1, dtype=np.int64)  # -1 = row not used
            positions[rows], splits = self._time_series_folds(len(rows), n_splits, gap, test_size, max_train_size,
                                                              None if groups is None else groups[rows])
            return *self._share_folds(positions, name), splits

        with stage("Compute folds", operation=f"order rows in time and make {n_splits} walk-forward splits",
                   n_splits=n_splits, holdout_rows=n_rows - len(cv_rows)):
            folds, order, time_splits = share_folds(cv_rows, "folds")

        def evaluate(candidates, rows, desc):
            round_folds, round_order, round_splits = folds, order, time_splits
            if rows is not None:  # halving round: the subsample, still in time order
                round_folds, round_order, round_splits = share_folds(np.sort(rows), f"folds{next(round_number)}")
            tasks = [KFoldsTrainData.set_from_train_data(self._task(c, i, X, y, preprocessing),
                                                         number_of_folds=n_splits, shuffle=False,
                                                         random_state=None, folds=round_folds,
                                                         validation=ValidationType.time_series_split,
                                                         time_splits=round_splits, fold_order=round_order)
                     for i, c in enumerate(candidates)]
            if rows is None:  # halving rounds on part of the rows are not saved, only the last one
                for td in tasks:
                    self._set_save(td, save, save_number)
            return self._evaluate_batch(train_k_folds_mc, tasks, desc)

        self._results = self._execute(evaluate, cv_rows, n_splits, min_steps)
        self._training_finished()
        return self._results

    def _warn_time_order(self):
        """time_series_split() on rows that may not be in time order: warn (set(time=) sorts them)."""
        if self._time is not None:
            if self._groups is None and len(np.unique(self._time)) < len(self._time):
                warnings.warn("several rows share a time: rows of the same time can land on both sides of a "
                              "split - pass groups=<the time> to set() to keep each time step together",
                              stacklevel=4)
        elif self._unsorted_dates:
            column = self._unsorted_dates[0]
            warnings.warn(f"date column {column!r} goes back in time from one row to the next: "
                          f"time_series_split() needs rows in time order - use set(..., time={column!r}), "
                          f"which sorts them", stacklevel=4)

    @staticmethod
    def _holdout_steps(holdout, n_steps: int) -> int:
        """time_series_split(holdout=) as a number of time steps (rows, or groups)."""
        if isinstance(holdout, bool) or not isinstance(holdout, (int, float, np.integer, np.floating)):
            raise TypeError("holdout must be a number of rows (an int) or a share of the rows (a float below 1)")
        if isinstance(holdout, (float, np.floating)):
            if not 0 <= holdout < 1:
                raise ValueError("holdout as a share of the rows (a float) must be at least 0 and below 1")
            holdout = max(1, int(round(holdout * n_steps))) if holdout else 0
        holdout = int(holdout)
        if holdout < 0 or holdout >= n_steps:
            raise ValueError(f"holdout must be 0 or more and less than the {n_steps} time steps, not {holdout}")
        return holdout

    def _check_time_series_classes(self, rows: np.ndarray, positions: np.ndarray, splits: np.ndarray):
        """Classification: every split must train on two classes or more; warn when a split tests a
        class it never trained on (common at the start of a time series)."""
        y = self._stratify_labels(self.targets.data)
        if y is None:
            return
        y = np.asarray(y)[rows]
        classes = self.targets.classes

        def name(c):
            label = classes[c] if classes is not None else c
            return label.item() if isinstance(label, np.generic) else label  # 0.0, not np.float64(0.0)

        unseen = []
        for k, (train_start, train_stop, test_start, test_stop) in enumerate(splits, start=1):
            trained = np.unique(y[(positions >= train_start) & (positions < train_stop)])
            if len(trained) < 2:
                raise ValueError(f"time series split {k} trains only on class {name(trained[0])!r}: a model can't "
                                 f"learn from one class - use fewer splits or a smaller test_size, so the "
                                 f"first training block is bigger")
            tested = np.unique(y[(positions >= test_start) & (positions < test_stop)])
            missing = np.setdiff1d(tested, trained)
            if len(missing):
                unseen.append(f"split {k}: {[name(c) for c in missing]}")
        if unseen:
            warnings.warn(f"some splits test classes their training rows don't have, so those rows can't be "
                          f"predicted right ({'; '.join(unseen)}) - fewer splits make the training blocks bigger",
                          stacklevel=4)

    def score_holdout(self, results=None, criteria=None) -> list:
        """Score configurations on the hold-out of the last time_series_split(holdout=...).

        Each configuration is fit on every row before the hold-out (minus the run's gap) and
        scored once on the hold-out rows. results: the results to score (default: the best one of
        the last run, by criteria - default the search() metric). Returns new results with
        validation "holdout", whose models are already fitted (on the rows before the hold-out)."""
        if self._holdout is None:
            raise ValueError("no hold-out: run time_series_split(..., holdout=n) first")
        if results is None:
            if not self._results:
                raise ValueError("no results yet: run time_series_split(..., holdout=n) first")
            criteria = self._criteria() if criteria is None else self._metric(criteria)
            results = rank(self._results, criteria, self.features.n_selectable)[:1]
        train, test = self._holdout
        X, y, weights = self._training_features(), self.targets.data, self._weights
        classes = np.unique(y) if self._stratify_labels(y) is not None else None
        scored = []
        with stage("Score hold-out", operation=f"fit {len(results)} configuration(s) on the rows before the "
                                                f"hold-out and score them on its {len(test)} rows"):
            for result in results:
                model = clone(_unfitted_model(result.model), safe=False)
                estimator = self._estimator_for(result, clone(model, safe=False))
                fit_weighted(estimator, X[train], y[train], None if weights is None else weights[train])
                pred, proba = estimator.predict(X[test]), None
                if classes is not None and hasattr(estimator, "predict_proba"):
                    proba = np.zeros((len(test), len(classes)))
                    proba[:, np.searchsorted(classes, estimator.classes_)] = estimator.predict_proba(X[test])
                out = self.results_type(model)
                out.evaluate(y[test], pred, proba, None if weights is None else weights[test])
                out.validation = ValidationType.holdout
                out.features_index = result.features_index
                out.candidate_id = result.candidate_id
                out.categorical_encoding = getattr(result, "categorical_encoding", None)
                self._describe_data(out)
                out.model = estimator
                scored.append(out)
        return scored

    # ------------------------------------------------------------------ features
    @tracked("Feature selection", operation="choose feature subsets with a SelectKBest score function")
    def feature_selection(self, algorithm, number_of_features: list[int], oldest: bool | None = None):
        """Choose feature subsets with a SelectKBest score function (chi2, f_classif,
        f_regression, ...). 10% of the rows (with groups: of the groups) are used for the selection
        and then removed, so they never take part in training or testing.

        oldest: hold out the oldest 10% (the first rows / groups) instead of a random 10%, so the
        rows left for time_series_split() stay one unbroken stretch of time. Default: True when
        set() got time=, otherwise False."""
        rows = np.arange(len(self.targets.data))
        oldest = self._time is not None if oldest is None else oldest
        if self._groups is not None:
            if self.n_groups < 3:
                raise ValueError("feature_selection with groups needs at least 3 groups")
            if oldest:  # the first 10% of the groups in time order (order of first appearance)
                steps = pd.factorize(self._groups)[0]
                held_out = np.flatnonzero(steps < max(1, int(round(0.1 * (steps.max() + 1)))))
            else:
                splitter = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=self.random_state)
                _, held_out = next(splitter.split(rows, groups=self._groups))
        elif oldest:
            held_out = rows[:max(1, int(round(0.1 * len(rows))))]
        else:
            _, held_out = sk_train_test_split(rows, test_size=0.1, random_state=self.random_state)
        self._holdout = None  # its rows move: a time_series_split hold-out no longer applies
        mixed = self.features.mixed
        if mixed:  # score the original columns; the codes / NaN need preparing first
            algorithm = self._mixed_score_function(algorithm)
            raw = self.features.raw_data[held_out]
        features = self.features.pop_index(held_out)
        target = self.targets.pop_index(held_out)
        if self._time is not None:
            self._time = np.delete(self._time, held_out)
        if self._weights is not None:
            self._weights = np.delete(self._weights, held_out)
        if self._groups is not None:  # one group per remaining row, codes 0..n_groups-1
            self._groups = np.unique(np.delete(self._groups, held_out), return_inverse=True)[1].astype(np.int64)
            self._group_labels = np.delete(self._group_labels, held_out)
        if mixed:
            features = fill_missing(raw)
        # One scoring pass serves every k; no process pool needed.
        if mixed:
            self._features_index = select_k_best_columns(algorithm, features, target, number_of_features,
                                                         self.features.schema)
        else:
            self._features_index = select_k_best_many(algorithm, features, target, number_of_features)
        self._all_features = False
        self._feature_search = None

    def _encoder_options(self) -> dict:
        return {"max_onehot": self.max_onehot_categories, "regression": not self._encode_target,
                "random_state": self.random_state}

    def _mixed_score_function(self, algorithm):
        """The SelectKBest score function for a table with categorical columns: mutual information
        is told which columns are categories; other score functions would read codes as amounts."""
        name = getattr(algorithm, "__name__", "")
        schema = self.features.schema
        categorical = schema.categorical_index
        if name in ("mutual_info_classif", "mutual_info_regression"):
            mask = np.zeros(schema.n_matrix, dtype=bool)
            mask[schema.matrix_index(categorical)] = True
            return partial(algorithm, discrete_features=mask, random_state=self.random_state)
        if categorical:
            raise ValueError(f"{name or algorithm!r} can't score categorical columns "
                             f"{[self.features.schema.columns[i] for i in categorical]}: use mutual_info_classif / "
                             f"mutual_info_regression, brute_force_features(), forward_selection() or "
                             f"backward_elimination()")
        return algorithm

    @tracked("Brute-force feature subsets", operation="list every non-empty subset of the columns")
    def brute_force_features(self):
        """Every non-empty subset of the columns, including all of them."""
        n = self.features.n_selectable
        total = 2 ** n - 1
        if total > self.max_feature_combinations:
            raise ValueError(f"{n} features give {total:,} subsets (limit {self.max_feature_combinations:,}). "
                             f"Use feature_selection(), or raise {type(self).__name__}.max_feature_combinations.")
        self._features_index = [[int(i) for i in combo] for combo in brute_force(np.arange(n))]
        self._all_features = False
        self._feature_search = None

    def forward_selection(self, max_features: int | None = None, tol: float = 0.0):
        """Greedy alternative to brute_force_features(): start with no features and, for each
        model x hyper-parameter combination, keep adding the feature that improves the score
        most, while it improves by more than tol (and up to max_features). Every subset tried
        is in the results. Scored with the search() metric (default accuracy / r2)."""
        search = FeatureSearch("forward", max_features=max_features, tol=tol)
        search.validate()
        self._feature_search = search
        self._all_features = True

    def backward_elimination(self, min_features: int = 1, tol: float = 0.0):
        """Start with every feature and keep removing the one whose removal leaves the best
        score, while the score stays within tol of the best seen (down to min_features)."""
        search = FeatureSearch("backward", min_features=min_features, tol=tol)
        search.validate()
        self._feature_search = search
        self._all_features = True

    # ------------------------------------------------------------------ results
    def filter_by(self, criteria=None, top: int | None = None, at_least: float | None = None,
                  at_most: float | None = None, refit: bool = True, tied: bool = False,
                  alpha: float = DEFAULT_ALPHA) -> list:
        """The last run's results chosen by a metric, best first.

        criteria: a FilteringCriteriaClassification / FilteringCriteriaRegression member, its name
        ("mcc", "roc_auc", "log_loss", "median_ae", ...) or a Metric - your own one too: see
        fitfleet.metrics. Default: the search() metric (accuracy / r2).

        With no top / at_least / at_most: the best result - every result tied for the best value.
        at_least / at_most: only results whose value is >= at_least / <= at_most (both may be
        given). top: at most this many, the best first (after the bounds). Results the metric can't
        be computed for (e.g. ROC AUC without predict_proba) are left out.
        tied: the best result and every result statistically tied with it - the folds give no
        evidence it is worse (corrected resampled t-test at significance level alpha, see
        fitfleet.significance). k-fold runs only; k_folds(repeats=3) makes the test far more
        reliable. Combines with at_least / at_most / top, which apply afterwards.
        refit: fit the chosen results' models so they can be used or saved (as refit() does);
        False returns them as they are, which is fast for a large leaderboard."""
        if not self._results:
            raise ValueError("no results yet: run k_folds(), train_test_split() or time_series_split() first")
        if top is not None and (isinstance(top, bool) or not isinstance(top, (int, np.integer)) or top < 1):
            raise ValueError("top must be a whole number >= 1")
        criteria = self._criteria() if criteria is None else self._metric(criteria)
        values = {id(r): criteria.of(r) for r in self._results}
        ranked = [r for r in rank(self._results, criteria, self.features.n_selectable, values)
                  if not np.isnan(values[id(r)])]
        if not ranked:
            raise ValueError(f"{criteria.name} can't be computed for any result of the last run "
                             f"(e.g. a probability metric needs models with predict_proba)")
        if tied:
            _, tied_with_best = compare_to_best(ranked, criteria, alpha)
            if tied_with_best[0] is None:
                raise ValueError("tied=True compares results fold by fold, so it needs a k_folds() run "
                                 "(folds of at least 2 rows); the last run has no folds to compare")
            ranked = [r for r, t in zip(ranked, tied_with_best) if t]
        if at_least is not None:
            ranked = [r for r in ranked if values[id(r)] >= at_least]
        if at_most is not None:
            ranked = [r for r in ranked if values[id(r)] <= at_most]
        if top is not None:
            ranked = ranked[:top]
        elif at_least is None and at_most is None and not tied and ranked:
            best = values[id(ranked[0])]
            ranked = [r for r in ranked if values[id(r)] == best]
        return self.refit(ranked) if refit else ranked

    def experiment_report(self, criteria=None, all_params: bool = False, alpha: float = DEFAULT_ALPHA):
        """Summary of every configuration the last run trained (classification or regression).

        alpha: significance level of the comparison with #1. After k_folds() the leaderboard has
        p_vs_best and tied_with_best columns (see fitfleet.significance).

        criteria: metric to rank by (default accuracy / r2): any metric filter_by() takes; when it
        is not one of the results' main metrics it gets its own leaderboard column. Hyper-parameters set with
        set_hyper_parameters() are listed per configuration; all_params=True lists every one.
        Returns an ExperimentReport: print() it, or use .leaderboard / .summary / .best,
        .save_csv(folder) and .save_report(folder, ReportFormat.pdf | .html | .dual).
        """
        from fitfleet.results.experiment import ExperimentReport
        criteria = Metric(self.default_criteria) if criteria is None else self._metric(criteria)
        if not self._results:
            raise ValueError("no results yet: run k_folds(), train_test_split() or leave_one_out() first")
        task = self._task_name
        grid = None if all_params else self._hyper_parameter
        return ExperimentReport(task, self._results, criteria, self.features, grid,
                                hyper_parameters=self._hyper_parameter, class_names=self.targets.classes,
                                search_log=self.search_log, execution=self._execution, alpha=alpha)

    # ------------------------------------------------------------------ execution log of the last run
    def _tracker(self):
        if self._execution is None:
            raise RuntimeError("no execution log yet: run k_folds(), train_test_split() or leave_one_out() first")
        return self._execution

    @property
    def execution_log(self) -> str:
        """The last run's execution log as text: the summary (result, counts, failed and skipped
        stages with where and why), then the stage tree. print(run.execution_log) shows it."""
        return self._tracker().log()._report()

    @property
    def save_pdf_log(self) -> Path:
        """Write the last run's execution log (summary + stage tree) as a PDF into log_dir; its path."""
        return self._tracker().log()._save_pdf_log(self._log_dir)

    @property
    def save_html_log(self) -> Path:
        """Write the last run's execution log (the same as save_pdf_log) as one HTML file into log_dir; its path."""
        return self._tracker().log()._save_html_log(self._log_dir)

    @property
    def save_json_log(self) -> Path:
        """Write the last run's execution log (summary + stage tree + every stage) as JSON into log_dir; its path."""
        return self._tracker().log()._save_json_log(self._log_dir)

    def _estimator_for(self, result, model):
        """`model` as the estimator `result` describes: the recorded preprocessing, its feature
        subset and its categorical encoding in front, ready to fit on raw rows with every column."""
        encoding = getattr(result, "categorical_encoding", None) or self.categorical_encoding
        schema = self.features.schema if self.features.mixed else None
        return full_estimator(model, self.features.preprocessing, result.features_index, self.features.n_selectable,
                              schema, encoding, encoder_options=self._encoder_options())

    def _describe_data(self, result) -> None:
        """Tell a result about the data it was trained on: column names, schema, class names and
        the run's execution report (its save_report() adds it)."""
        result.feature_columns = list(self.features.columns) if self.features.columns is not None else None
        result.n_columns = self.features.n_selectable
        result.schema = self.features.schema if self.features.mixed else None
        result.class_names = self.targets.classes
        result._execution = self._execution

    def refit(self, results):
        """Fit the model of each result in this process so it can be saved or used.

        Workers return only metrics and predictions. train_test_split results are
        refitted on the same training rows; k-fold / leave-one-out / time series results on all rows.
        With preprocessing or a feature subset the fitted model is a Pipeline that takes
        raw rows with all columns, so it can be used on new data as is.
        """
        X, y = self._training_features(), self.targets.data
        for result in results:
            self._describe_data(result)
            if is_fitted(result.model):
                continue
            rows = self._train_index if result.validation == ValidationType.train_test_split else slice(None)
            estimator = self._estimator_for(result, result.model)
            fit_weighted(estimator, X[rows], y[rows], None if self._weights is None else self._weights[rows])
            result.model = estimator
        return results


def _unfitted_model(model):
    """The configured model of a result: refit() replaces it with a fitted Pipeline whose last step
    is the model (fitted models are cloned before use, so their fit doesn't matter)."""
    steps = getattr(model, "steps", None)
    if (is_fitted(model) and steps and steps[-1][0] == "model"
            and all(name in ("select", "encode") or name.startswith("pre") for name, _ in steps[:-1])):
        return steps[-1][1]  # a Pipeline full_estimator made, not one the user passed as a model
    return model


def _play_end_sound(sound: Sound):
    BaseML.play_sound(sound)  # looked up when it runs, so it can be replaced (e.g. in tests)
