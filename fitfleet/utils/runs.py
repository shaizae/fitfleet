"""BaseML's training runs: train_test_split, k_folds (with leave_one_out and leave_one_group_out)
and time_series_split, plus saving each configuration while the run trains."""
from __future__ import annotations

import datetime as dt
from dataclasses import replace
from functools import wraps
from itertools import count
from pathlib import Path

import numpy as np
import pandas as pd

from fitfleet.tracking import execution, stage
from fitfleet.train_data import KFoldsTrainData, SaveSettings, TrainData
from fitfleet.utils import ValidationType, cleanup_shared_memory
from fitfleet.workers import train_k_folds_mc, train_test_split_mc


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


def _once(cache: dict, rows: np.ndarray, make):
    """make() for a set of rows, once: optuna trains every batch's rung on the same rows array, and
    its folds go to shared memory only the first time. The cache holds the array, so its id stays unique."""
    if id(rows) not in cache:
        cache[id(rows)] = (rows, make())
    return cache[id(rows)][1]


class RunsMixin:
    """The run methods of BaseML (it provides the data, the pool and the search they use)."""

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
        mark_saved = self._saver(save, "train_test_split")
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
                td.train_index, td.test_index = train, test_index
                tasks.append(td)
            mark_saved(tasks, rows)
            return self._evaluate_batch(train_test_split_mc, tasks, desc)

        return self._finish_run(self._execute(evaluate, np.sort(train_index), n_splits=5))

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
        if leave_one_out and self._search.subsamples and self._feature_search is None:
            raise ValueError(f"{self._subsampling_search()} needs k_folds or train_test_split, not leave-one-out")
        self._start_run()
        mark_saved = self._saver(save, "leave_one_out" if leave_one_out else "k_folds")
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
        round_cache = {}

        def evaluate(candidates, rows, desc):
            round_folds, round_order = folds, order
            if rows is not None:  # halving round: fold ids for these rows only, -1 = row not used
                def share():
                    ids = np.full(folds.shape, -1, dtype=np.int64)
                    ids[..., rows] = self._repeated_fold_ids(n_splits, shuffle, seeds, y.array[rows],
                                                             None if groups is None else groups[rows])
                    return self._share_folds(ids, f"folds{next(round_number)}")
                round_folds, round_order = _once(round_cache, rows, share)
            tasks = [KFoldsTrainData.set_from_train_data(self._task(c, i, X, y, preprocessing),
                                                         number_of_folds=n_splits, shuffle=shuffle,
                                                         random_state=seed, folds=round_folds,
                                                         validation=validation, repeats=repeats,
                                                         fold_order=round_order)
                     for i, c in enumerate(candidates)]
            mark_saved(tasks, rows)
            pieces = self._fold_pieces(len(tasks), n_splits, repeats)
            if pieces > 1 and all(td.save is None for td in tasks):
                # each configuration's folds over several tasks, so they train in parallel; a saving task
                # keeps every fold, because its model and report need all of them
                ranges = [(int(r[0]), int(r[-1]) + 1) for r in np.array_split(np.arange(n_splits * repeats), pieces)]
                tasks = [replace(td, fold_range=r) for td in tasks for r in ranges]
                return self._join_parts(self._evaluate_batch(train_k_folds_mc, tasks, desc), pieces, repeats)
            return self._evaluate_batch(train_k_folds_mc, tasks, desc)

        return self._finish_run(self._execute(evaluate, np.arange(len(y.array)), n_splits))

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

    def _subsampling_search(self) -> str:
        """The search that trains on a share of the rows first, named for an error message."""
        return "halving search" if self._search.strategy == "halving" else "optuna search with a pruner"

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

    def _saver(self, save: SaveSettings | None, validation: str):
        """Set up saving for a run (see _save_settings). Returns mark(tasks, rows), which gives each
        task its save settings and a numbered folder name; it marks nothing for a halving round on
        part of the rows (`rows` not None): only the last round, on every row, is saved."""
        settings = self._save_settings(save, validation)
        number = count(1)

        def mark(tasks: list[TrainData], rows) -> None:
            if settings is None or rows is not None:
                return
            for td in tasks:
                td.save = settings
                td.save_name = f"{next(number):04d}_{td.name}"
        return mark

    def _finish_run(self, results: list) -> list:
        """Keep a run's results and arm the end sound."""
        self._results = results
        self._training_finished()
        return results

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
        if test_size is not None and self._search.subsamples and self._feature_search is None:
            raise ValueError(f"{self._subsampling_search()} trains on fewer rows at first: leave test_size at None")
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
        if (self._search.subsamples and self._feature_search is None and groups is None
                and min_rows is not None and min_rows < min_steps):
            raise ValueError(f"{self._subsampling_search()} min_rows={min_rows} is too few for {n_splits} time "
                             f"series splits with gap={gap}: use min_rows >= {min_steps}")
        self._start_run()
        mark_saved = self._saver(save, "time_series_split")
        self._holdout = None
        if n_holdout:
            self._holdout = (np.flatnonzero(steps < first_holdout - gap), np.flatnonzero(steps >= first_holdout))
        X, y = self._share_data()
        preprocessing = self.features.preprocessing
        round_number = count(1)
        round_cache = {}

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
                round_folds, round_order, round_splits = _once(
                    round_cache, rows, lambda: share_folds(np.sort(rows), f"folds{next(round_number)}"))
            tasks = [KFoldsTrainData.set_from_train_data(self._task(c, i, X, y, preprocessing),
                                                         number_of_folds=n_splits, shuffle=False,
                                                         random_state=None, folds=round_folds,
                                                         validation=ValidationType.time_series_split,
                                                         time_splits=round_splits, fold_order=round_order)
                     for i, c in enumerate(candidates)]
            mark_saved(tasks, rows)
            return self._evaluate_batch(train_k_folds_mc, tasks, desc)

        return self._finish_run(self._execute(evaluate, cv_rows, n_splits, min_steps))
