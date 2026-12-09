"""How BaseML splits rows: train / test splits, fold ids for k-fold (also grouped and repeated) and
time-ordered splits, with the checks that go with them."""
from __future__ import annotations

import warnings
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, TimeSeriesSplit, train_test_split as sk_train_test_split


class SplittingMixin(ABC):
    """The row-splitting helpers of BaseML."""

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
