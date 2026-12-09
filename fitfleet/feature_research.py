"""Understand the features before (or after) training: quality, signal, redundancy and importance.

Stand-alone: give it a feature table and a target, it does not need a Classification / Regression run.

    research = FeatureResearch(X, y)            # task is guessed from y, or task="classification"
    research.missing_report()
    research.mutual_information()
    research.high_correlation_pairs(0.9)
    research.permutation_importance()
    research.random_probe()
    print(research.report())
    X = X.drop(columns=research.recommend().index)
    research.save_report("reports")             # everything above in one PDF, with charts
    research.save_report("reports", ReportFormat.html)  # ... or as one HTML file (.dual: both)
"""
from __future__ import annotations

import datetime
import io
import logging
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import f_classif, f_regression, mutual_info_classif, mutual_info_regression
from sklearn.inspection import permutation_importance as sk_permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from tqdm import tqdm

from fitfleet.features import Features
from fitfleet.schema import to_pandas, to_seconds
from fitfleet.target import Target
from fitfleet.tracking import current_tracker, tracked
from fitfleet.utils import ReportFormat

CLASSIFICATION = "classification"
REGRESSION = "regression"
TASKS = ("auto", CLASSIFICATION, REGRESSION)

# An integer target with at most this many distinct values is treated as classes when task="auto".
MAX_CLASSES_AUTO = 20

# Chart colors (light, print-friendly): one hue for magnitude, blue <-> gray <-> red for correlation.
BAR_COLOR = "#2a78d6"
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#e4e3df"
CORRELATION_CMAP = LinearSegmentedColormap.from_list("correlation", ["#e34948", "#f0efec", "#2a78d6"])
# The heatmap writes the value in each cell up to this many features (beyond that the cells get too small).
MAX_ANNOTATED_FEATURES = 15


class FeatureResearch:
    """Per-feature diagnostics for one feature table and its target.

    X             DataFrame (or 2-D array; columns are then named x0, x1, ...)
    y             target, one value per row (no missing values)
    task          "classification", "regression" or "auto" (strings / bools / categories / integers with
                  at most 20 distinct values are classes, anything else is regression)
    cv            folds for every cross-validated method (stratified for classification when possible)
    random_state  seed for the folds, the default models, mutual information and the noise probes
    model         the estimator the importance methods and the report train (default: a random forest);
                  a method's own `model` argument still wins

    The data is kept the same way a Classification / Regression run keeps it: the features in a
    `Features` object (`research.features`) and the target in a `Target` object (`research.targets`,
    label-encoded for classification; `targets.classes` maps codes back to labels). Every method reads
    `features.data`, so a step applied there (e.g. `research.features.standard_scaler()`) is seen by
    the methods that follow.

    Statistical methods use the numeric columns only (bools count as numeric) and fill their missing
    values with the column median; `skipped` lists the columns they leave out. The data-quality methods
    (missing_report, constant_features, cardinality) look at every column.

    save_report() reads its thresholds from the instance; change them there, e.g.
    `research.correlation_threshold = 0.8`.
    """

    correlation_threshold = 0.9  # report: |correlation| at which a pair counts as redundant
    missing_threshold = 0.5      # report: share of missing values at which a column is dropped
    leakage_threshold = 0.98     # report: single-feature score at which a column may be a leak

    def __init__(self, X: pd.DataFrame | np.ndarray, y, task: str = "auto", cv: int = 5,
                 random_state: int | None = 42, model: BaseEstimator | None = None) -> None:
        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}, got {task!r}")
        if cv < 2:
            raise ValueError("cv must be at least 2")
        X, y = to_pandas(X), to_pandas(y)  # polars input
        if not isinstance(X, pd.DataFrame):
            X = np.asarray(X)
            if X.ndim != 2:
                raise ValueError("X must be 2-D")
            X = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
        y = pd.Series(np.asarray(y).ravel() if not isinstance(y, pd.Series) else y.to_numpy())
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)} values")
        if y.isna().any():
            raise ValueError("y has missing values: drop those rows first")
        if X.shape[1] == 0:
            raise ValueError("X has no columns")

        self.task = self._guess_task(y) if task == "auto" else task
        self.cv = cv
        self.random_state = random_state
        self.model = model

        X = X.reset_index(drop=True)
        X.columns = [str(c) for c in X.columns]
        # Features stores one numpy array, so mixed column types become `object`: keep each column's
        # dtype to rebuild the table with the right types (numeric / text / bool decide what runs).
        self._dtypes = X.dtypes.to_dict()
        self.features = Features()
        self.features.load_new_data(X)

        self.targets = Target(encode=self.is_classification)
        self.targets.load_new_data(y.to_numpy(copy=True))
        self._cache: dict = {}
        self._cache_key: tuple | None = None

    # ------------------------------------------------------------------ cache
    def _cached(self, name: str, compute):
        """compute() once per state of the data: every step on `features` (a scaler, new data)
        replaces `features.data`, which empties the cache. Callers must not modify the value."""
        key = (id(self.features.data), id(self.targets.data), self.random_state, self.task)
        if key != self._cache_key:
            # keep the arrays themselves too, so their ids can't be reused while the key is live
            self._cache = {"_arrays": (self.features.data, self.targets.data)}
            self._cache_key = key
        if name not in self._cache:
            self._cache[name] = compute()
        return self._cache[name]

    # ------------------------------------------------------------------ data
    @property
    def X(self) -> pd.DataFrame:
        """The current `features.data` as a DataFrame with the original column names and types.
        After a step that changes the number of columns (polynomial_features) the columns are
        named x0, x1, ... and keep the types numpy gives them. A copy: change it freely."""
        return self._frame.copy()

    @property
    def _frame(self) -> pd.DataFrame:
        """X, built once per state of the data (shared: never modify it)."""
        return self._cached("frame", self._build_frame)

    def _build_frame(self) -> pd.DataFrame:
        data = self.features.data
        columns = list(self.features.columns)
        if data.shape[1] != len(columns):
            return pd.DataFrame(data, columns=[f"x{i}" for i in range(data.shape[1])]).infer_objects()
        frame = pd.DataFrame(data, columns=columns)
        if self.features.preprocessing:  # scalers return floats: the original types no longer apply
            return frame.infer_objects()
        return frame.astype(self._dtypes)

    @property
    def y(self) -> pd.Series:
        """`targets.data` as a Series: class codes 0..k-1 (classification) or floats (regression)."""
        return pd.Series(self.targets.data, name="target")

    @property
    def _numeric(self) -> pd.DataFrame:
        """Numeric columns as floats, missing values filled with the column median
        (a column with no values at all is filled with 0)."""
        return self._cached("numeric", self._build_numeric)

    def _build_numeric(self) -> pd.DataFrame:
        numeric = self._frame.select_dtypes(include=["number", "bool"]).astype(float)
        return numeric.fillna(numeric.median()).fillna(0.0)

    @property
    def _model_frame(self) -> pd.DataFrame:
        """What the model-based methods (mutual information, single-feature scores, importances,
        probes) use: the numeric columns as in `_numeric`, plus every other column as a number -
        categories / text as integer codes (missing = -1) and dates as days since 1970 (missing =
        median). Tree models (the default) read codes fine; mutual information is told which
        columns are codes."""
        return self._cached("model_frame", self._build_model_frame)

    def _build_model_frame(self) -> pd.DataFrame:
        X = self._frame
        numeric = self._numeric
        out = {}
        for c in X.columns:
            if c in numeric.columns:
                out[c] = numeric[c]
                continue
            s = X[c]
            if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_timedelta64_dtype(s):
                days = pd.Series(to_seconds(s, c) / 86400, index=X.index)
                out[c] = days.fillna(days.median()).fillna(0.0)
            else:
                codes, _ = pd.factorize(s.astype(object), sort=False)
                out[c] = pd.Series(codes.astype(float), index=X.index)
        return pd.DataFrame(out, index=X.index)

    @property
    def code_features(self) -> list[str]:
        """Columns the model-based methods see as integer codes (categories / text)."""
        return list(self._cached("code_features", self._build_code_features))

    def _build_code_features(self) -> list[str]:
        X = self._frame
        numeric = set(self._numeric.columns)
        return [c for c in X.columns if c not in numeric and not (
            pd.api.types.is_datetime64_any_dtype(X[c]) or pd.api.types.is_timedelta64_dtype(X[c]))]

    def _require_model_frame(self) -> pd.DataFrame:
        frame = self._model_frame
        if frame.shape[1] == 0:
            raise ValueError("X has no columns to analyse")
        return frame

    def _mutual_info(self, X: pd.DataFrame) -> np.ndarray:
        codes = set(self.code_features)
        mask = np.array([c in codes for c in X.columns], dtype=bool)
        fn = mutual_info_classif if self.is_classification else mutual_info_regression
        return fn(X, self.y, discrete_features=mask, random_state=self.random_state)

    @property
    def skipped(self) -> list[str]:
        """Columns the statistical methods leave out (not numeric)."""
        numeric = set(self.numeric_features)
        return [c for c in self._frame.columns if c not in numeric]

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _guess_task(y: pd.Series) -> str:
        if (y.dtype == object or isinstance(y.dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(y)
                or pd.api.types.is_string_dtype(y)):
            return CLASSIFICATION
        if pd.api.types.is_integer_dtype(y) and y.nunique() <= MAX_CLASSES_AUTO:
            return CLASSIFICATION
        if pd.api.types.is_float_dtype(y) and (y == y.round()).all() and y.nunique() <= MAX_CLASSES_AUTO:
            return CLASSIFICATION
        return REGRESSION

    @property
    def is_classification(self) -> bool:
        return self.task == CLASSIFICATION

    @property
    def numeric_features(self) -> list[str]:
        """The numeric columns the statistical methods use."""
        return list(self._frame.select_dtypes(include=["number", "bool"]).columns)

    def _require_numeric(self) -> pd.DataFrame:
        numeric = self._numeric
        if numeric.shape[1] == 0:
            raise ValueError("X has no numeric columns: encode the categorical ones first")
        return numeric

    def _splitter(self):
        if self.is_classification and self.y.value_counts().min() >= self.cv:
            return StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state)
        return KFold(self.cv, shuffle=True, random_state=self.random_state)

    def _default_model(self) -> BaseEstimator:
        """A fresh copy of the instance's `model`, or a random forest."""
        if self.model is not None:
            return clone(self.model)
        cls = RandomForestClassifier if self.is_classification else RandomForestRegressor
        return cls(n_estimators=100, random_state=self.random_state, n_jobs=-1)

    def _default_scoring(self) -> str:
        return "accuracy" if self.is_classification else "r2"

    def _cv_permutation(self, X: pd.DataFrame, model: BaseEstimator | None, n_repeats: int,
                        scoring: str | None) -> pd.DataFrame:
        """Permutation importance on the held-out part of every fold, averaged over the folds."""
        model = model if model is not None else self._default_model()
        scoring = scoring or self._default_scoring()
        y = self.y
        per_fold = []
        splitter = self._splitter()
        for train, test in tqdm(splitter.split(X, y), total=splitter.get_n_splits(X, y),
                                desc="permutation importance (folds)"):
            fitted = clone(model).fit(X.iloc[train], y.iloc[train])
            result = sk_permutation_importance(fitted, X.iloc[test], y.iloc[test], scoring=scoring,
                                               n_repeats=n_repeats, random_state=self.random_state)
            per_fold.append(result.importances_mean)
        per_fold = np.array(per_fold)
        return pd.DataFrame({"importance": per_fold.mean(axis=0), "std_across_folds": per_fold.std(axis=0)},
                            index=X.columns).sort_values("importance", ascending=False)

    # ------------------------------------------------------------- data quality
    def missing_report(self) -> pd.DataFrame:
        """Missing values per column, most missing first."""
        return self._cached("missing_report", self._build_missing_report).copy()

    def _build_missing_report(self) -> pd.DataFrame:
        X = self._frame
        count = X.isna().sum()
        return pd.DataFrame({"missing": count, "missing_pct": count / len(X) * 100}).sort_values(
            "missing", ascending=False)

    def constant_features(self, min_share: float = 1.0) -> pd.DataFrame:
        """Columns whose most common value covers at least `min_share` of the rows
        (1.0 = constant, 0.99 = quasi-constant). Missing values count as a value."""
        if not 0 < min_share <= 1:
            raise ValueError("min_share must be in (0, 1]")
        X = self._frame
        rows = {}
        for col in X.columns:
            counts = X[col].value_counts(dropna=False)
            share = counts.iloc[0] / len(X)
            if share >= min_share:
                rows[col] = {"top_value": counts.index[0], "top_share": share}
        return pd.DataFrame(rows, index=["top_value", "top_share"]).T.astype({"top_share": float})

    def cardinality(self, id_ratio: float = 0.95) -> pd.DataFrame:
        """Distinct values per column. `id_like` flags non-float columns where almost every row is
        unique (customer ids, row numbers, timestamps): they rarely generalize."""
        return self._cached(("cardinality", id_ratio), lambda: self._build_cardinality(id_ratio)).copy()

    def _build_cardinality(self, id_ratio: float) -> pd.DataFrame:
        X = self._frame
        n_unique = X.nunique(dropna=True)
        ratio = n_unique / len(X)
        id_like = [(ratio[c] >= id_ratio) and not pd.api.types.is_float_dtype(X[c]) for c in X.columns]
        return pd.DataFrame({"dtype": X.dtypes.astype(str), "n_unique": n_unique, "unique_ratio": ratio,
                             "id_like": id_like}).sort_values("n_unique", ascending=False)

    def distribution_summary(self) -> pd.DataFrame:
        """Skew, kurtosis and share of IQR outliers (outside Q1 - 1.5 IQR .. Q3 + 1.5 IQR) per numeric column.
        |skew| > 1 usually means a log / power transform is worth trying."""
        X = self._frame.select_dtypes(include=["number", "bool"]).astype(float)
        q1, q3 = X.quantile(0.25), X.quantile(0.75)
        iqr = q3 - q1
        outliers = ((X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)).sum()
        return pd.DataFrame({"mean": X.mean(), "min": X.min(), "max": X.max(), "median": X.median(),
                             "std": X.std(), "skew": X.skew(), "kurtosis": X.kurt(),
                             "outlier_pct": outliers / X.notna().sum().replace(0, np.nan) * 100})

    # ------------------------------------------------- feature vs target (univariate)
    def univariate_scores(self) -> pd.DataFrame:
        """ANOVA F-test (classification) or F-test + Pearson / Spearman correlation (regression)
        of each feature against the target, strongest first. Linear relations only."""
        X = self._require_numeric()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # constant columns give a divide-by-zero warning and NaN
            y = self.y
            f, p = (f_classif if self.is_classification else f_regression)(X, y)
        table = pd.DataFrame({"f_score": f, "p_value": p}, index=X.columns)
        if not self.is_classification:
            table["pearson"] = X.corrwith(y)
            table["spearman"] = X.corrwith(y, method="spearman")
        return table.sort_values("f_score", ascending=False)

    def mutual_information(self) -> pd.Series:
        """Mutual information between each feature and the target, highest first.
        0 = independent; also catches non-linear relations the F-test misses. Categorical / text
        columns are included (as categories), dates as days since 1970."""
        return self._cached("mutual_information", self._build_mutual_information).copy()

    def _build_mutual_information(self) -> pd.Series:
        X = self._require_model_frame()
        mi = self._mutual_info(X)
        return pd.Series(mi, index=X.columns, name="mutual_information").sort_values(ascending=False)

    @tracked("Single-feature scores", operation="cross-validate a model on each feature alone")
    def single_feature_score(self, model: BaseEstimator | None = None, scoring: str | None = None) -> pd.DataFrame:
        """Cross-validated score of a model trained on one feature at a time, best first.
        Default model: a depth-4 decision tree; default scoring: accuracy / r2. Categorical / text
        columns are scored as integer codes (fine for trees; a linear `model` would misread them)."""
        X = self._require_model_frame()
        if model is None:
            cls = DecisionTreeClassifier if self.is_classification else DecisionTreeRegressor
            model = cls(max_depth=4, random_state=self.random_state)
        scoring = scoring or self._default_scoring()
        splitter = self._splitter()
        y = self.y
        rows = {}
        for col in tqdm(X.columns, desc="single-feature score (columns)"):
            scores = cross_val_score(clone(model), X[[col]], y, cv=splitter, scoring=scoring)
            rows[col] = {"score": scores.mean(), "std": scores.std()}
        return pd.DataFrame(rows).T.sort_values("score", ascending=False)

    # ------------------------------------------------------------- redundancy
    def correlation_matrix(self, method: str = "spearman") -> pd.DataFrame:
        """Feature-to-feature correlation ("pearson", "spearman" or "kendall"), on the raw values
        (missing values are skipped pairwise, not filled)."""
        return self._cached(("correlation", method), lambda: self._frame.select_dtypes(
            include=["number", "bool"]).astype(float).corr(method=method)).copy()

    def high_correlation_pairs(self, threshold: float = 0.9, method: str = "spearman") -> pd.DataFrame:
        """Pairs with |correlation| >= threshold, strongest first. `drop` names the member with the
        lower mutual information with the target, so dropping every `drop` keeps the most informative
        feature of each correlated group."""
        corr = self.correlation_matrix(method)
        mi = self.mutual_information()
        cols = corr.columns
        values = corr.to_numpy()
        i, j = np.triu_indices(len(cols), k=1)  # every pair once, in the order a double loop gives
        pair = values[i, j]
        keep = ~np.isnan(pair) & (np.abs(pair) >= threshold)
        a, b = cols[i[keep]], cols[j[keep]]
        mi_a, mi_b = mi.reindex(a).to_numpy(), mi.reindex(b).to_numpy()
        table = pd.DataFrame({"feature_a": a, "feature_b": b, "correlation": pair[keep],
                              "drop": np.where(mi_a >= mi_b, b, a)},
                             columns=["feature_a", "feature_b", "correlation", "drop"])
        return table.reindex(table["correlation"].abs().sort_values(ascending=False).index).reset_index(drop=True)

    def vif(self) -> pd.Series:
        """Variance inflation factor: 1 / (1 - R²) of each feature regressed on all the others, highest first.
        Above 5-10 means strong multicollinearity (matters for linear models, much less for trees)."""
        X = self._require_numeric()
        if X.shape[1] < 2:
            raise ValueError("vif needs at least two numeric features")
        # The diagonal of the inverse correlation matrix is exactly 1 / (1 - R²) of each column
        # regressed (with an intercept) on the others: one matrix inversion instead of one fit per
        # column. A constant column (NaN correlation) or a (nearly) exact linear dependency would
        # make the inverse meaningless: those tables go through the regressions below.
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.corrcoef(X.to_numpy(dtype=float), rowvar=False)
        if np.isfinite(corr).all() and np.linalg.cond(corr) < 1e10:
            values = np.diag(np.linalg.inv(corr))
            return pd.Series(values, index=X.columns, name="vif").sort_values(ascending=False)
        values = {}
        for col in tqdm(X.columns, desc="VIF (columns)"):
            others = X.drop(columns=col)
            r2 = LinearRegression().fit(others, X[col]).score(others, X[col])
            values[col] = np.inf if r2 >= 1 - 1e-12 else 1 / (1 - r2)
        return pd.Series(values, name="vif").sort_values(ascending=False)

    # -------------------------------------------------------- model importance
    @tracked("Model importance", operation="fit a model and read its feature importances")
    def model_importance(self, model: BaseEstimator | None = None) -> pd.Series:
        """`feature_importances_` (trees) or |coef_| (linear models, averaged over classes) of the model
        fitted on all rows. Fast, but biased (trees favour high-cardinality features, coefficients
        depend on scale); prefer permutation_importance. Categorical / text columns are codes."""
        X = self._require_model_frame()
        fitted = clone(model if model is not None else self._default_model()).fit(X, self.y)
        if hasattr(fitted, "feature_importances_"):
            values = fitted.feature_importances_
        elif hasattr(fitted, "coef_"):
            coef = np.abs(np.asarray(fitted.coef_))
            values = coef.mean(axis=0) if coef.ndim == 2 else coef
        else:
            raise ValueError(f"{type(fitted).__name__} has neither feature_importances_ nor coef_: "
                             "use permutation_importance")
        return pd.Series(values, index=X.columns, name="importance").sort_values(ascending=False)

    @tracked("Permutation importance", operation="cross-validated permutation importance")
    def permutation_importance(self, model: BaseEstimator | None = None, n_repeats: int = 5,
                               scoring: str | None = None) -> pd.DataFrame:
        """Score drop when a feature is shuffled, measured on held-out folds (any model works).
        `importance` near or below 0 = the model does not need the feature.
        `std_across_folds` large next to `importance` = the ranking is not stable."""
        return self._cv_permutation(self._require_model_frame(), model, n_repeats, scoring)

    # ---------------------------------------------------------- sanity checks
    @tracked("Random probe importance", operation="compare importances with random noise columns")
    def random_probe(self, model: BaseEstimator | None = None, n_probes: int = 5, n_repeats: int = 5,
                     scoring: str | None = None) -> pd.DataFrame:
        """Add `n_probes` pure-noise columns and compare each feature with the best of them, twice:

        beats_noise     permutation importance above the best noise column's
        mi_beats_noise  mutual information with the target above the best noise column's

        Permutation importance alone under-rates correlated features: when several features carry the
        same information, shuffling one costs the model nothing (the others stand in), so each looks
        useless. Mutual information looks at one feature at a time and does not have that blind spot.
        A feature that beats neither (`is_noise`) is probably useless; one that only fails
        `beats_noise` is more likely redundant - see high_correlation_pairs()."""
        if n_probes < 1:
            raise ValueError("n_probes must be at least 1")
        X = self._require_model_frame().copy()
        rng = np.random.default_rng(self.random_state)
        probes = [f"__probe_{i}" for i in range(n_probes)]
        for name in probes:
            X[name] = rng.standard_normal(len(X))
        table = self._cv_permutation(X, model, n_repeats, scoring)
        table["mutual_information"] = pd.Series(self._mutual_info(X), index=X.columns)
        noise_level = table.loc[probes, "importance"].max()
        mi_noise_level = table.loc[probes, "mutual_information"].max()
        table = table.drop(index=probes)
        table["noise_level"] = noise_level
        table["mi_noise_level"] = mi_noise_level
        table["beats_noise"] = table["importance"] > noise_level
        table["mi_beats_noise"] = table["mutual_information"] > mi_noise_level
        table["is_noise"] = ~table["beats_noise"] & ~table["mi_beats_noise"]
        return table

    @tracked("Leakage check", operation="look for features that predict the target too well")
    def leakage_check(self, threshold: float = 0.98, model: BaseEstimator | None = None,
                      scoring: str | None = None) -> pd.DataFrame:
        """Features that alone reach a cross-validated score >= threshold. That is rarely real signal:
        check that they are not the target in disguise or only known after the outcome."""
        scores = self.single_feature_score(model, scoring)
        return scores[scores["score"] >= threshold]

    # ------------------------------------------------------------- reporting
    @tracked("Feature report", operation="rank every feature by every diagnostic")
    def report(self, model: BaseEstimator | None = None, importance: bool = True) -> pd.DataFrame:
        """One row per numeric feature: missing %, distinct values, F-score, mutual information,
        highest |correlation| with another feature, permutation importance (when `importance`),
        a rank per score and their mean (`mean_rank`, 1 = best). Sorted by `mean_rank`."""
        X = self._require_numeric()
        cols = X.columns
        table = pd.DataFrame(index=cols)
        table["missing_pct"] = self.missing_report().loc[cols, "missing_pct"]
        table["n_unique"] = self._frame[cols].nunique()
        table["f_score"] = self.univariate_scores()["f_score"]
        table["mutual_information"] = self.mutual_information()
        if len(cols) > 1:
            corr = self.correlation_matrix().abs()
            corr = corr.mask(np.eye(len(corr), dtype=bool))  # ignore each feature's correlation with itself
            table["max_abs_corr"] = corr.max()
        ranked = ["f_score", "mutual_information"]
        if importance:
            table["permutation_importance"] = self.permutation_importance(model)["importance"]
            ranked.append("permutation_importance")
        for col in ranked:
            table[f"rank_{col}"] = table[col].rank(ascending=False, na_option="bottom")
        table["mean_rank"] = table[[f"rank_{c}" for c in ranked]].mean(axis=1)
        return table.sort_values("mean_rank")

    @tracked("Feature recommendations", operation="list features to drop and why")
    def recommend(self, missing_threshold: float = 0.5, correlation_threshold: float = 0.95,
                  probe: bool = False, model: BaseEstimator | None = None) -> pd.DataFrame:
        """Columns worth dropping, with the reason(s). Index = column name, so
        `X.drop(columns=research.recommend().index)` applies it.

        constant      one value in every row
        id_like       almost every row unique (non-float)
        missing       more than `missing_threshold` (share of rows) missing
        redundant     |correlation| >= correlation_threshold with a more informative feature
        noise         beats random noise columns on neither permutation importance nor mutual
                      information (only with probe=True; trains models; see random_probe)

        Leakage is not a drop reason: run leakage_check() and decide yourself.
        """
        probed = self.random_probe(model) if probe else None
        return self._recommend(missing_threshold, correlation_threshold, probed)

    def _recommend(self, missing_threshold: float, correlation_threshold: float,
                   probed: pd.DataFrame | None) -> pd.DataFrame:
        """recommend() with the random_probe() table already computed (None = no noise check)."""
        reasons: dict[str, list[str]] = {}

        def add(cols, reason):
            for c in cols:
                reasons.setdefault(c, []).append(reason)

        add(self.constant_features(1.0).index, "constant")
        card = self.cardinality()
        add(card.index[card["id_like"]], "id_like")
        missing = self.missing_report()
        add(missing.index[missing["missing_pct"] > missing_threshold * 100], "missing")
        if len(self.numeric_features) > 1:
            add(self.high_correlation_pairs(correlation_threshold)["drop"].unique(), "redundant")
        if probed is not None:
            add(probed.index[probed["is_noise"]], "noise")
        return pd.DataFrame({"reasons": [", ".join(r) for r in reasons.values()]},
                            index=pd.Index(list(reasons), name="feature"))

    # ------------------------------------------------------------- charts
    def plot_importance(self, importance: pd.DataFrame | None = None, top: int = 25,
                        model: BaseEstimator | None = None) -> plt.Figure:
        """Horizontal bars of permutation importance, most important on top (at most `top` features), with
        the spread across folds. `importance`: a permutation_importance() or random_probe() table (computed
        with `model` when None); a random_probe() table also draws the best noise column as a dashed line."""
        table = importance if importance is not None else self.permutation_importance(model)
        table = table.sort_values("importance", ascending=False).head(top).iloc[::-1]  # barh draws bottom-up
        fig, ax = plt.subplots(figsize=(8, 0.32 * len(table) + 1.4))
        ax.barh(table.index, table["importance"], height=0.6, color=BAR_COLOR, zorder=2)
        ax.errorbar(table["importance"], table.index, xerr=table["std_across_folds"], fmt="none",
                    ecolor=INK_MUTED, elinewidth=1, capsize=2, zorder=3)
        ax.axvline(0, color=INK_MUTED, linewidth=1, zorder=1)
        if "noise_level" in table:
            level = table["noise_level"].iloc[0]
            ax.axvline(level, color=INK_MUTED, linewidth=1.2, linestyle="--", zorder=4)
            ax.annotate("best noise column", (level, 1), xycoords=("data", "axes fraction"), xytext=(4, -10),
                        textcoords="offset points", fontsize=8, color=INK_MUTED)
        scoring = self._default_scoring()
        ax.set_title(f"Permutation importance (drop in {scoring} when the feature is shuffled)",
                     loc="left", fontsize=10, color=INK)
        ax.set_xlabel(f"{scoring} drop (mean over {self.cv} folds, bar = spread across folds)",
                      fontsize=8, color=INK_MUTED)
        self._style_axes(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
        fig.tight_layout()
        return fig

    def plot_correlation(self, method: str = "spearman") -> plt.Figure:
        """Heatmap of the feature-to-feature correlation (blue = positive, red = negative, gray = none)."""
        corr = self.correlation_matrix(method)
        n = len(corr)
        size = min(max(0.45 * n + 2, 4), 11)
        fig, ax = plt.subplots(figsize=(size + 1, size))
        image = ax.imshow(corr.values, cmap=CORRELATION_CMAP, vmin=-1, vmax=1)
        ax.set_xticks(range(n), corr.columns, rotation=90, fontsize=7, color=INK)
        ax.set_yticks(range(n), corr.columns, fontsize=7, color=INK)
        if n <= MAX_ANNOTATED_FEATURES:
            for i in range(n):
                for j in range(n):
                    value = corr.iat[i, j]
                    if pd.notna(value):
                        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6,
                                color="white" if abs(value) > 0.6 else INK)
        bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        bar.set_label(f"{method} correlation", fontsize=8, color=INK_MUTED)
        bar.ax.tick_params(labelsize=7, colors=INK_MUTED)
        bar.outline.set_visible(False)
        ax.set_title(f"Feature correlation ({method})", loc="left", fontsize=10, color=INK)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
        fig.tight_layout()
        return fig

    @staticmethod
    def _style_axes(ax) -> None:
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(INK_MUTED)
        ax.tick_params(axis="y", length=0, labelsize=8, labelcolor=INK)
        ax.tick_params(axis="x", labelsize=7, colors=INK_MUTED)

    # ------------------------------------------------------------- PDF / HTML report
    def overview_lines(self) -> list[str]:
        """Task, data size, preprocessing and target summary, one line each."""
        rows, columns = self.features.data.shape
        skipped = self.skipped
        steps = [type(step).__name__ for step in self.features.preprocessing]
        lines = [f"Task:           {self.task}",
                 f"Rows:           {rows}",
                 f"Columns:        {columns} ({len(self.numeric_features)} numeric)",
                 f"Skipped:        {', '.join(skipped) if skipped else 'none'} (not numeric)",
                 f"Preprocessing:  {', '.join(steps) if steps else 'none'}",
                 f"Validation:     {self.cv}-fold cross-validation, random_state={self.random_state}"]
        y = self.y
        if self.is_classification:
            labels = self.targets.classes
            counts = y.value_counts().sort_index()
            parts = [f"{labels[code] if labels is not None else code}: {n} ({n / len(y):.0%})"
                     for code, n in counts.items()]
            lines.append(f"Target classes: {', '.join(parts)}")
        else:
            lines.append(f"Target:         mean {y.mean():.4g}, std {y.std():.4g}, "
                         f"min {y.min():.4g}, max {y.max():.4g}")
        return lines

    @tracked("Feature research report", operation="write the feature research report")
    def save_report(self, folder: str | Path, report_format: ReportFormat | str = ReportFormat.pdf) -> list[Path]:
        """Write feature_research_<date>.<pdf|html> into `folder` and return the paths, PDF first.

        report_format: ReportFormat.pdf (default), ReportFormat.html - the same report as one
        self-contained HTML file with the charts embedded - or ReportFormat.dual for both files; the
        scores and charts are computed once.
        Pages: overview and recommendations (columns to drop, possible leakage); the feature ranking table;
        the importance chart; data quality (missing, constant, id-like, distributions); correlation (pairs
        >= correlation_threshold, VIF, heatmap). Importances are compared with random noise columns
        (random_probe: the `noise` drop reason and the noise line on the chart), training the instance's
        `model` once per fold. The thresholds are the instance's correlation_threshold,
        missing_threshold and leakage_threshold."""
        from fitfleet.utils.files import write_atomic
        report_format = ReportFormat.parse(report_format)
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        created = datetime.datetime.now()
        stem = folder / f"feature_research_{created:%Y-%m-%d_%H-%M-%S}"
        items = self._report_content(created)
        paths = []
        for fmt in report_format.files:
            path = stem.with_name(f"{stem.name}.{fmt}")
            if fmt == "pdf":
                SimpleDocTemplate(str(path), pagesize=landscape(A4),
                                  title="Feature Research Report").build(_pdf_elements(items))
            else:
                write_atomic(path, _html_page(items, created))
            paths.append(path)
        return paths

    def _combined_ranking(self, importance: pd.DataFrame) -> pd.DataFrame:
        """report() with the permutation importance of random_probe() added, ranked by mean_rank: the
        average rank of f_score, mutual_information and permutation_importance (1 = best)."""
        ranking = self.report(importance=False)
        ranking.insert(ranking.columns.get_loc("rank_f_score"), "permutation_importance",
                       importance["importance"])
        ranking["rank_permutation_importance"] = ranking["permutation_importance"].rank(ascending=False,
                                                                                        na_option="bottom")
        rank_cols = [c for c in ranking.columns if c.startswith("rank_")]
        ranking["mean_rank"] = ranking[rank_cols].mean(axis=1)
        return ranking.drop(columns=rank_cols).sort_values("mean_rank")

    def _report_content(self, created: datetime.datetime) -> list[tuple[str, object]]:
        """The report as (kind, payload) items, rendered by _pdf_elements() and _html_page():
        title, p (paragraph), pre (code line), small (small code block), h2, h3, space (points),
        page (page break) and chart ((png bytes, width pt, height pt, name))."""
        numeric = self._require_numeric()
        correlation_threshold = self.correlation_threshold
        missing_threshold, leakage_threshold = self.missing_threshold, self.leakage_threshold

        importance = self.random_probe()
        ranking = self._combined_ranking(importance)
        recommended = self._recommend(missing_threshold, correlation_threshold, importance)
        leaks = self.leakage_check(leakage_threshold)
        table, chart = _table_item, _chart_item

        quality = self.missing_report()
        quality = quality[quality["missing"] > 0]
        card = self.cardinality()
        several = numeric.shape[1] > 1

        items = [("title", "Feature Research Report"), ("p", f"Created {created:%Y-%m-%d %H:%M}"), ("space", 8)]
        items += [("pre", line) for line in self.overview_lines()]
        items += [
            ("space", 12), ("h2", "Recommended to drop"),
            ("p", f"constant / id-like / more than {missing_threshold:.0%} missing / |correlation| "
                  f">= {correlation_threshold} with a more informative feature"
                  " / beats random noise columns on neither permutation importance nor mutual information"),
            table(recommended, "Nothing to drop."),
            ("space", 12), ("h2", "Possible leakage"),
            ("p", f"Features that alone reach a cross-validated {self._default_scoring()} of "
                  f"{leakage_threshold} or more. Check they are not the target in disguise."),
            table(leaks, "None found."),

            ("page", None), ("h2", "Feature ranking"),
            ("p", "mean_rank = average rank of f_score, mutual_information and "
                  "permutation_importance (1 = best)."),
            table(ranking, "No numeric features."),

            ("page", None), chart(lambda: self.plot_importance(importance), "importance.png"),

            ("page", None), ("h2", "Data quality"),
            ("h3", "Missing values"), table(quality, "No missing values."),
            ("h3", "Constant / quasi-constant (top value in 99% of rows or more)"),
            table(self.constant_features(0.99), "None."),
            ("h3", "Id-like columns (almost every row unique)"), table(card[card["id_like"]], "None."),
            ("h3", "Distributions (|skew| > 1: consider a log / power transform)"),
            table(self.distribution_summary(), "No numeric features."),
        ]
        if several:
            items += [
                ("page", None), ("h2", "Correlation"),
                ("h3", f"Pairs with |correlation| >= {correlation_threshold}"),
                table(self.high_correlation_pairs(correlation_threshold), "None."),
                ("h3", "Variance inflation factor (> 5-10 = strong multicollinearity)"),
                table(self.vif().to_frame(), ""),
                ("page", None), chart(self.plot_correlation, "correlation.png"),
            ]
        tracker = current_tracker()
        if tracker is not None:  # inside a tracked execution: its report so far, as the last page
            items += [("page", None), ("h2", "Execution summary"), ("small", tracker.log()._report(glyphs=False))]
        return items

    def __repr__(self) -> str:
        rows, columns = self.features.data.shape
        return (f"FeatureResearch(task={self.task!r}, rows={rows}, columns={columns}, "
                f"numeric={len(self.numeric_features)}, cv={self.cv})")


def _table_item(frame: pd.DataFrame | pd.Series, empty: str) -> tuple[str, str]:
    """A report item for a table: the table as text, or the `empty` paragraph when it has no rows."""
    if len(frame) == 0:
        return ("p", empty)
    return ("small", frame.to_string(float_format=lambda v: f"{v:.4f}"))


def _chart_item(draw, name: str) -> tuple[str, object]:
    """A report item for the chart draw() returns, as PNG bytes; if drawing fails, a note instead (the
    report goes on without it)."""
    fig = None
    try:
        fig = draw()
        width, height = (v * 72 for v in fig.get_size_inches())
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
        return ("chart", (buffer.getvalue(), width, height, name))
    except Exception as e:
        logging.getLogger("fitfleet.visualization").warning("chart %s failed: %s", name, e)
        return ("p", f"Chart {name} could not be drawn ({type(e).__name__}: {e}).")
    finally:
        if fig is not None:
            plt.close(fig)


def _pdf_elements(items: list[tuple[str, object]]) -> list:
    """FeatureResearch report items as reportlab flowables (landscape A4)."""
    styles = getSampleStyleSheet()
    code = styles["Code"]
    small = code.clone("SmallCode", fontSize=7, leading=8.5)
    body, h2, h3 = styles["BodyText"], styles["Heading2"], styles["Heading3"]
    out = []
    for kind, payload in items:
        if kind == "title":
            out.append(Paragraph(payload, styles["Title"]))
        elif kind == "p":
            out.append(Paragraph(payload, body))
        elif kind == "pre":
            out.append(Preformatted(payload, code))
        elif kind == "small":
            out.append(Preformatted(payload, small))
        elif kind == "h2":
            out.append(Paragraph(payload, h2))
        elif kind == "h3":
            out.append(Paragraph(payload, h3))
        elif kind == "space":
            out.append(Spacer(1, payload))
        elif kind == "page":
            out.append(PageBreak())
        elif kind == "chart":
            png, width, height, _ = payload
            scale = min(680 / width, 430 / height, 1.4)  # fit the landscape A4 frame (~686 x 439 pt)
            out.append(Image(io.BytesIO(png), width=width * scale, height=height * scale))
        else:
            raise ValueError(kind)
    return out


def _html_page(items: list[tuple[str, object]], created: datetime.datetime) -> str:
    """FeatureResearch report items as one self-contained HTML page (the same content as the PDF)."""
    from html import escape

    from fitfleet.visualization.html import document, image_tag
    title, body, contents = "Feature Research Report", [], []
    for kind, payload in items:
        if kind == "title":
            title = str(payload)
        elif kind == "p":
            body.append(f"<p>{escape(str(payload))}</p>")
        elif kind == "pre":
            body.append(f'<pre class="line">{escape(str(payload))}</pre>')
        elif kind == "small":
            body.append(f"<pre>{escape(str(payload))}</pre>")
        elif kind == "h2":
            anchor = f"part-{len(contents) + 1}"
            contents.append((anchor, str(payload)))
            body.append(f'<h2 class="section" id="{anchor}">{escape(str(payload))}</h2>')
        elif kind == "h3":
            body.append(f"<h3>{escape(str(payload))}</h3>")
        elif kind == "space":
            body.append(f'<div style="height:{float(payload) * 96 / 72:.0f}px"></div>')
        elif kind == "page":
            body.append('<div class="page-break"></div>')
        elif kind == "chart":
            png, width, height, name = payload
            scale = min(680 / width, 430 / height, 1.4)  # the size it has in the PDF, in CSS pixels
            body.append(f"<figure>{image_tag(png, name, width * scale * 96 / 72)}</figure>")
        else:
            raise ValueError(kind)
    return document(title, "\n".join(body), created=f"{created:%Y-%m-%d %H:%M}", landscape=True,
                    contents=contents)
