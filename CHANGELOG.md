# Changelog

All notable changes to fitfleet. Versions follow [semantic versioning](https://semver.org/); while the
version is 0.x, a minor release may contain breaking changes, and they are listed under **Removed** or
**Changed**.

## Unreleased

### Changed
- A configuration that raises while training no longer stops the run and loses the other results. It is left
  out, with a warning, and listed in the new `run.failed_configurations`; the execution log holds the traceback
  of the first 20 of each batch. The run still raises the first error when every configuration failed, and the worker pool
  stays open. `run.on_error = "raise"` brings back stopping at the first error. Optuna is told the trial failed.

### Added
- `set()` takes a 2-D NumPy array (columns `x0`, `x1`, ...); it raised `AttributeError` before. Other types raise a
  clear `TypeError`.
- `search("optuna", n_iter=..., batch=..., pruner=..., sampler=...)`: Bayesian optimization with Optuna
  (`pip install "fitfleet[optuna]"`). Optuna's TPE proposes a batch of configurations (default: one per worker
  process), the process pool trains them, and their scores guide the next batch; it chooses the model, the
  feature subset and every hyper-parameter, and scores a repeated configuration once. `pruner="halving"` /
  `"hyperband"` (or an optuna pruner) trains each batch on `min_rows` rows, then `factor` x more, ..., stopping
  weak configurations early; every trial sees the same rows at a rung. `run.study` is the optuna Study.
- Ranges of hyper-parameter values: `set_hyper_parameters({"C": loguniform(1e-3, 1e2), "max_depth": integers(2, 12),
  "subsample": uniform(0.5, 1)})`, next to lists. Random search and halving (with `n_iter`) draw from them,
  optuna searches them; reports show them as `loguniform(0.001, 100.0)`. `set_hyper_parameters` now rejects a
  value that is neither a list nor a range (a bare number or a string).
- `postgres_set(groups=...)` also takes a SQL query: one column, the group of each row, same rows and order
  as the other two queries (run on the same connection, with the same `params`). An array or Series works as in
  `set()`.
- `postgres_set()` lists `set()`'s arguments (`categorical`, `numeric`, `ordinal`, `datetime`, `text`, `drop_ids`,
  `groups`, `time`, `sample_weight`) instead of taking `**set_kwargs`, so they show in its signature and a
  misspelled one is an error. Calls that passed them by name are unchanged.
- A documentation site, https://shaizae.github.io/fitfleet/ (MkDocs + Material): a guide page per topic,
  sample reports, execution tracking, and an API reference read from the docstrings. The guide pages include
  their text from `README.md`, which stays complete. `pip install -e ".[docs]"`, then `mkdocs serve`; CI builds
  it with `--strict` on every push and publishes it to GitHub Pages from master.
- README badges: tests, coverage and the PyPI version. CI updates the coverage badge on every push to master
  (`scripts/coverage_badge.py` writes `coverage.json` to the `badges` branch, shown through shields.io).
- The minimum coverage (90%) moved from the CI command to `pyproject.toml` (`[tool.coverage.report] fail_under`),
  so `pytest --cov` enforces it locally too.
- Coverage now measures the code the worker processes run (`concurrency = ["multiprocessing"]`; the tests let
  idle workers exit normally so they save it). `workers.py` was reported at 70% while the tests ran nearly all
  of it; it is at 100%, and the total at 96%. New tests for `_restore_n_jobs` and for a save folder that can't
  be created.
  Coverage's data files (one per process during a run) are written to the hidden `.coverage_data/` folder.
- Tests for code that had none: the end-of-run sound (`Sound.wav_bytes()`, `play_sound`, playing once at exit),
  `SavedModel` given numpy rows (also on a mixed table) and its `__str__`, pickling / comparing a `Metric`,
  `score_holdout()` on a classifier (probabilities), the regression report's additional metrics,
  `ColumnSchema.describe()` and `encode()` with a missing column.

### Fixed
- The tests pass on scikit-learn 1.10, where `LogisticRegression` lost `n_jobs` and deprecated `C` in favour of
  `alpha` (= 1/C; `C` is removed in 1.14). Test grids tune it through `tests/sklearn_compat.py`, which picks the
  name the installed version has, and `benchmarks/big_data.py` does the same. Note for your own grids: from
  1.10 a grid key `"alpha"` also reaches `LogisticRegression`, since a key goes to every model that has it.
- The per-class metrics plot passes `average=None` to `precision_recall_fscore_support`: scikit-learn 1.12
  changes its default to `"binary"`, which would have turned the per-class bars into one number. A test no
  longer uses `DataFrame.join(rsuffix=...)`, which pandas deprecates.

### Changed
- Faster runs, same results: with a text column the tasks no longer carry the fitted text embedding (only a task
  that saves its model does), and the garbage collector of a worker skips the objects its imports created,
  which matters for many small models. `KNeighborsClassifier` searches the neighbors of the test rows once
  instead of twice (for the predictions and again for the probabilities). When `k_folds` splits a
  configuration's folds over several tasks, the workers no longer score each part: only the joined predictions
  are scored.
- Internal clean-up, no change to results: BaseML's run methods moved to `fitfleet/utils/runs.py` and its row-splitting
  helpers to `fitfleet/splitting.py` (`BaseML` still has every method); duplicated helpers merged (the proba
  classes of a result, the rows of each fold, atomic file writes, duration formatting).
- The execution log tree shows durations of 2 minutes or more in minutes, as the console already did.
- The classification text report says "Validation type:" like the regression one (it said " validation type:").
- The shared memory error reads "<name> already exists".

### Removed
- `Distribution.to_optuna()`, `PdfReport.images_embedded` and the `shuffle` / `random_state` fields of
  `KFoldsTrainData`, which nothing used.
- Legacy methods on the results that nothing in fitfleet called: `BaseResults.set_test()`, `predict()`,
  `append_results()` and `features_test`. A result gets its predictions from `evaluate(y_true, y_pred, proba)`.
- The old matplotlib plots `ClassificationResults.plot_confusion_matrix()` / `plot_roc_curve()` and
  `RegressionResults.plot_prediction()` / `plot_residuals()`. The same plots are in the reports
  (`result.save_report(folder)`, `result.visualize()`). `ExperimentReport.roc_curves()` / `plot_roc_curves()` stay.
- `Target.decrypt_map`: use `target.classes` (class `i` is `classes[i]`). `target.show_original_data` still
  gives the target with its original labels.
- Iterating over `Features` / `Target` row by row (it showed a progress bar), and `Features.min()`, `max()`,
  `mean()`, `std()`, `median()`: use `features.data` / `target.data`, which are numpy arrays.
- `fitfleet.visualization.background.ReportWorker` and `TrainData.fit()`, which nothing used.
- `KFoldsTrainData.repeat_index` (a k-fold task running one repeat only), the worker code for it and
  `BaseResults.join_repeats()`: the run splits a configuration's folds with `fold_range`, which never set it.
- Workers no longer build their own `KFold` when a k-fold task comes without precomputed folds; the run always
  computes the folds once and passes them, with the validation type.

## 0.4.0 - unreleased

### Added
- Interactive HTML reports (still one self-contained file, nothing loaded from the network): hover over a
  plot for the value of the bar, point or cell under the mouse (every plot registers its marks while drawing,
  `fitfleet.visualization.hover`, and the same PNG as the PDF gets a hover layer); click a column header to
  sort any table; the experiment leaderboard lists every configuration with a filter box, "Show all" and a
  "tied with #1 only" switch (the PDF keeps its top `report.top`). `PdfReport.table(..., explorable=True)`;
  `VisualizationResult.hover`. With `k_folds(repeats=)` the class distribution plot counts every row once,
  and the confusion matrix says that it counts every row once per repeat.
- Repeated cross-validation: `k_folds(n_splits, repeats=r)` runs the k-fold `r` times, each repeat with the
  rows shuffled into new folds (the same folds for every model; repeat 1 is the folds `repeats=1` makes). Each
  result pools every repeat's predictions; `result.n_repeats`, a `repeat` column in `fold_metrics()`, and
  "rows x repeats" in the reports. Works with groups and halving search; needs `shuffle=True`. The repeats
  train in parallel (one pool task per configuration x repeat, joined in the parent), except with `save=`.
- "Tied with #1": after `k_folds()` the experiment leaderboard has `p_vs_best` (corrected resampled t-test of
  Nadeau & Bengio on the per-fold scores against #1) and `tied_with_best` (`p_vs_best >= alpha`) columns, the
  text and PDF / HTML reports say how many configurations are tied with #1, and `filter_by(tied=True)` returns
  #1 with every configuration tied with it. `experiment_report(alpha=)` / `filter_by(alpha=)` set the level
  (default 0.05). New module `fitfleet.significance`.
- `set(..., sample_weight=w)`: one non-negative weight per row. Every fit gets its training rows' weights
  (each fold, `refit()`, `score_holdout()`, models saved while training; through a Pipeline they go to the model),
  and every metric is weighted (except `max_error`), per fold too. A model whose `fit()` takes no
  `sample_weight` trains unweighted with a warning. The weights follow the rows through `time=` sorting,
  `feature_selection` and halving; `run.sample_weight` returns them.
- Rank and filter by any metric: `FilteringCriteriaClassification` now lists all 15 classification metrics
  fitfleet computes (adds `balanced_accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, `mcc`,
  `cohen_kappa`, `roc_auc`, `average_precision`, `brier`, `roc_auc_ovr`, `log_loss`) and
  `FilteringCriteriaRegression` all 8 (adds `explained_variance`, `median_ae`, `max_error`, `mape`).
  `filter_by()`, `experiment_report()`, `search(select_by=)` and `score_holdout(criteria=)` take any member, its
  name, or a `fitfleet.Metric`. Computed from the stored out-of-sample predictions (no retraining); a result
  the metric can't be computed for ranks last. The leaderboard gets a column for a ranking metric outside the
  results' main metrics.
- `roc_auc`, `roc_auc_ovr` and `log_loss` are now main classification metrics (`result.roc_auc`,
  `result.roc_auc_ovr`, `result.log_loss`), and
  `mape` a main regression metric (`result.mape`): they are in `result.metrics`, the leaderboard, `fold_metrics()`
  and every model report's summary, instead of only in the additional metrics. Where one doesn't apply (a binary
  target for `roc_auc_ovr`, a multiclass one for `roc_auc`, no `predict_proba`, a target of 0 for `mape`) it is NaN, and reports show
  "n/a (reason)".
- `fitfleet.Metric`: `Metric(member)` knows how to compute every built-in metric and its direction;
  `Metric(name, function, maximize=True)` with `function(y_true, y_pred, proba, sample_weight)` is your own. The results'
  metrics, extra metrics and plots are all computed through it (new module `fitfleet.metrics`).
- `filter_by(criteria=None, top=, at_least=, at_most=, refit=True)`: the `top` best, results within bounds,
  or (as before) the best result and its ties; `criteria` defaults to the search metric.
- `time_series_split(n_splits, gap=, test_size=, max_train_size=)`: walk-forward validation with
  scikit-learn's `TimeSeriesSplit` (rows in time order; a model never trains on later rows). With groups,
  a group is one time step and is never split. Works with every search strategy; new
  `ValidationType.time_series_split`.
  Halving rounds always keep enough rows (groups) for the splits and the gap; a `min_rows` too small for
  them is refused before training.
- `set(..., time=)`: a column name or one value per row; rows (with target and groups) are sorted by it,
  and `run.time` returns it. `time_series_split()` warns when a date column is out of order (without
  `time=`) or when rows share a time without groups. The date-column warning of `set()` now points to
  `time=` and `time_series_split()` instead of `k_folds(shuffle=False)`.
- `time_series_split(..., holdout=)`: the newest rows (int) or share (float) are kept out of every split;
  `score_holdout(results=None, criteria=None)` fits configurations on the rows before them and scores them
  there, with the new `ValidationType.holdout`.
- `time_series_split` for classification refuses a split that trains on a single class before training,
  and warns when a split tests a class it never trained on.
- Time series results record `train_sizes`; `fold_metrics()` gets a `train_rows` column, and the new
  `metric_trend()` gives each metric's slope from the oldest split to the newest (drift). Reports show both.
- `feature_selection(..., oldest=)`: hold out the oldest 10% of rows (groups) instead of a random 10%;
  the default with `set(time=)`.
- Save while training: `train_test_split`, `k_folds`, `leave_one_out`, `leave_one_group_out` and
  `time_series_split` take
  `save=SaveSettings(folder, report_format, model=True)`; each worker writes its configuration's fitted
  model and report as soon as it is trained. `report_format` is required: a `ReportFormat` (or "pdf" /
  "html" / "dual"), or `None` for no report. `run.save_folder` is the run's folder, and every result lists
  `saved_files` / `save_errors`. With halving search only the last round is saved.
- Optional groups: `set(..., groups=...)` (a NumPy array or Series, one value per row) keeps every group on one
  side of each split - `k_folds` uses `StratifiedGroupKFold` (classification, falling back to `GroupKFold`)
  or `GroupKFold` (regression); `train_test_split`, halving rounds and `feature_selection` pick whole groups;
  new `leave_one_group_out()`, and `run.groups` returns the group of every row. Without groups nothing changes.
- The features each configuration used are named in the reports: a `features` column in the experiment
  report's top-configurations table (PDF / HTML and `leaderboard_table()`), and a `features` row in each
  result's own report, including reports saved while training. In code: `result.feature_names()` (None = every
  column) and `result.features_text()`. Columns are named while feature indexes are input columns; after
  `polynomial_features` they are `x<index>`.

### Fixed
- A hyper-parameter grid with numpy values (`np.logspace(...)`, `np.arange(...)`, `np.True_`): the
  hyper-parameter sensitivity and two-parameter heatmap plots failed ("zero-size array to reduction
  operation"), because the grid's `np.float64(0.001)` never matched the leaderboard's `0.001`. Values are now
  compared by value, and the leaderboard's `params` stores numpy ints and bools as numbers (`5`), not text (`"5"`).

### Removed
- The `fitfleet` command line (`fitfleet init / run / predict / log`, `python -m fitfleet`): fitfleet is a
  Python library. Use `Classification` / `Regression`, `fitfleet.load()` and `ExecutionLog.load()`.
- TOML / JSON experiment configs (`fitfleet.config`: `Experiment`, `EXAMPLE_CONFIG`, `ConfigError`): set up
  runs in Python with `Classification` / `Regression` instead.

## 0.3.0 - 2026-11-26

### Added
- HTML reports with the same content as the PDFs, as one self-contained file (plots embedded):
  `save_report(folder, report_format)` on the experiment report, on every result and on `FeatureResearch`,
  with the new `ReportFormat` enum: `ReportFormat.pdf` (default), `.html` or `.dual` (both files, from one
  rendering of the plots). `save_results(folder, report_format)` passes it on, and `run.save_html_log`
  writes the execution log as HTML.
- `postgres_set()`: read the features and the target with two SQL queries from PostgreSQL
  (`pip install "fitfleet[postgres]"`). A `docker-compose.yml` starts a throwaway database for the live test.
- Additional metrics in every report and in `print(result)`, computed from the out-of-sample predictions
  (reported only, not used for ranking):
  - classification: balanced accuracy, macro precision / recall / F1, MCC, Cohen's kappa, and, with
    `predict_proba`, ROC AUC, average precision, Brier score (binary), one-vs-rest ROC AUC (multiclass)
    and log loss.
  - regression: explained variance, median absolute error, max error, MAPE (when no target is 0) and
    mean residual (bias).
  - `result.extra_metrics` and `report.extra_metrics_table()` return them.
- `result.fold_metrics()`: the ranking metrics on each k-fold validation fold. The per-model PDF shows them
  in a new "Cross-Validation Analysis" table with mean and standard deviation.
- The reports say how many rows and folds the metrics were computed on ("evaluated on"), and the
  experiment PDF's leaderboard has a fit-time column.

### Changed
- The experiment and per-model reports no longer write a separate `execution-log_<id>_<time>.pdf`
  next to the report. The execution log is still in the report as its "Execution Summary" section; use
  `run.save_pdf_log` to write it as its own file.
- `fitfleet.utils` is now a package split by topic. `from fitfleet.utils import ...` works as before.

### Removed
- `save_pdf_report()` on the experiment report, on every result and on `FeatureResearch`. Use
  `save_report(folder)`: it writes the same PDF (`ReportFormat.pdf` is the default) and returns a list of
  paths, so `x.save_pdf_report(folder)` becomes `x.save_report(folder)[0]`. The `FeatureResearch` stage is
  now named "Feature research report".
- The report arguments. `save_report(folder, report_format)` takes nothing else and reads the rest from
  the instance: `FeatureResearch(X, y, model=...)` (the model every importance method and the report
  train when none is passed), `research.correlation_threshold` / `.missing_threshold` / `.leakage_threshold`
  (0.9 / 0.5 / 0.98) and `report.top` (20 leaderboard rows). The feature research report always compares
  with random noise columns (the old `probe=True` default).
- The deprecated aliases from before 0.2: `run.fetchers` (use `run.features`), `fetcher_selection()`
  (use `feature_selection()`) and `brut_force_features()` (use `brute_force_features()`).

## 0.2.0 - 2026-11-18

First release on PyPI: `Classification` / `Regression` runs in a shared-memory process pool, grid / random /
halving search, forward / backward feature selection, mixed data types, `FeatureResearch`, experiment and
per-model PDF reports, execution tracking, the `fitfleet` command line and `SavedModel`.
