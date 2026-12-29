# fitfleet

[![tests](https://github.com/shaizae/fitfleet/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/shaizae/fitfleet/actions/workflows/tests.yml)
[![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/shaizae/fitfleet/badges/coverage.json)](https://github.com/shaizae/fitfleet/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/fitfleet)](https://pypi.org/project/fitfleet/)
[![docs](https://github.com/shaizae/fitfleet/actions/workflows/docs.yml/badge.svg?branch=master)](https://shaizae.github.io/fitfleet/)

<!-- --8<-- [start:intro] -->
A scikit-learn package for running many tests in multiprocessing with minimal garbage creation:
every model x feature subset x hyper-parameter combination, scored on the same splits, best ones refitted.
<!-- --8<-- [end:intro] -->

The same guide, with search and the API reference: **https://shaizae.github.io/fitfleet/**

## Install
<!-- --8<-- [start:install] -->

```
pip install fitfleet         # from PyPI
pip install -e .            # the library, from a clone
pip install -e ".[dev]"     # + test tools
pip install -e ".[docs]"    # + the documentation site (mkdocs serve)
pip install "fitfleet[postgres]"  # + postgres_set() (psycopg)
pip install "fitfleet[optuna]"    # + search("optuna") (Bayesian optimization)
```

```python
import fitfleet
from fitfleet import Classification, FilteringCriteriaClassification, ReportFormat

with Classification() as run:
    run.set(X, y, [RandomForestClassifier(), SVC()])
    run.features.standard_scaler()
    run.k_folds(5)
    best = run.filter_by(FilteringCriteriaClassification.accuracy)
```
<!-- --8<-- [end:install] -->

## Mixed data: categories, dates, text and missing values
<!-- --8<-- [start:mixed-data] -->

Features don't have to be numbers. Text and pandas `category` columns, yes/no columns, dates, free text and
missing values are handled without any preparation:

```python
with Classification() as run:
    run.set(X, y, [LogisticRegression(), RandomForestClassifier(), HistGradientBoostingClassifier()],
            ordinal={"size": ["S", "M", "L"]})   # optional: kinds are detected, declare to override
    run.features.standard_scaler()              # applied to number columns only
    run.k_folds(5)
```

| Column kind | Detected from | How models get it |
|---|---|---|
| numeric, boolean | numbers, `bool` | as is (yes/no as 0/1) |
| categorical | text with few words, pandas `category` | one-hot for linear / distance models (target encoding above `max_onehot_categories`, default 40, categories); integer codes for tree models; native categories for HistGradientBoosting |
| ordinal | declared `ordinal={col: [lowest, ..., highest]}`, ordered pandas `category` | its position in the order, as a number |
| datetime | datetime dtype, or declared `datetime=[...]` | year, month, day, weekday, day of year, hour, days since 1970 |
| text | strings of 3+ words on average with many distinct values, or declared `text=[...]` | 30 numbers per column (character TF-IDF + SVD) |
| missing values | NaN / None | kept for models that accept NaN (trees, HistGradientBoosting, LightGBM, XGBoost); otherwise filled with the median plus a "was missing" column |

- Every encoder, imputer and scaler is fitted on the training rows of each split only. The category list and
  the text embedding are learned from all rows before splitting; neither looks at the target.
- Feature subsets (brute force, forward / backward selection, `feature_selection`) choose *original* columns:
  a categorical or text column is kept or dropped as a whole. Purely numeric tables without gaps behave as before.
- Text columns where almost every row has its own value (ids, keys) are left out with a warning
  (`drop_ids=False`, or declaring the column, keeps them). Date columns trigger a warning about shuffled folds.
- `run.categorical_encoding = "onehot" | "ordinal" | "target"` forces one encoding for every model. To compare
  encodings on the same folds, search them like a hyper-parameter:
  `run.set_hyper_parameters({"categorical_encoding": ["onehot", "target"]})`.
- A saved model takes raw rows: text, unseen categories, new dates and missing values are encoded the same way.
- polars DataFrames are accepted wherever pandas ones are. `set()` also takes a 2-D NumPy array; its columns
  are named `x0`, `x1`, ...
<!-- --8<-- [end:mixed-data] -->

## Data from PostgreSQL
<!-- --8<-- [start:postgres] -->

`postgres_set()` works like `set()`, but reads the features and the target with two SQL queries.
Both must return the same rows in the same order (give them the same `ORDER BY`); the target query
returns one column. It takes the same arguments as `set()` (`categorical=`, `time=`, `sample_weight=`, ...),
and `groups=` may also be a third query: one column, the group of each row, same rows and order.
`params=` are passed with every query.

```python
with Classification() as run:
    run.postgres_set(
        "postgresql://user:password@localhost:5432/shop",  # or {"host": ..., "dbname": ..., "user": ..., "password": ...}
        features_query="SELECT age, city, spend FROM customers ORDER BY id",
        target_query="SELECT churned FROM customers ORDER BY id",
        models=[RandomForestClassifier(), LogisticRegression()],
        groups="SELECT household_id FROM customers ORDER BY id",  # optional: or an array, as in set()
    )
    run.k_folds()
```
<!-- --8<-- [end:postgres] -->

## Groups: rows that belong together
<!-- --8<-- [start:groups] -->

When several rows come from the same patient, user, store or session, testing on rows whose "siblings"
were trained on gives optimistic scores. Pass `groups=` to `set()` (optional; without it nothing changes)
and a group is never split between training and testing:

```python
with Classification() as run:
    run.set(X, y, models, groups=df["patient_id"])   # a NumPy array or Series, one value per row
    run.k_folds(5)               # StratifiedGroupKFold (classification), GroupKFold (regression)
    run.train_test_split(0.8)    # 80% of the groups train, 20% test
    run.leave_one_group_out()    # one fold per group
```

- Classification falls back to `GroupKFold`, with a warning, when a class appears in fewer groups than folds.
- `n_splits` can't be more than the number of groups; `leave_one_out()` is refused (use `leave_one_group_out()`).
- `run.groups` returns the group of every row (the labels you passed) as a NumPy array, or `None` without groups.
- Halving rounds and `feature_selection`'s 10% hold-out pick whole groups too.
<!-- --8<-- [end:groups] -->

## Sample weights: some rows count more
<!-- --8<-- [start:sample-weights] -->

```python
with Regression() as run:
    run.set(X, y, models, sample_weight=w)    # one non-negative weight per row
    run.k_folds(5)
```

- Every fit gets the weights of its training rows: each fold, `refit()`, `score_holdout()` and models saved while
  training. Through a Pipeline (preprocessing, encoding) the weights go to the model; those steps fit unweighted.
- Every metric is weighted by the weights of the rows it scores, per fold too (except `max_error`: the largest
  error is the same whatever the weights). The reports say "weighted" next to the rows evaluated.
- A model whose `fit()` takes no `sample_weight` (e.g. `KNeighborsClassifier`) trains unweighted, with a
  warning; its scores are still weighted.
- The weights follow the rows: `set(time=)` sorts them, `feature_selection` holds them out with its rows, and
  halving rounds and groups keep them aligned. `run.sample_weight` returns them.
<!-- --8<-- [end:sample-weights] -->

## Time series: never train on the future
<!-- --8<-- [start:time-series] -->

`time_series_split()` validates walk-forward (scikit-learn's `TimeSeriesSplit`): each split trains on
everything before its test block and tests on the next block. The first block is only trained on.
The rows must be in time order: `set(..., time=)` sorts them for you.

```python
with Regression() as run:
    run.set(X, y, models, time="date")                # sort rows (and target, groups) by the date column
    run.time_series_split(5)                          # 5 walk-forward splits
    run.time_series_split(5, gap=7, max_train_size=365, test_size=30)

    results = run.time_series_split(5, holdout=0.2)   # keep the newest 20% out of every split
    final, = run.score_holdout()                      # the best configuration, scored once on them
    print(results[0].fold_metrics())                  # a score per split, oldest first, with train_rows
    print(results[0].metric_trend())                  # slope of each score from split to split (drift)
```

- `time`: a column name of `X` (it stays a feature) or one value per row; text dates are parsed as dates.
  Without it, `time_series_split()` warns when a date column goes back in time from one row to the next,
  and with it, it warns when rows share a time (pass the time as `groups=` to keep each step together).
- `gap`: rows skipped between training and testing (e.g. to avoid lagged-feature leakage).
- `max_train_size`: train only on the latest rows (a sliding window); `test_size`: rows per test block.
- `holdout`: the newest rows (an int) or share of rows (a float) left out of the search.
  `score_holdout(results=None, criteria=None)` fits configurations (default: the best one) on the rows before
  them, minus `gap`, and scores them there; it returns new results with `validation == "holdout"` and
  fitted models.
- With `groups=` in `set()`, a group is one time step (a day, a week, ...): groups are ordered by first
  appearance and never split, and `gap` / `test_size` / `max_train_size` / `holdout` count groups, not rows.
- Classification: a split whose training rows hold one class is refused before training (use fewer splits);
  a split that tests a class it never trained on gives a warning.
- `fold_metrics()` has a `train_rows` column for time series, and `metric_trend()` gives the slope of each metric
  over the splits: falling accuracy / r2 (or rising errors) means the model does worse on newer data. The
  result's report shows both.
- With `time=`, `feature_selection()` holds out the oldest 10% instead of a random 10% (`oldest=` overrides),
  so the rows left stay one unbroken stretch of time.
- Halving search keeps every round big enough for the splits and `gap`.
- Results get `validation == "time_series_split"`; the final model (`refit`) is fit on all rows.
<!-- --8<-- [end:time-series] -->

## Execution tracking
<!-- --8<-- [start:execution-tracking] -->

Every stage of a run is recorded: what ran, where, when it started and finished, whether it PASSED,
FAILED, was SKIPPED or CANCELLED and, for a failure, a plain-language reason, the exception type, the
location (`file.py:line in function`, inside the worker process for training tasks) and the full traceback.
An `ExecutionTracker(output_dir=...)` writes `execution_<id>.log` (developer log), `.jsonl` (live JSON
events), `.json` and `_summary.txt` into that folder; the experiment report gets an Execution Summary section.

```python
log = ExecutionLog.load("logs")                    # a tracker's output folder, or an execution_<id>.json / .jsonl file
print(log)                                         # summary + stage tree
log.filter(status="fail")                          # also stage_name, module, level, since, until, error_type
log.find("Load data")                              # one stage, by id or name
```

A run has four log properties, each
with the summary and the stage tree: `run.execution_log` (text), `run.save_pdf_log`, `run.save_html_log`
and `run.save_json_log` (written into `log_dir`, set in the constructor:
`Classification(log_dir="reports")`). `save_report()` adds the log to the
report as its Execution Summary section; use `run.save_pdf_log` or `run.save_html_log` for a separate log file.
See [docs/execution_tracking.md](https://github.com/shaizae/fitfleet/blob/master/docs/execution_tracking.md).
<!-- --8<-- [end:execution-tracking] -->

## Search smarter than every combination
<!-- --8<-- [start:search] -->

The default tries every model x feature subset x hyper-parameter combination (grid). For large grids:

```python
run.search("random", n_iter=200)                  # 200 combinations drawn at random
run.search("halving", factor=3)                   # successive halving (below)
run.search("halving", n_iter=500, min_rows=200)   # halving on a random sample of the grid
run.search("optuna", n_iter=300)                  # Bayesian optimization with Optuna (below)
run.forward_selection(max_features=10, tol=0.002) # greedy feature subsets instead of brute force
run.backward_elimination(min_features=3)
run.k_folds(5)
run.search_log                                    # what each round trained
```

- **halving**: every combination is trained on a small share of the rows, the best 1/`factor` go on to
  `factor` x more rows, and the last round, on every row, is an ordinary k-fold / train-test run. Only the
  last round's results are returned, so they compare fairly. Not available with leave-one-out.
- **forward / backward**: for each model x hyper-parameter combination, add (remove) the one feature that
  helps most, until a step gains no more than `tol`. About n²/2 subsets instead of 2ⁿ, so it works with many
  columns. Every subset trained is in the results. Uses the default grid search.
  `tol` only decides when to stop: the last step's tries (one feature more, which did not gain more than
  `tol`) are in the results too, and one of them can still top the leaderboard by a tiny, chance margin.
  To get the subset the search settled on, take the best of the step before (`run.search_log` lists the
  steps).
- **optuna** (`pip install "fitfleet[optuna]"`): Optuna's TPE proposes `batch` configurations at a time
  (default: one per worker process), the pool trains them, and their scores guide the next batch. It chooses
  the model, the feature subset and each hyper-parameter. A configuration it proposes twice is scored once.
  `pruner="halving"` or `"hyperband"` (or any `optuna.pruners` object) trains each batch on `min_rows` rows,
  then `factor` x more, ..., and stops weak configurations early; only those that reach every row are results.
  `sampler=` takes any optuna sampler (default TPE, seeded with `random_state`); afterwards `run.study` is the
  optuna Study, for optuna's own plots. Not available with leave-one-out when pruning.
- Rounds are compared by `select_by` (default accuracy / r2), which takes any metric: `run.search("halving", select_by="roc_auc")`.

A hyper-parameter can be a range instead of a list. Random search, halving (both with `n_iter`) and optuna
draw values from it; the grid search can't list it:

```python
from fitfleet import integers, loguniform, uniform

run.set_hyper_parameters({
    "C": loguniform(1e-3, 1e2),      # evenly spread on a log scale: 0.001-0.01 as likely as 10-100
    "max_depth": integers(2, 12),    # whole numbers, both ends included (log=True for a log scale)
    "subsample": uniform(0.5, 1.0),
    "criterion": ["gini", "entropy"],  # lists still work, and mix with ranges
})
run.search("optuna", n_iter=200, pruner="halving")
run.k_folds(5)
```
<!-- --8<-- [end:search] -->

## Experiment report
<!-- --8<-- [start:experiment-report] -->

After a run, summarize every configuration it trained (classification or regression):

```python
run.k_folds(5)
report = run.experiment_report()          # ranked by accuracy / r2; or experiment_report("mcc"), ("mae"), ...
print(report)                             # overview, best configuration, per-model summary, top 10
report.leaderboard                        # DataFrame: every configuration, best first
report.summary                            # DataFrame: per model - configurations, best / mean / std / worst, ...
report.best                               # the best configuration's row
report.save_csv("out")                    # out/leaderboard.csv + out/summary.csv
report.save_report("out")                 # out/experiment_report_<date>.pdf (ReportFormat.pdf is the default)
report.save_report("out", ReportFormat.html)  # out/experiment_report_<date>.html: the same report, one file
report.save_report("out", ReportFormat.dual)  # both files, from one rendering of the plots
report.roc_curves()                       # classification: {model: (fpr, tpr, auc)}, best config per model
report.plot_roc_curves()
```
<!-- --8<-- [end:experiment-report] -->

## Is #1 really better? Repeated CV and "tied with #1"
<!-- --8<-- [start:tied-with-best] -->

The best score of a run is often within noise of the next few. After `k_folds()` every configuration is
compared with #1 fold by fold, so you can tell a real difference from a lucky split:

```python
run.k_folds(5, repeats=3)                 # 3 x 5-fold CV, each repeat with the rows shuffled into new folds
report = run.experiment_report()          # leaderboard columns p_vs_best and tied_with_best
report.leaderboard[["model", "accuracy", "p_vs_best", "tied_with_best"]]
run.filter_by(tied=True)                  # #1 and every configuration tied with it, refitted
run.filter_by(tied=True, alpha=0.1)       # a smaller gap already counts as worse: fewer results are tied
```

- `repeats=r` trains every configuration on `r * n_splits` folds; every model still gets the same folds. Each
  result pools the predictions of every repeat (`result.n_repeats`; `fold_metrics()` gets a `repeat` column),
  so its metrics are steadier. Needs `shuffle=True`; not for leave-one-out or leave-one-group-out, whose folds
  never change.
- The repeats train in parallel: each configuration x repeat is its own task in the pool, so even a run with
  only a few models keeps every core busy. With `save=` a configuration's repeats stay in one task, because its
  saved report needs the metrics of all of them.
- The test is the corrected resampled t-test of Nadeau & Bengio (2003): a paired t-test on the per-fold
  differences from #1, with the variance enlarged because folds share training rows (the plain t-test calls
  far too many differences significant). `tied_with_best` is True where `p_vs_best >= alpha` (default 0.05):
  the folds give no evidence the configuration is worse, so prefer the simplest or fastest of the tied ones.
- It works with any ranking metric (`experiment_report("mcc")`, `filter_by(C.log_loss, tied=True)`) and with a
  single k-fold run too, but 5 folds give the test little to go on: `repeats=3` or more is much more reliable.
- The PDF / HTML experiment report shows how many configurations are tied with #1 in its summary, and the
  two columns in its leaderboard. A train / test split or `time_series_split()` has no comparable folds: no
  columns there, and `filter_by(tied=True)` raises.
<!-- --8<-- [end:tied-with-best] -->

## Rank and filter by any metric
<!-- --8<-- [start:metrics] -->

`FilteringCriteriaClassification` and `FilteringCriteriaRegression` list every metric fitfleet computes.
Everything that takes a metric - `filter_by()`, `experiment_report()`, `search(select_by=...)` and
`score_holdout(criteria=...)` - takes a member, its name, or a `Metric`:

```python
from fitfleet import FilteringCriteriaClassification as C, Metric

run.filter_by(C.mcc)                                  # the best result by MCC
run.filter_by(C.roc_auc, top=5)                       # the 5 best by ROC AUC
run.filter_by(C.log_loss, at_most=0.3)                # every result with log loss <= 0.3
run.filter_by("balanced_accuracy", at_least=0.8, top=3, refit=False)  # a name works too; no refit is fast
run.search("halving", select_by=C.roc_auc)            # halving keeps the best by ROC AUC
run.experiment_report(C.mcc)                          # leaderboard ranked by MCC, with an mcc column

minority_recall = Metric("minority_recall", lambda y, pred, proba, w: ((pred == 1) & (y == 1)).sum() / (y == 1).sum())
run.filter_by(minority_recall, top=3)                 # your own metric
```

- Main metrics (on every result, in the leaderboard and in every model report): classification `accuracy`,
  `precision`, `recall`, `f1`, `roc_auc` (binary), `roc_auc_ovr` (multiclass), `log_loss`; regression `r2`, `mae`,
  `mse`, `rmse`, `mape`. A main metric that doesn't apply (a binary target for `roc_auc_ovr`, a multiclass one
  for `roc_auc`, no `predict_proba`, a target of 0 for `mape`)
  is NaN, and reports show "n/a" with the reason.
- Classification: `accuracy`, `precision`, `recall`, `f1` (weighted), `balanced_accuracy`, `macro_precision`,
  `macro_recall`, `macro_f1`, `mcc`, `cohen_kappa`, and with `predict_proba` `roc_auc`, `average_precision`,
  `brier` (binary), `roc_auc_ovr` (multiclass), `log_loss`. Regression: `r2`, `mae`, `mse`, `rmse`,
  `explained_variance`, `median_ae`, `max_error`, `mape`. `member.maximize` tells the direction: losses and
  errors are minimized.
- `Metric(member)` knows how to compute a built-in metric. `Metric(name, function, maximize=True)` is your own:
  `function(y_true, y_pred, proba, sample_weight)`; for classification `y` is label-encoded (0, 1, ...) and
  `proba` (None for a model without `predict_proba`) has one column per class; `sample_weight` is the rows'
  weights from `set(sample_weight=)`, or None.
- Metrics are computed from the stored out-of-sample predictions, so nothing is retrained. A result the metric
  can't be computed for (ROC AUC without `predict_proba`) ranks last and never passes a filter.
- `filter_by()` without `top` / `at_least` / `at_most` returns the best result (all ties), refitted, as before.
<!-- --8<-- [end:metrics] -->

### Plots and the PDF / HTML reports
<!-- --8<-- [start:reports] -->

`save_report` draws every plot that applies to the run and puts all of them in the report. The sections are:

- an executive summary, the configuration and a dataset overview
- the model ranking and the spread of scores over configurations
- **classification**: metrics against the majority-class baseline, a confusion matrix per model (counts and
  row-normalized), per-class precision / recall / F1, ROC and precision-recall curves per model and per
  class, and a calibration diagram (binary)
- **regression**: R² / MAE / RMSE, actual vs predicted, residuals vs predicted, the residual distribution and
  a normal Q-Q plot, error by target range, and the error distribution across models
- per-fold scores (k-fold), hyper-parameter sensitivity and two-parameter heatmaps, and score against the
  number of features
- runtime per configuration and score against cost (with the Pareto front)
- feature importance for refitted models

Each plot comes with an explanation and the values it shows. A last section lists every plot that was
skipped (not applicable, or not measured, such as memory) or failed.

**HTML reports.** Every report (experiment, per-model, feature research) has a
`save_report(folder, report_format)` method; `report_format` is a `ReportFormat`
(`from fitfleet import ReportFormat`): `ReportFormat.pdf` (the default),
`ReportFormat.html` or `ReportFormat.dual` (both files). The HTML is the same report: the same sections and numbering, tables, plots,
explanations, appendix and execution log. Both formats are built from the same content, so they always
match. The HTML is one self-contained file: the plots are embedded, nothing is loaded from the network, so
you can open it in any browser, attach it to an email or archive it. It adds a table of contents, and when
printed it starts a new page wherever the PDF does. `ReportFormat.dual` draws the plots only once for
both files; the strings `"pdf"`, `"html"` and `"dual"` work too. `result.save_results(folder, ReportFormat.dual)`
saves the model with both reports. `save_report` returns the paths it wrote, PDF first.

**The HTML report is interactive**, with a little inline JavaScript (no network, no extra install):
- **Hover over a plot** for the exact value under the mouse: a bar's score, a configuration's rank, parameters
  and score, a fold of the cross-validation, a confusion-matrix cell, a point on the ROC curve with its
  threshold, an actual / predicted pair. The plots are the same images as in the PDF; the hover layer sits on top.
- **Click a column header** to sort any table (numbers as numbers; click again to reverse).
- **The leaderboard lists every configuration**, not only the top `report.top` (20) of the PDF: type in the
  filter box to find a model, parameter or value, "Show all" expands the list, and after `k_folds()` the
  "tied with #1 only" switch keeps the configurations statistically tied with #1 (marked with a blue edge).
- Without JavaScript the page still shows every table, row and plot; printing hides the controls.

**Save while training.** Pass `save=SaveSettings(...)` to `train_test_split`, `k_folds`, `leave_one_out` or
`leave_one_group_out` and each worker saves its configuration's fitted model and report the moment that
configuration finishes, so you can open the first results while the rest are still training:

```python
from fitfleet import ReportFormat, SaveSettings

results = run.k_folds(5, save=SaveSettings("out", ReportFormat.pdf))         # model + PDF report per configuration
results = run.train_test_split(0.8, save=SaveSettings("out", None))          # models only, no report
results = run.k_folds(5, save=SaveSettings("out", ReportFormat.html, model=False))  # HTML reports only
run.save_folder            # out/Classification_k_folds_<date>_<run id>/0001_SVC/, 0002_.../
results[0].saved_files     # the files written for this configuration (save_errors: what failed)
```

The saved model is the one `refit()` would give (k-fold: fitted on all rows), loadable with
`fitfleet.load`. Saving costs time: one extra fit per configuration for k-fold runs, plus the plots of
every report (`report_format=None` skips them). `report_format` is required: a `ReportFormat`
(or `"pdf"` / `"html"` / `"dual"`), or `None` for no report. With halving search only the last round is saved. A failed
save is logged and never stops the run.

**Plotting can never stop an experiment.** Each plot is drawn in its own error boundary
(SUCCESS / SKIPPED / FAILED, logged on the `fitfleet.visualization` logger). A failing plot, PDF or HTML report is logged as
a warning and never stops the run.

```python
viz = report.visualize()                  # every plot, without a PDF; never raises
print(viz.summary())                      # "21 generated, 3 skipped, 0 failed"
viz.save_images("out/plots")              # one PNG per generated plot
viz.failed, viz.skipped                   # records with the reason / traceback
best[0].save_report("out")                # per-model PDF report (confusion, ROC, residuals, importance, ...)
best[0].save_report("out", ReportFormat.html)  # the same per-model report as HTML
```

The research behind the choice of plots, the architecture, and how to add a plot type are in
[docs/visualization.md](https://github.com/shaizae/fitfleet/blob/master/docs/visualization.md).
<!-- --8<-- [end:reports] -->

## Feature research
<!-- --8<-- [start:feature-research] -->

A stand-alone class (no `Classification` / `Regression` run needed) to understand the features before
choosing them. The task is guessed from `y` (or pass `task="classification"` / `"regression"`).

```python
from fitfleet import FeatureResearch

research = FeatureResearch(X, y, cv=5, model=model)  # model: optional, default a random forest
research.missing_report()               # missing values per column
research.constant_features(0.99)        # constant / quasi-constant columns
research.cardinality()                  # distinct values; flags id-like columns
research.distribution_summary()         # skew, kurtosis, % IQR outliers
research.univariate_scores()            # F-test (+ Pearson / Spearman for regression)
research.mutual_information()           # also catches non-linear relations
research.single_feature_score()         # CV score of a model on each feature alone
research.leakage_check(0.98)            # features that alone score suspiciously high
research.correlation_matrix()           # feature x feature (Spearman by default)
research.high_correlation_pairs(0.9)    # `drop` = the less informative of each pair
research.vif()                          # multicollinearity
research.model_importance()             # feature_importances_ / |coef_|
research.permutation_importance()       # score drop on held-out folds, any model
research.random_probe()                 # does each feature beat pure-noise columns?
research.report()                       # one row per feature, every score + mean rank
X = X.drop(columns=research.recommend(probe=True).index)   # constant / id / missing / redundant / noise
research.save_report("reports")         # all of the above in one PDF, with charts
research.save_report("reports", ReportFormat.html)  # the same report as one HTML file (.dual: both)
```

`save_report` writes `feature_research_<date>.pdf` (`ReportFormat.html`: `.html`): overview and target balance, columns to drop and
possible leakage, the feature ranking, a permutation-importance chart (with the best noise column), data
quality, correlated pairs, VIF and a correlation heatmap. It trains the instance's `model` and reads its
thresholds from the instance: `research.correlation_threshold` (0.9), `research.missing_threshold` (0.5)
and `research.leakage_threshold` (0.98). The charts are also available on their own:
`research.plot_importance()`, `research.plot_correlation()`.

A feature is called `noise` only when it beats the random noise columns on neither permutation importance
nor mutual information: permutation importance alone under-rates correlated features (shuffling one
costs nothing while its twin is still there).

The data is kept like in a run: `research.features` is a `Features` object and `research.targets` a
`Target` (label-encoded for classification, `research.targets.classes` maps back). A step applied there,
e.g. `research.features.standard_scaler()`, is used by every method after it.

Every method returns a DataFrame or Series. The statistical methods use the numeric columns only, with
missing values filled by the median (`research.skipped` lists the others). The default model is a random
forest; pass any scikit-learn estimator instead.
<!-- --8<-- [end:feature-research] -->

## Sound when training is done
<!-- --8<-- [start:sound] -->

Pass `sound=` to hear when a run has finished. The sound plays once, when the object goes out of
scope (the end of its `with` block, or when it is garbage-collected), and only if at least one
training run finished.

```python
from fitfleet import Classification, FilteringCriteriaClassification, Sound

with Classification(sound=Sound.success) as run:   # or sound="success"
    run.set(X, y, models)
    run.k_folds(5)
    best = run.filter_by(FilteringCriteriaClassification.accuracy)
<!-- --8<-- [end:sound] -->

# the success sound plays here

Classification.play_sound(Sound.chime)              # play one any time (a static method)
```

| `Sound`   | What it sounds like                                              |
|-----------|------------------------------------------------------------------|
| `none`    | silent (the default)                                             |
| `ping`    | one soft bell note                                               |
| `double`  | two rising notes, a happy "ding-ding"                            |
| `chime`   | three bell notes ringing into a major chord                      |
| `success` | quick rising arpeggio ending on a bright chord: "it worked!"     |
| `sparkle` | a fast twinkling run up high, playful                            |
| `alarm`   | repeated high/low tone, hard to miss                             |
| `bell`    | the terminal bell only                                           |

The sounds are generated in code (soft bell-like tones), so there are no audio files or extra
dependencies. They play with `winsound` on Windows, `afplay` on macOS and `paplay` / `aplay` on Linux;
if none of these is available, the terminal bell rings instead. Playing a sound never raises an error.

## Use a trained model
<!-- --8<-- [start:saved-models] -->

```python
path = best[0].save_model("models")       # a .joblib file in models/
model = fitfleet.load(path)                # only load files you trust
model.predict(new_df)                     # picks the training columns by name; returns the original labels
model.predict_proba(new_df)               # DataFrame, one column per class
model.metrics, model.params, model.feature_columns, model.class_names
```

The saved model includes the run's scaling, polynomial features and feature subset, so pass raw rows.
Models saved before 0.2 (a bare estimator) still load.

Renamed in 0.2: `fetchers` -> `features`, `fetcher_selection()` -> `feature_selection()`,
`brut_force_features()` -> `brute_force_features()`. The old names were removed. Imports moved from
`external_classes` / `utils` / `results` into the `fitfleet` package.
<!-- --8<-- [end:saved-models] -->

## Usage notes
<!-- --8<-- [start:usage-notes] -->

- `train_test_split(ratio)`: `ratio` is the fraction of rows used for **training** (0.8 = 80% train).
- Scalers and polynomial features (`pipeline.features.standard_scaler()` etc.) are refitted on the
  training rows of every split, so test rows never leak into preprocessing.
- Classification uses stratified splits. All models in a run are scored on the same folds.
- k-folds shuffles the rows, so without a seed each run uses different folds and scores can change a
  little from run to run. Set `run.random_state = 0` (or `random_state` in `[run]`) for repeatable results.
- Results carry metrics and predictions only. `filter_by()` (or `refit(results)`) fits the chosen
  models; the fitted model is a scikit-learn `Pipeline` that takes raw rows.
- A configuration that raises while training doesn't stop the run: it is left out of the results, with a
  warning, and listed in `run.failed_configurations` (model, params, error). The run raises only if every
  configuration failed. `run.on_error = "raise"` stops at the first error instead.
- The worker pool is reused across runs on the same object. Use `with Classification() as c:` or
  call `c.close()` to stop the workers.
<!-- --8<-- [end:usage-notes] -->

## Tests
<!-- --8<-- [start:tests] -->

```
pytest                              # unit tests (load tests are skipped)
pytest --cov --cov-report=term      # + coverage; fails below the minimum in pyproject.toml (as CI does)
pytest --run-load -m load -s        # CPU load tests, a few minutes, prints a CPU timeline
python -m benchmarks.overhead       # what fitfleet costs on top of the fits (HIGGS data, pip install pyarrow)
python -m benchmarks.big_data higgs # RAM and time as the data grows to millions of rows
```

The live PostgreSQL test runs only when `FITFLEET_TEST_POSTGRES_URL` is set. `docker-compose.yml` starts a
throwaway database for it and can run the test in Docker:

```
docker compose run --rm --build tests   # database + tests/test_postgres.py, all in Docker
docker compose down
```

or only the database, with the tests from your own environment (install `.[postgres]` first):

```
docker compose up -d --wait
FITFLEET_TEST_POSTGRES_URL=postgresql://postgres:pw@localhost:55432/postgres pytest tests/test_postgres.py
docker compose down
```
<!-- --8<-- [end:tests] -->

## Changes

What changed in each version, including breaking changes: [CHANGELOG.md](https://github.com/shaizae/fitfleet/blob/master/CHANGELOG.md).

## License

MIT - see [LICENSE](https://github.com/shaizae/fitfleet/blob/master/LICENSE).
