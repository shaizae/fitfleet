"""fitfleet - a short tour of every feature.

    python example.py                  # run every example
    python example.py basics search    # run only some

Output (reports, plots, CSV, logs, models) goes into ./reports.
The Postgres example runs only when FITFLEET_POSTGRES_URL is set
(`docker compose up -d --wait` starts a database at postgresql://postgres:pw@localhost:55432/postgres).
"""
import importlib.util
import os
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes, load_iris
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import fitfleet
from fitfleet import (Classification, ExecutionLog, ExecutionTracker, FeatureResearch, FilteringCriteriaClassification,
                      FilteringCriteriaRegression, Regression, ReportFormat, SaveSettings, Sound, integers,
                      loguniform)

OUT = Path("reports")


# ------------------------------------------------------------------ data
def flowers():
    """150 iris flowers, 4 numeric features, 3 species (classification)."""
    d = load_iris()
    return pd.DataFrame(d.data, columns=d.feature_names), pd.Series(d.target_names[d.target])


def patients():
    """442 diabetes patients, 10 numeric features, disease progression (regression)."""
    d = load_diabetes()
    return pd.DataFrame(d.data, columns=d.feature_names), pd.Series(d.target)


def customers(n=500, seed=0):
    """Mixed data: category, ordered category, yes/no, date, free text, missing values; several rows per
    customer (the groups). Target: did the customer renew?"""
    rng = np.random.default_rng(seed)
    customer = rng.integers(0, 80, n)
    plan = rng.choice(["basic", "pro", "team"], n).astype(object)
    plan[rng.random(n) < 0.08] = None
    age = rng.normal(40, 12, n).round()
    age[rng.random(n) < 0.1] = np.nan
    happy = rng.random(n) < 0.5
    note = np.where(happy, "really happy with the service", "slow support and many problems")
    X = pd.DataFrame({
        "city": rng.choice(["Paris", "Rome", "Oslo", "Lima"], n),
        "plan": plan,
        "support": rng.choice(["low", "medium", "high"], n),
        "has_card": rng.random(n) < 0.6,
        "signup": pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 730, n), unit="D"),
        "age": age,
        "note": [f"{t} {rng.choice(['so far', 'overall', 'honestly', ''])}".strip() for t in note],
    })
    score = 1.2 * (plan == "pro") + 0.8 * X.has_card + 1.0 * happy + rng.normal(0, 0.7, n)
    return X, pd.Series(np.where(score > 1.2, "renewed", "left")), pd.Series(customer)


# ------------------------------------------------------------------ 1. basics
def basics():
    """set -> scale -> train -> keep the best -> save / load / predict."""
    with Classification(sound=Sound.success) as run:  # sound plays when the `with` ends
        run.random_state = 0  # repeatable folds
        run.set(*flowers(), [RandomForestClassifier(), DecisionTreeClassifier(), SVC(probability=True)])
        run.features.min_max_scaler()  # fitted on training rows only
        run.train_test_split(0.8)  # 80% train / 20% test
        run.k_folds(5)
        run.leave_one_out()
        best = run.filter_by(FilteringCriteriaClassification.accuracy)  # refitted, ready to use
        print(best[0])
        best[0].save_results(OUT)  # model + PDF report

        path = best[0].save_model(OUT / "models")
        model = fitfleet.load(path)  # takes raw rows, returns the original labels
        X, _ = flowers()
        print(model.predict(X.head(3)), model.predict_proba(X.head(3)).round(2), model.metrics, sep="\n")

    with Regression() as run:
        run.set(*patients(), [Ridge(), RandomForestRegressor(random_state=0)])
        run.features.standard_scaler()
        run.features.polynomial_features(degree=2)
        run.k_folds(5)
        print(run.filter_by(FilteringCriteriaRegression.rmse)[0])  # rmse / mae / mse: lower, r2: higher


# ------------------------------------------------------------------ 2. search
def search():
    """Feature subsets x hyper-parameters, and smarter strategies than trying everything."""
    Classification.process_limit(4)  # at most 4 worker processes
    with Classification() as run:
        run.random_state = 0
        run.set(*flowers(), [RandomForestClassifier(random_state=0), SVC()])
        run.features.min_max_scaler()  # chi2 needs values >= 0
        run.set_hyper_parameters({"n_estimators": [20, 50], "C": [0.1, 1, 10]})  # each goes to the models that have it

        run.feature_selection(chi2, [2, 3])  # best 2 and best 3 features
        run.k_folds(5)
        chosen = run.filter_by(FilteringCriteriaClassification.accuracy, refit=False)[0]
        print("chi2 chose:", chosen.feature_names())  # the column names; None = every column
        run.brute_force_features()  # every subset
        run.search("random", n_iter=10)  # ... but only 10 random combinations
        run.k_folds(5)
        run.search("halving", factor=3)  # successive halving on growing row counts
        run.k_folds(3)
        print(run.search_log)

        # ranges instead of lists: random / halving (with n_iter) and optuna draw from them
        run.set_hyper_parameters({"n_estimators": integers(10, 80), "C": loguniform(1e-2, 1e2)})
        if importlib.util.find_spec("optuna"):  # pip install "fitfleet[optuna]"
            run.search("optuna", n_iter=20, pruner="halving")  # Bayesian optimization, weak ones stopped early
            run.k_folds(5)
            print(run.search_log)
            print("optuna's best trial:", run.study.best_params)
        else:
            run.search("random", n_iter=10)
            run.k_folds(5)
        run.set_hyper_parameters({"n_estimators": [20, 50], "C": [0.1, 1, 10]})

        run.search("grid")
        run.forward_selection(max_features=3, tol=0.001)  # greedy instead of brute force
        run.k_folds(5)
        print("forward selection kept", run.filter_by(FilteringCriteriaClassification.f1, refit=False)[0].features_text())
        run.backward_elimination(min_features=2)
        run.k_folds(5)
        best = run.filter_by(FilteringCriteriaClassification.f1)[0]
        print(best)
        print("features:", best.features_text())  # also the "features" row of best.save_report()
        report = run.experiment_report("f1")
        print(report.leaderboard_table(top=5))  # every configuration with the features it used
        # the same in the reports: a "features" column in the experiment report's top-configurations
        # table, and a "features" row in the Executive Summary of the best model's own report
        print(report.save_report(OUT / "feature_selection", ReportFormat.dual))
        print(best.save_report(OUT / "feature_selection", ReportFormat.dual))


# ------------------------------------------------------------------ 3. mixed data
def mixed():
    """Categories, ordered categories, dates, text and missing values - no preparation needed."""
    X, y, _ = customers()
    with Classification() as run:
        run.random_state = 0
        run.set(X, y, [LogisticRegression(max_iter=1000), RandomForestClassifier(random_state=0),
                       HistGradientBoostingClassifier(random_state=0)],
                ordinal={"support": ["low", "medium", "high"]},
                text=["note"])  # kinds are detected; declare to override
        print(run.features.schema.describe())  # what was detected per column
        run.features.standard_scaler()  # number columns only
        run.set_hyper_parameters({"categorical_encoding": ["onehot", "target"]})  # compare encodings
        run.k_folds(5)
        model = run.filter_by(FilteringCriteriaClassification.accuracy)[0].to_model()
        new = pd.DataFrame(
            {"city": ["Berlin"], "plan": ["gold"], "support": ["high"], "has_card": [True],  # unseen values
             "signup": pd.to_datetime(["2025-03-01"]), "age": [None], "note": ["really happy overall"]})
        print("new customer:", model.predict(new))


# ------------------------------------------------------------------ 4. groups
def groups():
    """Rows of one customer never end up on both sides of a split."""
    X, y, customer = customers()
    with Classification() as run:
        run.set(X, y, [LogisticRegression(max_iter=1000)], groups=customer)  # one group label per row
        run.features.standard_scaler()
        print(run.n_groups, "groups; first rows:", run.groups[:3])
        run.k_folds(5)  # StratifiedGroupKFold
        run.train_test_split(0.8)  # 80% of the groups train
        print(len(run.leave_one_group_out()[0].fold_sizes), "folds, one per customer")


# ------------------------------------------------------------------ 5. reports
def reports():
    """The experiment report (every configuration) and per-model reports, as PDF and/or HTML."""
    with Classification() as run:
        run.random_state = 0
        run.set(*flowers(), [RandomForestClassifier(random_state=0), SVC(probability=True, random_state=0)])
        run.set_hyper_parameters({"C": [0.1, 1]})
        run.k_folds(5)
        best = run.filter_by(FilteringCriteriaClassification.accuracy)

        report = run.experiment_report()  # or experiment_report("f1")
        print(report)
        print(report.leaderboard.head(), report.summary, report.best, report.extra_metrics_table(), sep="\n")
        report.save_csv(OUT)
        print(report.save_report(OUT, ReportFormat.dual))  # PDF + HTML from one rendering
        report.roc_curves()
        viz = report.visualize()  # every plot, without a report; never raises
        print(viz.summary())
        viz.save_images(OUT / "plots")

        print(best[0].fold_metrics(), best[0].extra_metrics, best[0].evaluation_rows(), sep="\n")
        best[0].save_report(OUT, ReportFormat.html)


# ------------------------------------------------------------------ 6. save while training
def save_while_training():
    """Each configuration's model and report are saved the moment it finishes."""
    with Classification() as run:
        run.set(*flowers(), [RandomForestClassifier(random_state=0), SVC()])
        results = run.k_folds(5, save=SaveSettings(OUT / "live", ReportFormat.pdf))
        run.train_test_split(0.8, save=SaveSettings(OUT / "live", None))  # models only
        run.train_test_split(0.8, save=SaveSettings(OUT / "live", ReportFormat.html, model=False))  # reports only
        print(run.save_folder, [p.name for p in results[0].saved_files], results[0].save_errors)


# ------------------------------------------------------------------ 7. feature research
def research():
    """Understand the features before choosing them."""
    X, y = patients()
    r = FeatureResearch(X, y, cv=5, random_state=0, model=RandomForestRegressor(random_state=0))
    for table in (r.missing_report(), r.constant_features(0.99), r.cardinality(), r.distribution_summary(),
                  r.univariate_scores(), r.mutual_information(), r.single_feature_score(), r.leakage_check(0.98),
                  r.high_correlation_pairs(0.9), r.vif(), r.model_importance(), r.permutation_importance(),
                  r.random_probe(), r.report()):
        print(table, "\n")
    drop = r.recommend(probe=True)  # columns to drop, with the reason
    print(drop)
    r.save_report(OUT, ReportFormat.dual)


# ------------------------------------------------------------------ 8. execution logs
def logs():
    """Every run is tracked; wrap your own code in an ExecutionTracker too."""
    folder = OUT / "logs"
    with Classification(log_dir=folder) as run:
        run.set(*flowers(), [DecisionTreeClassifier(random_state=0)])
        run.k_folds(5)
        print(run.execution_log, run.save_pdf_log, run.save_html_log, run.save_json_log, sep="\n")

    try:
        with ExecutionTracker("Nightly retrain", output_dir=folder) as tracker:
            tracker.plan("Load", "Train", "Validate", "Publish")
            with tracker.track("Load") as step:
                X, y = flowers()
                step.annotate(rows=len(X))
            with tracker.track("Train"), Classification() as run:  # the run's stages nest under "Train"
                run.set(X, y, [DecisionTreeClassifier(random_state=0)])
                run.k_folds(5)
            with tracker.track("Validate"):
                raise ValueError("accuracy below threshold")  # FAILED; "Publish" becomes SKIPPED
    except ValueError:
        pass

    log = ExecutionLog.load(folder / f"execution_{tracker.execution_id}.json")  # or the whole folder
    print([stage.stage_name for stage in log.filter(status="fail")], log.find("Validate").reason)


# ------------------------------------------------------------------ 9. PostgreSQL
def postgres():
    """Features and target from two SQL queries (pip install "fitfleet[postgres]")."""
    url = os.environ.get("FITFLEET_POSTGRES_URL")
    if not url:
        return print("skipped: set FITFLEET_POSTGRES_URL")
    import psycopg

    X, y = flowers()
    table = f"flowers_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(f"CREATE TABLE {table} (id int, a float8, b float8, c float8, d float8, species text)")
        conn.cursor().executemany(f"INSERT INTO {table} VALUES (%s, %s, %s, %s, %s, %s)",
                                  [(i, *map(float, r), s) for i, (r, s) in enumerate(zip(X.to_numpy(), y))])
    try:
        with Classification(sound=Sound.chime) as run:          # plays when the `with` ends
            run.postgres_set(url, f"SELECT a, b, c, d FROM {table} ORDER BY id",
                             f"SELECT species FROM {table} ORDER BY id", [LogisticRegression(max_iter=1000)])
            # after postgres_set it is a normal run: every validation works
            run.train_test_split(0.8)
            print(run.filter_by(FilteringCriteriaClassification.accuracy)[0])
            run.k_folds(5)
            print(run.filter_by(FilteringCriteriaClassification.accuracy)[0])
            run.leave_one_out()
            print(run.filter_by(FilteringCriteriaClassification.accuracy)[0])
    finally:
        with psycopg.connect(url, autocommit=True) as conn:
            conn.execute(f"DROP TABLE {table}")


EXAMPLES = {f.__name__: f for f in
            (basics, search, mixed, groups, reports, save_while_training, research, logs, postgres)}

if __name__ == "__main__":  # required on Windows: the workers re-import this file
    for name in sys.argv[1:] or EXAMPLES:
        print(f"\n===== {name} =====")
        EXAMPLES[name]()
