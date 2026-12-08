"""How much fitfleet itself costs, on top of the model fitting it runs.

Run from the repo root:
    python -m benchmarks.overhead                    # HIGGS, 200k and 1M rows, every logical CPU
    python -m benchmarks.overhead --rows 2e6 --workers 8

The same 14 configurations x 5 folds (the big_data "stress" scenario) are run three ways on the same rows:
    fitfleet/unsplit  Classification() with split_folds=False: one task = one configuration, its 5 folds in turn
    fitfleet       the default: too few configurations for the workers, so one task = one fold
    joblib/config  plain scikit-learn in a joblib pool, the same tasks: the work without the package
    joblib/fold    plain scikit-learn, one task = one fit (70 tasks): what finer tasks would give

    fitfleet/unsplit - joblib/config = what the package adds (shared memory, metrics, results, pool)
    fitfleet - joblib/fold           = the same, with one task per fold
    joblib/config - joblib/fold      = what one-task-per-configuration costs in idle cores
    compute_s                       = the sum of every fit (+ predict) measured by joblib/fold
    ideal_s = max(compute_s / workers, slowest config): no schedule of config tasks can beat it
Every variant starts a fresh pool, so each pays its own process start-up.
The fitfleet parent process is also profiled (cProfile): its top functions show where the time
outside the workers goes. Needs the HIGGS data of benchmarks.big_data (downloaded on first use).
"""
import argparse
import cProfile
import io
import os
import pstats
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from joblib.externals.loky import get_reusable_executor
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from threadpoolctl import threadpool_limits

from benchmarks.big_data import GB, STRESS_GRID, RamMonitor, higgs_models, load_higgs
from fitfleet import Classification

FOLDS = 5


def configurations() -> list:
    """Every model x hyper-parameter combination, as fitfleet builds them: a key applies to the
    models that have that parameter."""
    out = []
    for model in higgs_models("stress"):
        own = {k: v for k, v in STRESS_GRID.items() if k in model.get_params()}
        for params in ParameterGrid(own) if own else [{}]:
            out.append(clone(model).set_params(**params))
    return out


def _fit_folds(model, X, y, folds):
    """One task: fit + predict + predict_proba on each (train, test) of `folds`; returns
    [(config time, fold times)]."""
    with threadpool_limits(1):
        times = []
        for train, test in folds:
            t = time.perf_counter()
            m = clone(model).fit(X[train], y[train])
            m.predict(X[test])
            if hasattr(m, "predict_proba"):
                m.predict_proba(X[test])
            times.append(time.perf_counter() - t)
        return times


def run_joblib(X, y, configs, workers, per_fold: bool, min_free_gb: float) -> tuple[dict, list]:
    folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=0).split(X, y))
    if per_fold:
        jobs = [delayed(_fit_folds)(m, X, y, [f]) for m in configs for f in folds]
    else:
        jobs = [delayed(_fit_folds)(m, X, y, folds) for m in configs]
    get_reusable_executor().shutdown(wait=True)  # a cold pool, as fitfleet starts one per run
    with RamMonitor(min_free_gb) as ram:
        t = time.perf_counter()
        # loky memory-maps X for the workers (like fitfleet's shared memory): no copy per task
        out = Parallel(n_jobs=workers, backend="loky", max_nbytes="1M")(jobs)
        seconds = time.perf_counter() - t
    if per_fold:  # back to [config][fold]
        out = [[t for task in out[i * FOLDS:(i + 1) * FOLDS] for t in task] for i in range(len(configs))]
    return _row("joblib/fold" if per_fold else "joblib/config", seconds, ram), out


def run_fitfleet(X, y, workers, min_free_gb: float, profile: bool, split: bool = True) -> tuple[dict, str]:
    Classification.process_limit(workers)
    profiler = cProfile.Profile() if profile else None
    phases = {}
    with RamMonitor(min_free_gb) as ram:
        t0 = time.perf_counter()
        with Classification() as run:
            run.split_folds = split
            if profiler:
                profiler.enable()
            t = time.perf_counter()
            run.set(pd.DataFrame(X, copy=False), y, higgs_models("stress"))
            run.set_hyper_parameters(STRESS_GRID)
            phases["set_s"] = time.perf_counter() - t
            t = time.perf_counter()
            run.k_folds(FOLDS)
            phases["k_folds_s"] = time.perf_counter() - t
            t = time.perf_counter()
            run.filter_by(top=1, refit=False)
            phases["filter_s"] = time.perf_counter() - t
            if profiler:
                profiler.disable()
            fit_times = [r.fit_time for r in run.results]
            t = time.perf_counter()
        phases["close_s"] = time.perf_counter() - t  # pool shutdown
        seconds = time.perf_counter() - t0
    row = _row("fitfleet" if split else "fitfleet/unsplit", seconds, ram)
    row.update(phases, worker_fit_s=float(np.sum(fit_times)))
    top = ""
    if profiler:
        buf = io.StringIO()
        pstats.Stats(profiler, stream=buf).sort_stats("cumulative").print_stats(25)
        top = buf.getvalue()
    return row, top


def _row(name, seconds, ram) -> dict:
    avg, peak = ram.busy_cores()
    return dict(variant=name, seconds=seconds, system_used_gb=ram.peak_used / GB, avg_busy_cores=avg,
                peak_busy_cores=peak, status="stopped: low RAM" if ram.stopped_for_ram else "ok")


def main(rows: int, workers: int, min_free_gb: float, profile_path) -> pd.DataFrame:
    X_frame, y = load_higgs(rows)
    X = X_frame.to_numpy()
    del X_frame
    configs = configurations()
    print(f"\n=== {rows:,} rows, {len(configs)} configurations x {FOLDS} folds, {workers} workers", flush=True)

    out = []
    row, per_fold_times = run_joblib(X, y, configs, workers, per_fold=True, min_free_gb=min_free_gb)
    out.append(row)
    print(f"   joblib/fold    {row['seconds']:7.1f} s", flush=True)
    row, _ = run_joblib(X, y, configs, workers, per_fold=False, min_free_gb=min_free_gb)
    out.append(row)
    print(f"   joblib/config  {row['seconds']:7.1f} s", flush=True)
    get_reusable_executor().shutdown(wait=True)
    row, _ = run_fitfleet(X, y, workers, min_free_gb, profile=False, split=False)
    out.append(row)
    print(f"   fitfleet/unsplit {row['seconds']:5.1f} s", flush=True)
    row, top = run_fitfleet(X, y, workers, min_free_gb, profile=profile_path is not None)
    out.append(row)
    print(f"   fitfleet       {row['seconds']:7.1f} s  (set {row['set_s']:.1f}, k_folds {row['k_folds_s']:.1f}, "
          f"filter {row['filter_s']:.1f}, close {row['close_s']:.1f})", flush=True)
    if top:
        profile_path.write_text(top)

    config_times = [sum(t) for t in per_fold_times]
    compute = sum(config_times)
    ideal = max(compute / workers, max(config_times))
    table = pd.DataFrame(out)
    table.insert(0, "rows", rows)
    base = table.loc[table.variant == "joblib/config", "seconds"].iloc[0]
    table["vs_joblib_config"] = table["seconds"] / base
    table["compute_s"], table["ideal_s"] = compute, ideal
    slowest = int(np.argmax(config_times))
    print(f"   compute {compute:.0f} s over {workers} workers -> ideal {ideal:.0f} s; slowest config "
          f"{type(configs[slowest]).__name__}({configs[slowest].get_params().get('max_depth')}) "
          f"{config_times[slowest]:.0f} s", flush=True)
    return table


if __name__ == "__main__":
    from pathlib import Path
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=float, nargs="*", default=[2e5, 1e6])
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--min-free-gb", type=float, default=2.0)
    p.add_argument("--profile", type=Path, help="write the fitfleet parent's cProfile here (largest row count)")
    a = p.parse_args()
    tables = []
    for i, n in enumerate(a.rows):
        last = i == len(a.rows) - 1
        tables.append(main(int(n), a.workers, a.min_free_gb, a.profile if last else None))
    pd.set_option("display.width", 200)
    print("\n" + pd.concat(tables).to_string(index=False, float_format="%.2f"))
