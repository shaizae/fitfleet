"""Stress test on real, large datasets: how much RAM and time fitfleet needs as the data grows.

Run from the repo root:
    python -m benchmarks.big_data higgs                          # 1M, 2M, 5M, 11M rows
    python -m benchmarks.big_data higgs --rows 500000 --scenario grid
    python -m benchmarks.big_data higgs --scenario stress        # every core, 70 tasks per size
    python -m benchmarks.big_data taxi --months 2024-01 2024-02

Both need pyarrow (pip install pyarrow).

Datasets (downloaded once into ./data, which git ignores):
    higgs  UCI HIGGS: 11M rows x 28 numeric features, 2 classes (classification). 2.1 GB download
           (~10 min); read once into a 2.5 GB .npy cache.
    taxi   NYC Yellow Taxi trips, one parquet file per month (~3M rows each): trip duration
           in minutes (regression) from a date, categorical zones, payment type, distance...

RAM is sampled every 0.2 s while a run is going:
    system_used_gb   growth of the whole machine's used memory over the baseline taken before the run.
                     This is the honest number: shared memory counts once.
    tree_rss_gb      the sum of the resident memory of this process and its workers. Shared memory pages
                     are counted in each process that touched them, so this overstates real use.
If free memory drops below --min-free-gb the workers are killed and the run is reported as stopped,
so a test that is too big doesn't push Windows into swapping until it freezes.
"""
import argparse
import os
import shutil
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import psutil
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from fitfleet import Classification, Regression

DATA = Path(__file__).resolve().parent.parent / "data"
GB = 2 ** 30
# The UCI original (archive.ics.uci.edu, dataset 280) downloads at ~0.4 MB/s; this copy at ~4 MB/s. It has
# the same 11,000,000 rows (10.5M train + 500k test) with every column standardized (mean 0, std 1): the
# same size in memory, the same scores for tree models.
HIGGS_URL = "https://huggingface.co/datasets/jxie/higgs/resolve/main/data"
HIGGS_FILES = ["train-00000-of-00005-72c7f0393dc7600e", "train-00001-of-00005-a8c4127747a73cd7",
               "train-00002-of-00005-084937299d5ac0ac", "train-00003-of-00005-ad8bd8bb815e7633",
               "train-00004-of-00005-a150f4babddbe79b", "test-00000-of-00001-f08b6fa457b24f19"]
TAXI_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{month}.parquet"
HIGGS_COLUMNS = ["lepton_pt", "lepton_eta", "lepton_phi", "missing_energy_magnitude", "missing_energy_phi",
                 "jet1_pt", "jet1_eta", "jet1_phi", "jet1_btag", "jet2_pt", "jet2_eta", "jet2_phi", "jet2_btag",
                 "jet3_pt", "jet3_eta", "jet3_phi", "jet3_btag", "jet4_pt", "jet4_eta", "jet4_phi", "jet4_btag",
                 "m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb"]


# ------------------------------------------------------------------ download / load
def download(url: str, path: Path):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    print(f"downloading {url} -> {path}", flush=True)
    with urllib.request.urlopen(url) as response, open(part, "wb") as out:
        shutil.copyfileobj(response, out, length=8 * 2 ** 20)
    part.replace(path)
    return path


def load_higgs(rows: int) -> tuple[pd.DataFrame, np.ndarray]:
    """The first `rows` rows. The parquet files are read once into a .npy cache (memory-mapped afterwards)."""
    cache = DATA / "higgs" / "higgs.npy"
    if not cache.exists():
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        paths = [download(f"{HIGGS_URL}/{name}.parquet", DATA / "higgs" / f"{name}.parquet") for name in HIGGS_FILES]
        total = sum(pq.ParquetFile(path).metadata.num_rows for path in paths)
        print(f"building the {total:,}-row cache once...", flush=True)
        out = np.lib.format.open_memmap(cache.with_suffix(".part.npy"), mode="w+", dtype=np.float64,
                                        shape=(total, 1 + len(HIGGS_COLUMNS)))
        start = 0
        for path in paths:  # one file at a time, so building the cache needs ~0.5 GB, not 2.5 GB
            table = pq.read_table(path)
            n = table.num_rows
            out[start:start + n, 0] = table["label"].to_numpy()
            out[start:start + n, 1:] = pc.list_flatten(table["inputs"]).to_numpy().reshape(n, len(HIGGS_COLUMNS))
            start += n
            del table
        out.flush()
        del out
        cache.with_suffix(".part.npy").replace(cache)
    table = np.load(cache, mmap_mode="r")
    part = np.array(table[:rows])  # a real copy of only the rows asked for
    return pd.DataFrame(part[:, 1:], columns=HIGGS_COLUMNS, copy=False), part[:, 0].astype(np.int8)


def load_taxi(months: list[str], rows: int | None) -> tuple[pd.DataFrame, np.ndarray]:
    try:
        import pyarrow  # noqa: F401  (pandas.read_parquet needs it)
    except ImportError:
        sys.exit("the taxi dataset needs pyarrow:  pip install pyarrow")
    keep = ["VendorID", "tpep_pickup_datetime", "tpep_dropoff_datetime", "passenger_count", "trip_distance",
            "RatecodeID", "store_and_fwd_flag", "PULocationID", "DOLocationID", "payment_type"]
    frames = []
    for month in months:
        path = download(TAXI_URL.format(month=month), DATA / "taxi" / f"yellow_tripdata_{month}.parquet")
        frames.append(pd.read_parquet(path, columns=keep))
    df = pd.concat(frames, ignore_index=True)
    del frames
    minutes = (df.pop("tpep_dropoff_datetime") - df["tpep_pickup_datetime"]).dt.total_seconds() / 60
    good = (minutes > 1) & (minutes < 180) & (df["trip_distance"] > 0) & (df["trip_distance"] < 100)
    df, minutes = df[good].reset_index(drop=True), minutes[good].to_numpy()
    if rows is not None and rows < len(df):
        df, minutes = df.iloc[:rows].reset_index(drop=True), minutes[:rows]
    for column in ["VendorID", "RatecodeID", "PULocationID", "DOLocationID", "payment_type"]:
        df[column] = df[column].astype("Int64").astype(str).astype("category")  # codes, not quantities
    return df, minutes


# ------------------------------------------------------------------ RAM / CPU monitor
class RamMonitor:
    """Samples memory and CPU in a thread; kills the workers if free memory falls below min_free_gb."""

    def __init__(self, min_free_gb: float, interval: float = 0.2):
        self.min_free, self.interval = min_free_gb * GB, interval
        self.me = psutil.Process()
        self.stopped_for_ram = False

    def __enter__(self):
        self.base_used = psutil.virtual_memory().used
        self.peak_used = self.peak_tree = 0
        self.peak_workers = 0
        self.cpu_samples = []
        psutil.cpu_percent()  # the first call only starts the measurement
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        return False

    def _run(self):
        while not self._stop.is_set():
            vm = psutil.virtual_memory()
            self.peak_used = max(self.peak_used, vm.used - self.base_used)
            children = self.me.children(recursive=True)
            tree = self.me.memory_info().rss
            for child in children:
                try:
                    tree += child.memory_info().rss
                except psutil.Error:
                    pass
            self.peak_tree = max(self.peak_tree, tree)
            self.peak_workers = max(self.peak_workers, len(children))
            self.cpu_samples.append(psutil.cpu_percent())  # whole machine, % of all logical CPUs
            if vm.available < self.min_free and not self.stopped_for_ram:
                self.stopped_for_ram = True
                print(f"\n!! only {vm.available / GB:.1f} GB free: killing the workers", flush=True)
                for child in children:
                    try:
                        child.kill()
                    except psutil.Error:
                        pass
            self._stop.wait(self.interval)

    def busy_cores(self) -> tuple[float, float]:
        """(average, peak) number of logical CPUs busy during the run."""
        if not self.cpu_samples:
            return 0.0, 0.0
        cores = os.cpu_count() or 1
        return float(np.mean(self.cpu_samples)) * cores / 100, max(self.cpu_samples) * cores / 100


# ------------------------------------------------------------------ scenarios
# each key applies to the models that have that parameter (HistGradientBoosting 6, RandomForest 3,
# DecisionTree 3, LogisticRegression / Ridge 2 = 14 configurations). From scikit-learn 1.10 "alpha"
# (= 1/C) is LogisticRegression's strength too and its "C" is deprecated, so "C" only before 1.10.
STRESS_GRID = {"max_depth": [6, 10, 14], "learning_rate": [0.05, 0.1], "alpha": [0.1, 1.0]}
if "alpha" not in LogisticRegression().get_params():
    STRESS_GRID["C"] = [0.1, 1.0]


def run_scenario(name: str, run: Classification | Regression):
    if name == "kfold":  # 3 different models, every feature, 3 folds
        run.k_folds(3)
    elif name == "grid":  # one model, 8 hyper-parameter combinations, 3 folds
        run.set_hyper_parameters({"max_iter": [100, 200], "learning_rate": [0.05, 0.1],
                                  "max_leaf_nodes": [31, 63]})
        run.k_folds(3)
    elif name == "stress":  # 4 models, 14 configurations x 5 folds = 70 tasks: every core busy, several times over
        run.set_hyper_parameters(STRESS_GRID)
        run.k_folds(5)
    elif name == "forward":  # greedy feature search: many fits on growing column subsets
        run.forward_selection(max_features=6)
        run.train_test_split(0.8)
    else:
        raise ValueError(name)


def higgs_models(name: str):
    if name == "stress":
        return [HistGradientBoostingClassifier(random_state=0), LogisticRegression(max_iter=300),
                RandomForestClassifier(n_estimators=20, random_state=0), DecisionTreeClassifier(random_state=0)]
    if name == "kfold":
        return [HistGradientBoostingClassifier(random_state=0), LogisticRegression(max_iter=300),
                RandomForestClassifier(n_estimators=30, max_depth=12, n_jobs=1, random_state=0)]
    return [HistGradientBoostingClassifier(random_state=0)]


def taxi_models(name: str):
    if name == "stress":
        return [HistGradientBoostingRegressor(random_state=0), Ridge(),
                RandomForestRegressor(n_estimators=20, random_state=0), DecisionTreeRegressor(random_state=0)]
    if name == "kfold":
        return [HistGradientBoostingRegressor(random_state=0), Ridge()]
    return [HistGradientBoostingRegressor(random_state=0)]


def run_one(dataset: str, scenario: str, rows: int | None, months: list[str], min_free_gb: float) -> dict:
    t = time.perf_counter()
    X, y = load_higgs(rows) if dataset == "higgs" else load_taxi(months, rows)
    load_s = time.perf_counter() - t
    data_gb = (X.memory_usage(deep=True).sum() + y.nbytes) / GB
    print(f"\n== {dataset} {scenario}: {len(X):,} rows x {X.shape[1]} columns, {data_gb:.2f} GB in pandas "
          f"(loaded in {load_s:.0f} s)", flush=True)
    task = Classification if dataset == "higgs" else Regression
    models = higgs_models(scenario) if dataset == "higgs" else taxi_models(scenario)
    row = dict(dataset=dataset, scenario=scenario, rows=len(X), data_gb=data_gb)
    with RamMonitor(min_free_gb) as ram:
        t = time.perf_counter()
        error = None
        try:
            with task() as run:
                if dataset == "taxi":
                    run.set(X, y, models, datetime=["tpep_pickup_datetime"])
                else:
                    run.set(X, y, models)
                del X, y  # fitfleet holds what it needs; drop our copy so it doesn't count twice
                run_scenario(scenario, run)
                n_results = len(run.results)
                best = run.filter_by(top=1, refit=False)[0]
        except Exception as e:  # a killed worker surfaces here
            error = f"{type(e).__name__}: {e}"
        seconds = time.perf_counter() - t
    avg_cores, peak_cores = ram.busy_cores()
    row.update(seconds=seconds, system_used_gb=ram.peak_used / GB, tree_rss_gb=ram.peak_tree / GB,
               workers=ram.peak_workers, avg_busy_cores=avg_cores, peak_busy_cores=peak_cores,
               status="stopped: low RAM" if ram.stopped_for_ram else ("error" if error else "ok"))
    if error:
        print(f"   {error}", flush=True)
    else:
        print(f"   {n_results} results; best:\n{best}", flush=True)
    print(f"   {seconds:.0f} s, peak +{row['system_used_gb']:.2f} GB system, {row['tree_rss_gb']:.2f} GB "
          f"summed RSS over {row['workers']} processes; {avg_cores:.1f} cores busy on average "
          f"(peak {peak_cores:.1f} of {os.cpu_count()})", flush=True)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=["higgs", "taxi"])
    p.add_argument("--rows", type=float, nargs="*", help="row counts to run, smallest first "
                   "(higgs default: 1e6 2e6 5e6 11e6; taxi default: every row of the months)")
    p.add_argument("--months", nargs="*", default=["2024-01"], help="taxi: YYYY-MM months to load")
    p.add_argument("--scenario", nargs="*", default=["kfold"], choices=["kfold", "grid", "forward", "stress"])
    p.add_argument("--workers", type=int, help="worker processes (default: every logical CPU for stress, "
                   "otherwise fitfleet's default of half)")
    p.add_argument("--min-free-gb", type=float, default=2.0, help="stop a run when free RAM falls below this")
    a = p.parse_args()
    if a.workers or "stress" in a.scenario:
        Classification.process_limit(a.workers or os.cpu_count() or 1)
    sizes = a.rows or ([1e6, 2e6, 5e6, 11e6] if a.dataset == "higgs" else [None])
    vm = psutil.virtual_memory()
    print(f"cpus={os.cpu_count()} workers={Classification._process_limit} "
          f"RAM {vm.total / GB:.1f} GB ({vm.available / GB:.1f} GB free)")
    rows = []
    for size in sizes:
        for scenario in a.scenario:
            rows.append(run_one(a.dataset, scenario, int(size) if size else None, a.months, a.min_free_gb))
            if rows[-1]["status"] != "ok":
                break
        if rows[-1]["status"] != "ok":
            print("stopping: the last run did not finish")
            break
    print("\n" + pd.DataFrame(rows).to_string(index=False, float_format="%.2f"))
