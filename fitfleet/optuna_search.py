"""search("optuna"): Optuna proposes the configurations, fitfleet's process pool trains them.

Each batch, Optuna is asked for `batch` trials (default: one per worker process), the pool trains
them in one go, and their scores are told back, so the next batch is chosen knowing them. A trial
chooses the model, the feature subset and each hyper-parameter of that model: a list is a
categorical choice, a range (fitfleet.distributions) is searched as a number.

With a pruner, a batch is trained in rungs: first on min_rows rows, then factor x more, ..., the
last rung on every row. After each rung a trial reports its score and the pruner (successive
halving or hyperband, comparing it with every trial that reached that rung) may stop it. Every
trial is trained on the same rows at a given rung, so their scores compare fairly. Only trials
that reach the last rung are results: like every other strategy, they were scored on every row.

A trial that repeats a configuration already scored gets that score without training again.
"""
from __future__ import annotations

import json
import math
import warnings
from typing import TYPE_CHECKING, Callable

from fitfleet.search import Candidate, CandidateSpace, Evaluate, SearchSettings, score

if TYPE_CHECKING:
    import numpy as np

    from fitfleet.metrics import Metric

MAX_CATEGORICAL_FEATURE_SETS = 1000  # more feature subsets than this are chosen by number (suggest_int)


def import_optuna():
    """The optuna module, or an ImportError that says how to install it."""
    try:
        import optuna
    except ImportError as error:
        raise ImportError('search("optuna") needs Optuna: pip install "fitfleet[optuna]"') from error
    return optuna


def pruning_rungs(n_rows: int, min_rows: int, factor: int) -> list[int]:
    """Rows of each rung: min_rows, factor x more, ..., then every row. They match the rungs of
    optuna's SuccessiveHalvingPruner / HyperbandPruner with min_resource=min_rows."""
    rungs, rows = [], min_rows
    while rows < n_rows:
        rungs.append(rows)
        rows *= factor
    return rungs + [n_rows]


def make_pruner(optuna, pruner, min_rows: int, n_rows: int, factor: int):
    """The optuna pruner for search(pruner=...): "halving", "hyperband", a pruner object, or None."""
    if pruner is None:
        return optuna.pruners.NopPruner()
    if pruner == "halving":
        return optuna.pruners.SuccessiveHalvingPruner(min_resource=min_rows, reduction_factor=factor)
    if pruner == "hyperband":
        return optuna.pruners.HyperbandPruner(min_resource=min_rows, max_resource=n_rows, reduction_factor=factor)
    return pruner


def model_labels(names: list[str]) -> list[str]:
    """A name per model for optuna's parameters: its class name, numbered when two share it."""
    labels = []
    for i, name in enumerate(names):
        same = [j for j, n in enumerate(names) if n == name]
        labels.append(name if len(same) == 1 else f"{name}#{same.index(i) + 1}")
    return labels


def suggest(trial, space: CandidateSpace, labels: list[str]) -> tuple[Candidate, int]:
    """The candidate a trial proposes, and the index of its feature subset.

    Optuna's parameters: "model" (when there are several), "features" (the index of a feature
    subset, when there are several) and "<model>.<parameter>" for each hyper-parameter of the
    chosen model that has more than one value."""
    model = labels.index(trial.suggest_categorical("model", labels)) if len(labels) > 1 else 0
    n_sets = len(space.feature_sets)
    if n_sets == 1:
        features = 0
    elif n_sets <= MAX_CATEGORICAL_FEATURE_SETS:
        features = trial.suggest_categorical("features", list(range(n_sets)))
    else:
        features = trial.suggest_int("features", 0, n_sets - 1)
    params = {}
    for key in space.list_keys[model]:
        values = list(space.lists[key])
        if len(values) == 1:
            params[key] = values[0]
        else:  # by index: a list may hold values optuna can't store (None mixed with numbers, dicts)
            params[key] = values[trial.suggest_categorical(f"{labels[model]}.{key}", list(range(len(values))))]
    for key in space.range_keys[model]:
        r, name = space.ranges[key], f"{labels[model]}.{key}"
        params[key] = (trial.suggest_int(name, r.low, r.high, log=r.log) if r.integer
                       else trial.suggest_float(name, r.low, r.high, log=r.log))
    return Candidate(model, space.feature_sets[features], params), features


def optuna_search(evaluate: Evaluate, space: CandidateSpace, names: list[str], settings: SearchSettings,
                  criteria: Metric, n_rows: int, subsample: Callable[[int], np.ndarray], min_rows: int,
                  workers: int, seed: int | None, log: list[dict]) -> tuple[list, object]:
    """Run settings.n_iter trials; returns (the results of the trials trained on every row, the
    optuna Study). `names` are the models' class names; a summary of each batch is appended to `log`."""
    optuna = import_optuna()
    factor = max(2, round(settings.factor))
    rungs = pruning_rungs(n_rows, min_rows, factor) if settings.pruner is not None else [n_rows]
    labels = model_labels(names)
    batch = settings.batch or workers
    verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)  # no line per trial
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
            sampler = settings.sampler or optuna.samplers.TPESampler(seed=seed, constant_liar=True)
            study = optuna.create_study(direction="maximize", sampler=sampler,
                                        pruner=make_pruner(optuna, settings.pruner, min_rows, n_rows, factor))
            rung_rows = [subsample(n) for n in rungs[:-1]]  # one sample per rung, the same for every trial
            results = _run_batches(optuna, study, evaluate, space, labels, settings.n_iter, batch, criteria,
                                   rungs, rung_rows, log)
    finally:
        optuna.logging.set_verbosity(verbosity)
    return results, study


def _run_batches(optuna, study, evaluate: Evaluate, space: CandidateSpace, labels: list[str], n_iter: int,
                 batch: int, criteria: Metric, rungs: list[int], rung_rows: list, log: list[dict]) -> list:
    """Ask, train and tell batch after batch until n_iter trials (or, without ranges, until every
    candidate of the space has been tried)."""
    State = optuna.trial.TrialState
    known: dict[str, float | str] = {}  # configuration -> its score, or "pruned" / "failed"
    results, asked = [], 0

    def tell(trial, outcome: float | str) -> None:
        if outcome == "pruned":
            study.tell(trial, state=State.PRUNED)
        elif outcome == "failed":
            study.tell(trial, state=State.FAIL)  # it failed to train, or has no value of the metric
        else:
            study.tell(trial, outcome)

    while asked < n_iter and (space.has_ranges or len(known) < len(space)):
        trials, candidates, keys, repeats = [], [], [], []
        for _ in range(min(batch, n_iter - asked)):
            trial = study.ask()
            candidate, features = suggest(trial, space, labels)
            asked += 1
            key = json.dumps([candidate.model, features, candidate.params], sort_keys=True, default=str)
            if key in known or key in keys:
                repeats.append((trial, key))  # told once its configuration has a score
                continue
            trials.append(trial)
            candidates.append(candidate)
            keys.append(key)
        pruned = 0
        alive = list(range(len(candidates)))
        for step, rows in enumerate(rungs):
            last = step == len(rungs) - 1
            if not alive:
                break
            desc = (f"optuna {asked}/{n_iter} ({len(alive)} configs" + ("" if last else f", {rows} rows") + ")")
            trained = evaluate([candidates[i] for i in alive], None if last else rung_rows[step], desc)
            by_id = {r.candidate_id: r for r in trained}
            survivors = []
            for j, i in enumerate(alive):
                result = by_id.get(j)
                if result is None:  # it failed to train: no later rung, and the sampler learns nothing from it
                    known[keys[i]] = "failed"
                    tell(trials[i], "failed")
                    continue
                value = score(result, criteria)
                if last:
                    known[keys[i]] = value if math.isfinite(value) else "failed"
                    tell(trials[i], known[keys[i]])
                    results.append(result)
                    continue
                trials[i].report(value, rows)
                if trials[i].should_prune():
                    known[keys[i]] = "pruned"
                    tell(trials[i], "pruned")
                    pruned += 1
                else:
                    survivors.append(i)
            alive = survivors
        for trial, key in repeats:
            tell(trial, known[key])
        entry = {"round": len(log) + 1, "trials": len(candidates) + len(repeats), "configurations": len(candidates)}
        if len(rungs) > 1:
            entry["pruned"] = pruned
        if any(t.state == State.COMPLETE for t in study.trials):  # optuna maximizes: a lower-is-better metric is negated
            entry["best"] = round(study.best_value if criteria.maximize else -study.best_value, 4)
        log.append(entry)
    return results
