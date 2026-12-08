"""Helpers shared by the plot modules."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np

from fitfleet.visualization.core import SkipVisualization

if TYPE_CHECKING:
    import pandas as pd

    from fitfleet.visualization.context import ResultView, VisualizationContext

MAX_SCATTER_POINTS = 5000
SEED = 0  # jitter / subsampling are seeded: the same results give the same figures


def need(condition, reason: str) -> None:
    """Skip the plot with `reason` unless `condition` holds."""
    if not condition:
        raise SkipVisualization(reason)


def predictions(view: ResultView) -> None:
    """Skip unless the view has matching, non-empty y_true / y_pred."""
    need(view.y_true is not None and view.y_pred is not None, f"{view.label}: no out-of-sample predictions")
    need(len(view.y_true) > 0 and len(view.y_true) == len(view.y_pred),
         f"{view.label}: predictions and targets do not match")


def leaderboard(ctx: VisualizationContext) -> pd.DataFrame:
    """The experiment leaderboard, or skip."""
    need(ctx.leaderboard is not None and len(ctx.leaderboard) > 0, "no leaderboard (experiment reports only)")
    return ctx.leaderboard


def fold_scores(ctx: VisualizationContext, view: ResultView) -> np.ndarray | None:
    """The ranking metric on each fold of a k-fold result (folds are stored in order), or None."""
    sizes = view.fold_sizes
    if sizes is None or view.y_true is None or view.y_pred is None:
        return None
    sizes = np.asarray(sizes, dtype=int)
    if len(sizes) < 2 or sizes.sum() != len(view.y_true) or sizes.min() < 2:
        return None
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    proba, weights = view.proba, view.sample_weight
    scores = np.array([ctx.metric_score(view.y_true[a:b], view.y_pred[a:b], None if proba is None else proba[a:b],
                                        sample_weight=None if weights is None else weights[a:b])
                       for a, b in zip(bounds[:-1], bounds[1:])], dtype=float)
    return None if np.isnan(scores).all() else scores


def parsed_params(board: pd.DataFrame) -> list[dict]:
    """The `params` column of a leaderboard as dicts (it is stored as JSON text)."""
    out = []
    for text in board["params"]:
        try:
            out.append(json.loads(text) if text else {})
        except (TypeError, ValueError):
            out.append({})
    return out


def best_of(values, maximize: bool) -> float:
    values = np.asarray(values, dtype=float)
    return float(np.nanmax(values) if maximize else np.nanmin(values))


def fmt(value: float) -> str:
    """Compact number for captions and labels."""
    if value is None or not np.isfinite(value):
        return "n/a"
    if value != 0 and (abs(value) >= 1e5 or abs(value) < 1e-3):
        return f"{value:.3e}"
    return f"{value:.4f}"


def jitter(n: int, width: float = 0.12) -> np.ndarray:
    return np.random.default_rng(SEED).uniform(-width, width, n)


def subsample(n: int, limit: int = MAX_SCATTER_POINTS) -> np.ndarray | None:
    """Row indexes to draw when n is too large to read as a scatter (None = draw all)."""
    if n <= limit:
        return None
    return np.sort(np.random.default_rng(SEED).choice(n, size=limit, replace=False))


def short(text: str, n: int = 28) -> str:
    text = str(text)
    return text if len(text) <= n else text[:n - 1] + "…"


def config_label(board: pd.DataFrame, rank) -> str:
    """A configuration in a tooltip: "#3 RandomForestClassifier  max_depth=8, n_estimators=200"."""
    row = board.loc[rank]
    params = ""
    try:
        values = json.loads(row["params"]) if row.get("params") else {}
        params = ", ".join(f"{k}={v}" for k, v in values.items())
    except (TypeError, ValueError):
        params = str(row.get("params") or "")
    return f"#{rank} {row['model']}" + (f"  {short(params, 90)}" if params else "")


def plain(value):
    """A numpy scalar as the Python number / bool it holds (np.float64(0.1) -> 0.1); anything else as is."""
    return value.item() if isinstance(value, np.generic) else value


def value_key(value) -> str:
    """One hyper-parameter value as a comparable key: the grid's value (maybe a numpy scalar) and the same
    value read back from the leaderboard's JSON give the same key (np.float64(0.001) and 0.001 match)."""
    return json.dumps(plain(value), default=str, sort_keys=True)


def grid_order(grid_values, seen) -> list:
    """The values in `seen` (as plain values), in the order the grid lists them; values the grid doesn't list
    come last."""
    seen = {value_key(v): plain(v) for v in seen}
    ordered = [plain(v) for v in grid_values if value_key(v) in seen]
    keys = {value_key(v) for v in ordered}
    return list({value_key(v): v for v in ordered}.values()) + [v for k, v in seen.items() if k not in keys]
