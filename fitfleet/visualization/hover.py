"""Hover tooltips for the HTML reports, without changing the figures.

While a plot draws, it says what each of its marks means:

    hover.points(ax, x, y, texts)     one tooltip per data point (nearest point under the mouse)
    hover.boxes(artists, texts)       one tooltip per bar / box / patch (the mark under the mouse)
    hover.cells(ax, texts)            one tooltip per cell of an imshow() grid

After the figure is rendered, collect() turns those into boxes in PNG pixel coordinates, as fractions
of the image size, so the HTML report can lay an invisible hover layer over the same PNG the PDF shows.
The PDF ignores them. Registering marks never fails a plot: a mark that can't be placed is left out.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Iterable, Sequence

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

_ATTR = "_fitfleet_hover"
MAX_POINTS = 1500  # per series; a larger series gets every n-th point (the HTML stays small)


def _register(fig, entry) -> None:
    if fig is None:
        return
    entries = getattr(fig, _ATTR, None)
    if entries is None:
        entries = []
        setattr(fig, _ATTR, entries)
    entries.append(entry)


def points(ax: Axes, x: Iterable[float], y: Iterable[float], texts: Sequence[str] | str) -> None:
    """Tooltips for points drawn at (x, y) in data coordinates. texts: one per point, or one for all."""
    x = np.asarray(list(x), dtype=float).ravel()
    y = np.asarray(list(y), dtype=float).ravel()
    if len(x) != len(y) or len(x) == 0:
        return
    texts = [texts] * len(x) if isinstance(texts, str) else [str(t) for t in texts]
    if len(texts) != len(x):
        return
    if len(x) > MAX_POINTS:
        keep = np.linspace(0, len(x) - 1, MAX_POINTS).round().astype(int)
        x, y, texts = x[keep], y[keep], [texts[i] for i in keep]
    _register(ax.figure, ("points", ax, x, y, texts))


def boxes(artists: Iterable[Any], texts: Sequence[str]) -> None:
    """Tooltips for drawn artists (bars, box-plot boxes, patches): the mark's own extent."""
    artists, texts = list(artists), [str(t) for t in texts]
    if not artists or len(artists) != len(texts):
        return
    _register(getattr(artists[0], "figure", None), ("boxes", artists, texts))


def cells(ax: Axes, texts: Sequence[Sequence[str]]) -> None:
    """Tooltips for the cells of a grid drawn with ax.imshow(): texts[i][j] for row i, column j."""
    texts = [[str(t) for t in row] for row in texts]
    if texts and texts[0]:
        _register(ax.figure, ("cells", ax, texts))


def collect(fig: Figure, width: int, height: int) -> list[dict]:
    """The registered marks of a rendered figure as boxes in image fractions:
    {"x0", "y0", "x1", "y1", "t", "p"}, y measured from the top; "p" = 1 for a point (nearest-point
    lookup), 0 for an area. Call after fig.canvas.draw() at the PNG's DPI. Never raises."""
    out: list[dict] = []
    for entry in getattr(fig, _ATTR, None) or []:
        try:
            out.extend(_collect(entry, fig, width, height))
        except Exception:  # noqa: BLE001 - a tooltip must never cost the figure
            continue
    return out


def _box(x0, y0, x1, y1, width, height, text, point=False) -> dict | None:
    """A box in display pixels (origin bottom-left) as image fractions (origin top-left)."""
    values = (x0, y0, x1, y1)
    if not all(math.isfinite(v) for v in values):
        return None
    left, right = sorted((x0, x1))
    bottom, top = sorted((y0, y1))
    if right < 0 or left > width or top < 0 or bottom > height:
        return None
    r = lambda v: round(float(v), 4)  # noqa: E731 - 0.1 px on a 1200 px figure
    return {"x0": r(left / width), "y0": r(1 - top / height), "x1": r(right / width), "y1": r(1 - bottom / height),
            "t": text, "p": 1 if point else 0}


def _inside(ax, px, py) -> bool:
    bbox = ax.get_window_extent()
    return bbox.x0 - 1 <= px <= bbox.x1 + 1 and bbox.y0 - 1 <= py <= bbox.y1 + 1


def _collect(entry, fig, width, height) -> list[dict]:
    kind = entry[0]
    out = []
    if kind == "points":
        _, ax, x, y, texts = entry
        finite = np.isfinite(x) & np.isfinite(y)
        if not finite.any():
            return out
        display = np.full((len(x), 2), np.nan)
        display[finite] = ax.transData.transform(np.column_stack([x[finite], y[finite]]))
        for (px, py), text in zip(display, texts):
            if np.isfinite(px) and np.isfinite(py) and _inside(ax, px, py):  # clipped by the axes: not shown
                box = _box(px, py, px, py, width, height, text, point=True)
                if box:
                    out.append(box)
    elif kind == "boxes":
        _, artists, texts = entry
        renderer = fig.canvas.get_renderer()
        for artist, text in zip(artists, texts):
            bbox = artist.get_window_extent(renderer)
            box = _box(bbox.x0, bbox.y0, bbox.x1, bbox.y1, width, height, text)
            if box:
                out.append(box)
    elif kind == "cells":
        _, ax, texts = entry
        for i, row in enumerate(texts):
            for j, text in enumerate(row):
                (x0, y0), (x1, y1) = ax.transData.transform([(j - 0.5, i - 0.5), (j + 0.5, i + 0.5)])
                box = _box(x0, y0, x1, y1, width, height, text)
                if box:
                    out.append(box)
    return out
