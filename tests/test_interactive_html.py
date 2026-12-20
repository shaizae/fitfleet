"""The interactive HTML report: plot tooltips, sortable tables and the explorable leaderboard."""
import html
import json
import re

import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from fitfleet import Classification
from fitfleet.visualization import hover
from fitfleet.visualization.core import (Rendered, Visualization, VisualizationManager, VisualizationReport,
                                         _figure_to_png)
from fitfleet.visualization.html import SCRIPT, explorable_table
from fitfleet.visualization.pdf import PdfReport
from sklearn_compat import logistic_strength

matplotlib.use("Agg")


def _figure():
    fig = Figure(figsize=(4, 3))
    ax = fig.add_subplot()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    return fig, ax


def _spots(page: str) -> list[list[dict]]:
    return [json.loads(html.unescape(m)) for m in re.findall(r'data-hover="([^"]*)"', page)]


# ------------------------------------------------------------------ hover boxes
def test_points_land_on_their_pixels():
    fig, ax = _figure()
    ax.plot([2, 8], [3, 7], "o")
    hover.points(ax, [2, 8], [3, 7], ["a", "b"])
    _, (w, h), spots = _figure_to_png(fig)
    assert [s["t"] for s in spots] == ["a", "b"] and all(s["p"] == 1 for s in spots)
    for s, (x, y) in zip(spots, [(2, 3), (8, 7)]):
        px, py = ax.transData.transform((x, y))
        assert s["x0"] == pytest.approx(px / w, abs=1e-3)
        assert s["y0"] == pytest.approx(1 - py / h, abs=1e-3)  # measured from the top of the image


def test_points_outside_the_axes_or_not_finite_are_left_out():
    fig, ax = _figure()
    hover.points(ax, [5, 50, np.nan], [5, 5, 5], ["inside", "clipped", "nan"])
    _, size, spots = _figure_to_png(fig)
    assert [s["t"] for s in spots] == ["inside"]


def test_bars_and_cells():
    fig, ax = _figure()
    bars = ax.bar([2, 6], [4, 8], width=1)
    hover.boxes(bars, ["low", "high"])
    _, (w, h), spots = _figure_to_png(fig)
    low, high = spots
    assert low["p"] == 0 and low["y0"] > high["y0"]  # the taller bar's top is nearer the top of the image
    bbox = bars[1].get_window_extent()
    assert high["x0"] == pytest.approx(bbox.x0 / w, abs=1e-3) and high["x1"] == pytest.approx(bbox.x1 / w, abs=1e-3)

    fig = Figure(figsize=(3, 3))
    ax = fig.add_subplot()
    ax.imshow(np.arange(6).reshape(2, 3))
    hover.cells(ax, [["a", "b", "c"], ["d", "e", "f"]])
    _, _, spots = _figure_to_png(fig)
    assert [s["t"] for s in spots] == list("abcdef")
    a, f = spots[0], spots[-1]
    assert a["x1"] <= f["x0"] + 1e-6 and a["y1"] <= f["y0"] + 1e-6  # row 0 col 0 is above-left of row 1 col 2


def test_large_series_are_thinned():
    fig, ax = _figure()
    x = np.linspace(0, 10, 5000)
    hover.points(ax, x, x, [str(i) for i in range(5000)])
    _, _, spots = _figure_to_png(fig)
    assert len(spots) <= hover.MAX_POINTS and spots[0]["t"] == "0" and spots[-1]["t"] == "4999"


def test_bad_registrations_never_fail_the_figure():
    fig, ax = _figure()
    hover.points(ax, [1, 2], [1], ["a"])           # lengths differ: ignored
    hover.points(ax, [1, 2], [1, 2], ["a"])        # one text for two points: ignored
    hover.boxes([], [])
    hover.points(ax, [3], [3], "one text for all")
    getattr(fig, "_fitfleet_hover").append(("points", None, None, None, None))  # broken entry
    image, _, spots = _figure_to_png(fig)
    assert image and [s["t"] for s in spots] == ["one text for all"]


def test_figures_without_marks_have_no_hover():
    fig, ax = _figure()
    ax.plot([1, 2], [1, 2])
    assert _figure_to_png(fig)[2] == []


def test_the_manager_records_hover_and_drops_it_with_the_images():
    def render(ctx, _):
        fig, ax = _figure()
        hover.points(ax, [5], [5], "<b>&\"x\"</b>")
        return Rendered(fig)

    spec = Visualization(key="k", title="t", section="Feature Analysis", description="d", render=render)

    class Ctx:
        task, scope = "classification", "experiment"

    report = VisualizationManager([spec]).run(Ctx())
    assert report.results[0].hover[0]["t"] == "<b>&\"x\"</b>"
    assert report.without_images().results[0].hover is None


# ------------------------------------------------------------------ HTML
@pytest.fixture(scope="module")
def run_report(tmp_path_factory):
    X, y = make_classification(n_samples=200, n_features=4, random_state=0)
    with Classification() as run:
        run.random_state = 0
        run.set(pd.DataFrame(X, columns=list("abcd")), y,
                [LogisticRegression(max_iter=500), DecisionTreeClassifier(random_state=0), DummyClassifier()])
        run.set_hyper_parameters({**logistic_strength(0.01, 0.1, 1, 10), "max_depth": [1, 2, 3, 4, 5, 6]})
        run.k_folds(4, repeats=2)
        report = run.experiment_report()
        report.top = 5
        folder = tmp_path_factory.mktemp("reports")
        page = report.save_report(folder, "html")[0].read_text(encoding="utf-8")
        best = run.filter_by(top=1)[0]
        model_page = best.save_report(str(folder), "html")[0].read_text(encoding="utf-8")
    return report, page, model_page


def test_experiment_report_plots_have_tooltips(run_report):
    _, page, _ = run_report
    spots = _spots(page)
    assert len(spots) >= 5 and all(spots)
    texts = [s["t"] for figure in spots for s in figure]
    assert any("DummyClassifier" in t for t in texts)
    assert any("repeat 2, fold" in t for t in texts)  # repeated k-fold folds are named in the tooltips
    assert page.count('class="hint"') == len(spots)
    assert f"<script>{SCRIPT}</script>" in page


def test_model_report_plots_have_tooltips(run_report):
    _, _, page = run_report
    texts = [s["t"] for figure in _spots(page) for s in figure]
    assert any(t.startswith("true ") and "predicted" in t for t in texts)  # confusion matrix cells
    assert any("threshold" in t for t in texts)                             # ROC / precision-recall points
    assert any(t.startswith("class ") and "rows" in t for t in texts)       # class distribution


def test_class_counts_are_not_multiplied_by_repeats(run_report):
    _, _, page = run_report
    counts = [int(re.search(r": ([\d,]+) rows", s["t"]).group(1).replace(",", ""))
              for figure in _spots(page) for s in figure if re.match(r"class \S+: [\d,]+ rows", s["t"])]
    assert sum(counts) == 200


def test_leaderboard_lists_every_configuration_in_html_only(run_report, tmp_path):
    report, page, _ = run_report
    board = re.search(r'<div class="board" data-limit="5" data-tied="(\d+)">(.*?)</table></div></div>', page, re.S)
    assert board, "the leaderboard is explorable"
    rows = re.findall(r"<tr><td>(\d+)</td>", board.group(2))
    assert [int(r) for r in rows] == list(range(1, report.n_configurations + 1))
    assert report.n_configurations > 5
    assert 'class="tied-only"' in board.group(2) and f"Show all {report.n_configurations}" in board.group(2)
    header = re.findall(r"<th>([^<]*)</th>", board.group(2))
    assert header[int(board.group(1))] == "tied_with_best"
    # the PDF keeps its top-5 table
    pdf = report._pdf(VisualizationReport(), report.top)
    tables = [p for kind, p in pdf._blocks["Overall Results and Model Comparison"] if kind == "table"]
    leaderboard = [p for p in tables if p[3] is not None][0]
    assert len(leaderboard[0]) == 5 and len(leaderboard[3]) == report.n_configurations


def test_explorable_table_without_tied_column_or_extra_rows():
    page = explorable_table(["rank", "model"], [["1", "a"], ["2", "b"]], limit=5)
    assert 'data-tied="-1"' in page and "tied-only" not in page and "Show all" not in page
    assert 'type="search"' in page


def test_tooltips_and_tables_are_escaped(tmp_path):
    from fitfleet.visualization.core import VisualizationResult, VizStatus
    fig, ax = _figure()
    hover.points(ax, [5], [5], '"><script>alert(1)</script>')
    image, size, spots = _figure_to_png(fig)
    result = VisualizationResult(key="k", title="T", section="Feature Analysis", description="d",
                                 status=VizStatus.SUCCESS, image=image, size_px=size, hover=spots)
    report = PdfReport("title")
    report.table("Feature Analysis", pd.DataFrame({"m": ["<b>x</b>"] * 3}), max_rows=1, explorable=True)
    page = report.build_html(tmp_path / "r.html", VisualizationReport([result])).read_text(encoding="utf-8")
    assert "<script>alert(1)" not in page and "<b>x</b>" not in page
    assert _spots(page)[0][0]["t"] == '"><script>alert(1)</script>'
    assert page.count("&lt;b&gt;x&lt;/b&gt;") == 3  # every row is in the HTML, escaped


def test_pdf_still_builds_with_explorable_tables(tmp_path):
    report = PdfReport("title")
    report.table("Feature Analysis", pd.DataFrame({"a": range(30)}), max_rows=4, explorable=True)
    path = report.build(tmp_path / "r.pdf")
    assert path.exists() and path.stat().st_size > 0


def test_script_has_no_closing_tag_and_works_without_tables():
    assert "</script" not in SCRIPT.lower()
    assert "fitfleet-sorted" in SCRIPT and "hover-fig" in SCRIPT
