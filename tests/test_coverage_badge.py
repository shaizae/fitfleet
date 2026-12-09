"""scripts/coverage_badge.py: the coverage badge CI publishes for the README."""
import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "coverage_badge.py"
_spec = importlib.util.spec_from_file_location("coverage_badge", _SCRIPT)
coverage_badge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(coverage_badge)


@pytest.mark.parametrize("percent, color", [
    (89.9, "red"), (90.0, "yellow"), (91.9, "yellow"), (92.0, "green"), (94.9, "green"), (95.0, "brightgreen"),
])
def test_badge_color_follows_the_minimum(percent, color):
    assert coverage_badge.badge(percent, 90) == {
        "schemaVersion": 1, "label": "coverage", "message": f"{percent:.0f}%", "color": color}


def test_ci_minimum_is_read_from_pyproject():
    assert coverage_badge.ci_minimum() == 90


def test_main_writes_the_endpoint_json(tmp_path, capsys):
    report = tmp_path / "full.json"
    report.write_text(json.dumps({"totals": {"percent_covered": 95.4}}))
    out = tmp_path / "coverage.json"
    coverage_badge.main(str(report), str(out))
    assert json.loads(out.read_text()) == {
        "schemaVersion": 1, "label": "coverage", "message": "95%", "color": "brightgreen"}
    assert "coverage 95.4%" in capsys.readouterr().out
