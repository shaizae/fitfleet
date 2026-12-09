"""Turn a coverage JSON report into a shields.io endpoint badge.

    coverage json -o full.json
    python scripts/coverage_badge.py full.json coverage.json

CI pushes the output to the `badges` branch, and the README shows it through
https://img.shields.io/endpoint?url=<raw url of coverage.json>.
"""
import json
import sys
import tomllib
from pathlib import Path


def badge(percent: float, minimum: float) -> dict:
    """The shields.io endpoint JSON for a coverage percentage: red below the CI minimum, then
    yellow, green, and bright green from 95%."""
    if percent < minimum:
        color = "red"
    elif percent < minimum + 2:
        color = "yellow"
    elif percent < 95:
        color = "green"
    else:
        color = "brightgreen"
    return {"schemaVersion": 1, "label": "coverage", "message": f"{percent:.0f}%", "color": color}


def ci_minimum() -> float:
    """fail_under from pyproject.toml, the minimum CI enforces."""
    with open(Path(__file__).resolve().parent.parent / "pyproject.toml", "rb") as f:
        return float(tomllib.load(f)["tool"]["coverage"]["report"]["fail_under"])


def main(report_path: str, out_path: str) -> None:
    with open(report_path, encoding="utf-8") as f:
        report = json.load(f)
    percent = report["totals"]["percent_covered"]
    minimum = ci_minimum()
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(badge(percent, minimum), f)
    print(f"coverage {percent:.1f}%")


if __name__ == "__main__":
    main(*sys.argv[1:])
