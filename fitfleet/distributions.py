"""Ranges of hyper-parameter values, for set_hyper_parameters next to plain lists.

    run.set_hyper_parameters({"C": loguniform(1e-3, 1e2), "max_depth": integers(2, 12), "penalty": ["l1", "l2"]})

A list is tried value by value; a range has too many values to list, so it is sampled: random search
and halving draw a value for each configuration (they need n_iter), and the optuna strategy searches
it directly. The grid strategy can't list a range and raises.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Distribution:
    """Values from `low` to `high`, both included. `log`: drawn evenly on a log scale (for values
    that span several orders of magnitude, like a regularization strength); `integer`: whole numbers."""
    low: float
    high: float
    log: bool = False
    integer: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.low, bool) or isinstance(self.high, bool) or not (
                isinstance(self.low, (int, float, np.integer, np.floating))
                and isinstance(self.high, (int, float, np.integer, np.floating))):
            raise TypeError(f"{self.name}() takes two numbers")
        if not self.low < self.high:
            raise ValueError(f"{self.name}(low, high) needs low < high, got {self.low}, {self.high}")
        if self.log and self.low <= 0:
            raise ValueError(f"{self.name}() needs low > 0: a log scale has no zero")
        if self.integer and (self.low != int(self.low) or self.high != int(self.high)):
            raise ValueError(f"{self.name}() takes whole numbers, got {self.low}, {self.high}")
        object.__setattr__(self, "low", int(self.low) if self.integer else float(self.low))
        object.__setattr__(self, "high", int(self.high) if self.integer else float(self.high))

    @property
    def name(self) -> str:
        """The function that makes this range: uniform, loguniform or integers."""
        if self.integer:
            return "integers"
        return "loguniform" if self.log else "uniform"

    def sample(self, rng: np.random.Generator) -> float | int:
        """One value drawn with `rng`."""
        if self.log:
            value = math.exp(rng.uniform(math.log(self.low), math.log(self.high)))
            return min(self.high, max(self.low, round(value))) if self.integer else value
        if self.integer:
            return int(rng.integers(self.low, self.high + 1))
        return float(rng.uniform(self.low, self.high))

    def to_optuna(self):
        """The same range as an optuna distribution."""
        from optuna.distributions import FloatDistribution, IntDistribution
        if self.integer:
            return IntDistribution(self.low, self.high, log=self.log)
        return FloatDistribution(self.low, self.high, log=self.log)

    def __str__(self) -> str:
        log = ", log=True" if self.integer and self.log else ""
        return f"{self.name}({self.low}, {self.high}{log})"

    __repr__ = __str__


def uniform(low: float, high: float) -> Distribution:
    """Any number from low to high, each as likely."""
    return Distribution(low, high)


def loguniform(low: float, high: float) -> Distribution:
    """Any number from low to high (both > 0), evenly spread on a log scale: 0.001-0.01 is as likely
    as 10-100. The usual choice for a regularization strength or a learning rate."""
    return Distribution(low, high, log=True)


def integers(low: int, high: int, log: bool = False) -> Distribution:
    """A whole number from low to high, both included (log=True: evenly spread on a log scale)."""
    return Distribution(low, high, log=log, integer=True)


def values_text(values) -> str:
    """How a grid entry is shown in a report: a range as loguniform(0.001, 100.0), a list as JSON."""
    import json
    if isinstance(values, Distribution):
        return str(values)
    return json.dumps(list(values), default=str)
