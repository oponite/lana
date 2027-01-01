#!/usr/bin/env python3
"""Pre-registered seed-block statistics; Python standard library only."""

from __future__ import annotations

import math
from statistics import mean, stdev


T95_DF_2 = 4.303


def mean_ci(values: list[float]) -> dict[str, float]:
    """Return the mean and two-sided 95% CI for exactly three seed blocks."""
    if len(values) != 3:
        raise ValueError("the preregistered design requires exactly three seeds")
    average = mean(values)
    margin = T95_DF_2 * stdev(values) / math.sqrt(len(values))
    return {"mean": average, "ci95_low": average - margin, "ci95_high": average + margin}


def threshold_passes(values: list[float], threshold: float) -> bool:
    result = mean_ci(values)
    return result["ci95_low"] >= threshold and sum(value >= threshold for value in values) >= 2


def bounded_passes(values: list[float], tolerance: float) -> bool:
    result = mean_ci(values)
    return result["ci95_high"] <= tolerance and sum(value <= tolerance for value in values) >= 2
