"""
Statistical tests and confidence-interval helpers for benchmark analysis.
"""

from __future__ import annotations

import math
from typing import Any


def mean(values: list[float]) -> float:
    """Arithmetic mean."""
    return sum(values) / len(values) if values else 0.0


def stdev(values: list[float]) -> float:
    """Sample standard deviation (Bessel-corrected)."""
    n = len(values)
    if n < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((x - m) ** 2 for x in values) / (n - 1))


def confidence_interval_95(values: list[float]) -> tuple[float, float]:
    """
    Return the 95 % confidence interval for the mean using the t-distribution.

    Falls back to scipy if available; otherwise uses z=1.96 (normal approx).
    """
    n = len(values)
    if n < 2:
        m = mean(values)
        return (m, m)
    m = mean(values)
    se = stdev(values) / math.sqrt(n)
    try:
        from scipy import stats as sp_stats

        t_crit = sp_stats.t.ppf(0.975, df=n - 1)
    except ImportError:
        t_crit = 1.96  # normal approximation
    return (round(m - t_crit * se, 6), round(m + t_crit * se, 6))


def mann_whitney_u(
    sample_a: list[float],
    sample_b: list[float],
) -> dict[str, Any]:
    """
    Two-sided Mann-Whitney U test.

    Returns dict with ``u_statistic``, ``p_value``, ``significant`` (α=0.05).
    Falls back to a stub when scipy is unavailable.
    """
    try:
        from scipy.stats import mannwhitneyu

        u, p = mannwhitneyu(sample_a, sample_b, alternative="two-sided")
        return {
            "u_statistic": float(u),
            "p_value": round(float(p), 6),
            "significant": float(p) < 0.05,
        }
    except ImportError:
        return {
            "u_statistic": None,
            "p_value": None,
            "significant": None,
            "error": "scipy not installed",
        }


def compare_architectures(
    summaries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Pairwise comparison of architecture summaries on accuracy.

    *summaries* are the output of ``pareto.aggregate_by_config()``.
    Returns a list of comparison dicts.
    """
    from itertools import combinations

    comparisons: list[dict[str, Any]] = []
    for a, b in combinations(summaries, 2):
        label_a = f"{a['architecture']}/{a['model']}"
        label_b = f"{b['architecture']}/{b['model']}"
        comparisons.append(
            {
                "config_a": label_a,
                "config_b": label_b,
                "mean_acc_a": a["mean_accuracy"],
                "mean_acc_b": b["mean_accuracy"],
                "mean_cost_a": a["mean_cost"],
                "mean_cost_b": b["mean_cost"],
                "accuracy_diff": round(a["mean_accuracy"] - b["mean_accuracy"], 4),
                "cost_diff": round(a["mean_cost"] - b["mean_cost"], 6),
            }
        )
    return comparisons
