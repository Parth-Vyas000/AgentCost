"""
Pareto frontier computation for cost–accuracy benchmarks.
"""

from __future__ import annotations

from typing import Any


def is_dominated(point: tuple[float, float], others: list[tuple[float, float]]) -> bool:
    """
    Return *True* if *point* is dominated by any point in *others*.

    A point (cost_a, acc_a) is dominated by (cost_b, acc_b) when
    cost_b <= cost_a AND acc_b >= acc_a with at least one strict inequality.
    (Lower cost is better, higher accuracy is better.)
    """
    cost_a, acc_a = point
    for cost_b, acc_b in others:
        if cost_b <= cost_a and acc_b >= acc_a and (cost_b < cost_a or acc_b > acc_a):
            return True
    return False


def compute_pareto_frontier(
    results: list[dict[str, Any]],
    cost_key: str = "mean_cost",
    accuracy_key: str = "mean_accuracy",
) -> list[dict[str, Any]]:
    """
    Given a list of aggregated result dicts (one per configuration), return
    only those on the Pareto frontier (non-dominated set).

    Each dict must contain at least *cost_key* and *accuracy_key* floats.

    Returns a new list sorted by ascending cost.
    """
    if not results:
        return []

    points = [(r[cost_key], r[accuracy_key]) for r in results]
    frontier: list[dict[str, Any]] = []
    for i, r in enumerate(results):
        if not is_dominated(points[i], points[:i] + points[i + 1 :]):
            frontier.append(r)

    frontier.sort(key=lambda r: r[cost_key])
    return frontier


def aggregate_by_config(
    runs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Aggregate raw run results into per-configuration summaries.

    Groups by (architecture, model) and computes mean accuracy, mean cost,
    standard deviation of accuracy, and total runs.

    Parameters
    ----------
    runs : list[dict]
        Each dict must have keys: ``architecture``, ``model``,
        ``eval_result`` (with ``correct`` bool), and ``metrics``
        (with ``cost.total_cost`` float).

    Returns
    -------
    list[dict] — one per (architecture, model) config.
    """
    from collections import defaultdict
    import math

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        key = (r.get("architecture", ""), r.get("model", ""))
        groups[key].append(r)

    summaries: list[dict[str, Any]] = []
    for (arch, model), group in sorted(groups.items()):
        n = len(group)
        corrects = [1.0 if r.get("eval_result", {}).get("correct") else 0.0 for r in group]
        costs = [r.get("metrics", {}).get("cost", {}).get("total_cost", 0.0) for r in group]

        mean_acc = sum(corrects) / n if n else 0.0
        mean_cost = sum(costs) / n if n else 0.0
        std_acc = (
            math.sqrt(sum((c - mean_acc) ** 2 for c in corrects) / (n - 1))
            if n > 1
            else 0.0
        )
        std_cost = (
            math.sqrt(sum((c - mean_cost) ** 2 for c in costs) / (n - 1))
            if n > 1
            else 0.0
        )

        summaries.append(
            {
                "architecture": arch,
                "model": model,
                "n_runs": n,
                "mean_accuracy": round(mean_acc, 4),
                "std_accuracy": round(std_acc, 4),
                "mean_cost": round(mean_cost, 6),
                "std_cost": round(std_cost, 6),
                "total_cost": round(sum(costs), 6),
            }
        )

    return summaries
