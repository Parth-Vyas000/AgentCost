"""Tests for analysis modules: pareto, statistics, visualize."""
from __future__ import annotations

import tempfile
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent_cost"))

from analysis.pareto import aggregate_by_config, compute_pareto_frontier, is_dominated
from analysis.statistics import (
    compare_architectures,
    confidence_interval_95,
    mann_whitney_u,
    mean,
    stdev,
)


# --------------- pareto tests ---------------

def _make_run(arch: str, model: str, correct: bool, cost: float) -> dict:
    return {
        "architecture": arch,
        "model": model,
        "eval_result": {"correct": correct},
        "metrics": {"cost": {"total_cost": cost}},
    }


def test_is_dominated_true():
    # (cost=5, acc=0.3) is dominated by (cost=3, acc=0.5)
    assert is_dominated((5, 0.3), [(3, 0.5)]) is True


def test_is_dominated_false():
    # (cost=1, acc=0.9) not dominated by (cost=3, acc=0.5)
    assert is_dominated((1, 0.9), [(3, 0.5)]) is False


def test_is_dominated_equal():
    # Same point does not dominate itself
    assert is_dominated((2, 0.5), [(2, 0.5)]) is False


def test_compute_pareto_empty():
    assert compute_pareto_frontier([]) == []


def test_compute_pareto_single():
    data = [{"mean_cost": 1.0, "mean_accuracy": 0.8}]
    assert len(compute_pareto_frontier(data)) == 1


def test_compute_pareto_filters_dominated():
    data = [
        {"mean_cost": 1.0, "mean_accuracy": 0.9, "label": "A"},  # frontier
        {"mean_cost": 2.0, "mean_accuracy": 0.8, "label": "B"},  # dominated by A
        {"mean_cost": 0.5, "mean_accuracy": 0.6, "label": "C"},  # frontier (cheapest)
    ]
    frontier = compute_pareto_frontier(data)
    labels = {f["label"] for f in frontier}
    assert "A" in labels
    assert "C" in labels
    assert "B" not in labels


def test_aggregate_by_config_basic():
    runs = [
        _make_run("react", "gpt4o", True, 0.01),
        _make_run("react", "gpt4o", False, 0.02),
        _make_run("crewai", "gpt4o", True, 0.05),
    ]
    summaries = aggregate_by_config(runs)
    assert len(summaries) == 2
    # react/gpt4o: 50% accuracy
    react = [s for s in summaries if s["architecture"] == "react"][0]
    assert react["mean_accuracy"] == 0.5
    assert react["n_runs"] == 2


# --------------- statistics tests ---------------

def test_mean():
    assert mean([1, 2, 3]) == 2.0
    assert mean([]) == 0.0


def test_stdev():
    assert stdev([1]) == 0.0
    assert round(stdev([2, 4, 4, 4, 5, 5, 7, 9]), 4) == 2.1381


def test_confidence_interval_single():
    lo, hi = confidence_interval_95([5.0])
    assert lo == hi == 5.0


def test_confidence_interval_multiple():
    lo, hi = confidence_interval_95([1.0, 2.0, 3.0, 4.0, 5.0])
    assert lo < 3.0 < hi  # mean is 3.0


def test_mann_whitney_u_different():
    result = mann_whitney_u([1, 2, 3, 4, 5], [6, 7, 8, 9, 10])
    assert result["p_value"] is not None
    assert result["significant"] is True  # clearly different


def test_mann_whitney_u_same():
    result = mann_whitney_u([1, 2, 3], [1, 2, 3])
    assert result["significant"] is False


def test_compare_architectures():
    summaries = [
        {"architecture": "react", "model": "gpt4o", "mean_accuracy": 0.8, "mean_cost": 0.01},
        {"architecture": "crewai", "model": "gpt4o", "mean_accuracy": 0.7, "mean_cost": 0.05},
    ]
    comps = compare_architectures(summaries)
    assert len(comps) == 1
    assert comps[0]["accuracy_diff"] == 0.1


# --------------- visualize tests ---------------

def test_plot_pareto_creates_file():
    from analysis.visualize import plot_pareto_frontier

    summaries = [
        {"architecture": "react", "model": "m1", "mean_cost": 0.01, "mean_accuracy": 0.8},
        {"architecture": "crewai", "model": "m1", "mean_cost": 0.05, "mean_accuracy": 0.9},
    ]
    frontier = [summaries[1]]

    with tempfile.TemporaryDirectory() as tmpdir:
        path = plot_pareto_frontier(summaries, frontier, output_dir=tmpdir)
        assert path.exists()
        assert path.stat().st_size > 0


def test_plot_accuracy_heatmap_creates_file():
    from analysis.visualize import plot_accuracy_heatmap

    summaries = [
        {"architecture": "react", "model": "m1", "mean_accuracy": 0.8},
        {"architecture": "crewai", "model": "m1", "mean_accuracy": 0.9},
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        path = plot_accuracy_heatmap(summaries, output_dir=tmpdir)
        assert path.exists()


def test_plot_variance_boxplots_creates_file():
    from analysis.visualize import plot_variance_boxplots

    runs = [_make_run("react", "m1", True, 0.01) for _ in range(5)]
    with tempfile.TemporaryDirectory() as tmpdir:
        path = plot_variance_boxplots(runs, output_dir=tmpdir)
        assert path.exists()


def test_plot_cost_decomposition_creates_file():
    from analysis.visualize import plot_cost_decomposition

    summaries = [
        {"architecture": "react", "model": "m1", "mean_cost": 0.01},
        {"architecture": "crewai", "model": "m1", "mean_cost": 0.05},
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        path = plot_cost_decomposition(summaries, output_dir=tmpdir)
        assert path.exists()
