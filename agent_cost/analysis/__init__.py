"""Analysis — Pareto frontier computation, statistics, visualization."""

from .pareto import aggregate_by_config, compute_pareto_frontier, is_dominated
from .statistics import (
    compare_architectures,
    confidence_interval_95,
    mann_whitney_u,
    mean,
    stdev,
)
from .visualize import (
    generate_all_figures,
    plot_accuracy_heatmap,
    plot_cost_decomposition,
    plot_pareto_frontier,
    plot_variance_boxplots,
)

__all__ = [
    "aggregate_by_config",
    "compare_architectures",
    "compute_pareto_frontier",
    "confidence_interval_95",
    "generate_all_figures",
    "is_dominated",
    "mann_whitney_u",
    "mean",
    "plot_accuracy_heatmap",
    "plot_cost_decomposition",
    "plot_pareto_frontier",
    "plot_variance_boxplots",
    "stdev",
]
