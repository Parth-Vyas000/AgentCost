"""
Collect per-run metrics combining timing, cost, and tool-usage data.
"""

from typing import Any

from agent_cost.metrics.cost_calculator import calculate_cost


def collect_run_metrics(
    model_config: dict[str, Any],
    elapsed_seconds: float,
    tool_calls: dict[str, int] | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> dict[str, Any]:
    """
    Build a metrics dict for a single benchmark run.

    Parameters
    ----------
    model_config : dict
        Model configuration (with pricing info).
    elapsed_seconds : float
        Wall-clock time for the run.
    tool_calls : dict[str, int] | None
        Mapping of tool_name → call_count.
    input_tokens, output_tokens : int
        Token counts (0 if unavailable).

    Returns
    -------
    dict with timing, cost, and tool-call details.
    """
    cost = calculate_cost(model_config, input_tokens, output_tokens)
    total_tool_calls = sum((tool_calls or {}).values())

    return {
        "elapsed_seconds": round(elapsed_seconds, 3),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost": cost,
        "tool_calls": tool_calls or {},
        "total_tool_calls": total_tool_calls,
    }
