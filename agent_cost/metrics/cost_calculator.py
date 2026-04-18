"""
Cost calculator for LLM API calls.
"""

from typing import Any


def calculate_cost(
    model_config: dict[str, Any],
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> dict[str, float]:
    """
    Calculate the cost of a single LLM call.

    Parameters
    ----------
    model_config : dict
        Must have ``pricing`` dict with ``input_per_1m``/``output_per_1m``
        (preferred) or ``input_per_1k``/``output_per_1k`` (legacy).
    input_tokens, output_tokens : int
        Token counts for the call.

    Returns
    -------
    dict with ``input_cost``, ``output_cost``, ``total_cost`` (all float).
    """
    pricing = model_config.get("pricing", {})

    # Support both per-1M (config.yaml standard) and per-1K legacy keys.
    if "input_per_1m" in pricing or "output_per_1m" in pricing:
        input_rate = pricing.get("input_per_1m", 0.0)
        output_rate = pricing.get("output_per_1m", 0.0)
        input_cost = (input_tokens / 1_000_000) * input_rate
        output_cost = (output_tokens / 1_000_000) * output_rate
    else:
        input_rate = pricing.get("input_per_1k", 0.0)
        output_rate = pricing.get("output_per_1k", 0.0)
        input_cost = (input_tokens / 1000) * input_rate
        output_cost = (output_tokens / 1000) * output_rate

    return {
        "input_cost": round(input_cost, 6),
        "output_cost": round(output_cost, 6),
        "total_cost": round(input_cost + output_cost, 6),
    }


def estimate_total_cost(
    model_config: dict[str, Any],
    num_tasks: int,
    avg_input_tokens: int = 500,
    avg_output_tokens: int = 200,
) -> dict[str, float]:
    """
    Estimate total cost for running *num_tasks* with the given model.

    Returns
    -------
    dict with ``per_task_cost`` and ``total_estimated_cost``.
    """
    per_task = calculate_cost(model_config, avg_input_tokens, avg_output_tokens)
    return {
        "per_task_cost": per_task["total_cost"],
        "total_estimated_cost": round(per_task["total_cost"] * num_tasks, 6),
    }
