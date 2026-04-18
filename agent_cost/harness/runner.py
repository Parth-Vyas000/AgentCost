"""
Benchmark runner — executes tasks across architectures and models,
collects metrics, stores results.
"""

import time
import traceback
from typing import Any

from agent_cost.harness.config_loader import load_config, get_enabled_models
from agent_cost.harness.retry import retry_with_backoff
from agent_cost.tasks.evaluation import evaluate
from agent_cost.metrics.collector import collect_run_metrics
from agent_cost.metrics.db import MetricsDB
from agent_cost.tools.registry import ToolRegistry


def run_single(
    task: dict[str, Any],
    architecture: Any,
    model_config: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """
    Execute a single task with a given architecture and model.

    Returns
    -------
    dict with keys: task_id, model, architecture, output, eval_result,
    metrics, error (if any).
    """
    task_id = task.get("id", "unknown")
    model_name = model_config.get("name", "unknown")
    arch_name = getattr(architecture, "name", architecture.__class__.__name__)

    result: dict[str, Any] = {
        "task_id": task_id,
        "model": model_name,
        "architecture": arch_name,
        "output": "",
        "eval_result": {"correct": False},
        "metrics": {},
        "error": None,
    }

    # Create a fresh tool registry for each run
    tool_reg = ToolRegistry.from_config(config)

    start_time = time.time()

    try:
        # Run with retry (handles 429s)
        harness_cfg = config.get("harness", {})
        max_retries = harness_cfg.get("max_retries", 3)
        base_delay = harness_cfg.get("base_delay", 2.0)

        raw_output = retry_with_backoff(
            architecture.run,
            task,
            max_retries=max_retries,
            base_delay=base_delay,
        )

        result["output"] = str(raw_output)

        # Evaluate
        result["eval_result"] = evaluate(task, result["output"])

    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["output"] = traceback.format_exc()

    elapsed = time.time() - start_time

    # Collect metrics
    result["metrics"] = collect_run_metrics(
        model_config=model_config,
        elapsed_seconds=elapsed,
        tool_calls=tool_reg.call_counts,
    )

    return result


def run_benchmark(
    tasks: list[dict[str, Any]],
    architectures: list[Any],
    config: dict[str, Any] | None = None,
    db_path: str | None = None,
    dry_run: bool = False,
    task_filter: list[str] | None = None,
    model_filter: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Run the full benchmark: all tasks × architectures × enabled models.

    Parameters
    ----------
    tasks : list[dict]
        Task definitions.
    architectures : list
        Architecture instances with a ``.run(task)`` method.
    config : dict | None
        Config dict; loaded from default path if None.
    db_path : str | None
        SQLite database path for persisting results.
    dry_run : bool
        If True, print plan but don't execute.
    task_filter : list[str] | None
        Only run tasks with these IDs.
    model_filter : list[str] | None
        Only run these model names.

    Returns
    -------
    list[dict] — collected results from all runs.
    """
    if config is None:
        config = load_config()

    models = get_enabled_models(config)
    if model_filter:
        models = [m for m in models if m["name"] in model_filter]

    if task_filter:
        tasks = [t for t in tasks if t.get("id") in task_filter]

    total = len(tasks) * len(architectures) * len(models)

    if dry_run:
        print(f"[DRY RUN] Would execute {total} runs:")
        print(f"  Tasks: {len(tasks)}")
        print(f"  Architectures: {len(architectures)}")
        print(f"  Models: {len(models)}")
        for m in models:
            print(f"    - {m['name']} ({m.get('provider', '?')})")
        return []

    # Open DB for checkpoint support
    db = MetricsDB(db_path) if db_path else None

    results: list[dict[str, Any]] = []
    run_idx = 0

    for model_cfg in models:
        for arch in architectures:
            arch_name = getattr(arch, "name", arch.__class__.__name__)
            for task in tasks:
                run_idx += 1
                task_id = task.get("id", "unknown")

                # Checkpoint: skip if already completed
                if db and db.run_exists(
                    task_id=task_id,
                    model=model_cfg["name"],
                    architecture=arch_name,
                ):
                    print(
                        f"  [{run_idx}/{total}] SKIP "
                        f"{task_id} / {arch_name} / {model_cfg['name']} "
                        "(already in DB)"
                    )
                    continue

                print(
                    f"  [{run_idx}/{total}] "
                    f"{task_id} / {arch_name} / {model_cfg['name']} ..."
                )

                result = run_single(task, arch, model_cfg, config)
                results.append(result)

                # Persist
                if db:
                    db.insert_run(result)

    if db:
        db.close()

    return results
