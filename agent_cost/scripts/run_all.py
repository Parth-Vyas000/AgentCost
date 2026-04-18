"""
AgentCost — Full benchmark CLI.

Usage:
    python -m scripts.run_all                  # run everything
    python -m scripts.run_all --dry-run        # show plan only
    python -m scripts.run_all --models gemini_flash groq_llama
    python -m scripts.run_all --tasks factoid_01 reasoning_04
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from architectures import CrewArchitecture, DspyPipeline, ReactAgent  # noqa: E402
from harness.config_loader import load_config  # noqa: E402
from harness.runner import run_benchmark  # noqa: E402
from tasks.evaluation import load_tasks  # noqa: E402
from analysis.pareto import aggregate_by_config, compute_pareto_frontier  # noqa: E402
from analysis.visualize import generate_all_figures  # noqa: E402


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AgentCost benchmark runner")
    p.add_argument("--dry-run", action="store_true", help="Print plan without executing")
    p.add_argument("--models", nargs="*", default=None, help="Only run these model names")
    p.add_argument("--tasks", nargs="*", default=None, help="Only run these task IDs")
    p.add_argument("--db", default=None, help="SQLite DB path (default: from config)")
    p.add_argument("--skip-figures", action="store_true", help="Skip figure generation")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    cfg = load_config()

    tasks_path = PROJECT_ROOT / "tasks" / "tasks.json"
    if not tasks_path.exists():
        print(f"[ERROR] Task file not found: {tasks_path}")
        return 1

    tasks = load_tasks(tasks_path)
    architectures = [ReactAgent(), CrewArchitecture(), DspyPipeline()]
    db_path = args.db or cfg.get("harness", {}).get("db_path", "outputs/metrics.db")
    db_path_full = str(PROJECT_ROOT / db_path) if not Path(db_path).is_absolute() else db_path

    print("=" * 60)
    print("  AgentCost — Full Benchmark Run")
    print("=" * 60)

    results = run_benchmark(
        tasks=tasks,
        architectures=architectures,
        config=cfg,
        db_path=db_path_full,
        dry_run=args.dry_run,
        task_filter=args.tasks,
        model_filter=args.models,
    )

    if args.dry_run or not results:
        return 0

    # Post-run analysis
    print("\n--- Post-run analysis ---")
    summaries = aggregate_by_config(results)
    frontier = compute_pareto_frontier(summaries)

    print(f"Configurations tested: {len(summaries)}")
    print(f"Pareto-optimal configs: {len(frontier)}")
    for s in summaries:
        tag = " ★" if s in frontier else ""
        print(
            f"  {s['architecture']:>8}/{s['model']:<18} "
            f"acc={s['mean_accuracy']:.2%} ± {s['std_accuracy']:.2%}  "
            f"cost=${s['mean_cost']:.4f}{tag}"
        )

    if not args.skip_figures:
        fig_dir = PROJECT_ROOT / "outputs" / "figures"
        paths = generate_all_figures(results, summaries, frontier, fig_dir)
        print(f"\nFigures saved to {fig_dir}/:")
        for p in paths:
            print(f"  {p.name}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
