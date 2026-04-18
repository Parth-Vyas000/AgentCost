"""
AgentCost - Phase 0/1 audit checks.

Runs deterministic validation for:
- Phase 0: structure + config baseline
- Phase 1: task suite schema, distribution, overlap, and numeric sanity

Usage:
    python -m scripts.phase01_audit
    python scripts/phase01_audit.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

# Add package root for local imports.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from harness.config_loader import load_config, validate_config  # noqa: E402
from tasks.evaluation import (  # noqa: E402
    check_train_test_overlap,
    load_tasks,
    validate_tasks,
)


def _ok(message: str) -> None:
    print(f"  [OK] {message}")


def _warn(message: str) -> None:
    print(f"  [WARN] {message}")


def _fail(message: str) -> None:
    print(f"  [FAIL] {message}")


def _check_required_paths() -> list[str]:
    required = [
        PROJECT_ROOT / "pyproject.toml",
        PROJECT_ROOT / "config.yaml",
        PROJECT_ROOT / ".env.example",
        PROJECT_ROOT / "tasks" / "tasks.json",
        PROJECT_ROOT / "tasks" / "tasks_train.json",
        PROJECT_ROOT / "tasks" / "evaluation.py",
        PROJECT_ROOT / "tasks" / "README.md",
        PROJECT_ROOT / "tools" / "__init__.py",
        PROJECT_ROOT / "architectures" / "__init__.py",
        PROJECT_ROOT / "harness" / "__init__.py",
        PROJECT_ROOT / "metrics" / "__init__.py",
        PROJECT_ROOT / "analysis" / "__init__.py",
    ]
    errors: list[str] = []
    for path in required:
        if not path.exists():
            errors.append(f"Missing required path: {path}")
    return errors


def _check_task_distribution(tasks: list[dict]) -> list[str]:
    errors: list[str] = []
    if len(tasks) != 30:
        errors.append(f"Expected 30 benchmark tasks, found {len(tasks)}")

    by_category = {"factoid_qa": 0, "multi_step_reasoning": 0, "code_generation": 0}
    by_diff_per_cat = {k: {"easy": 0, "medium": 0, "hard": 0} for k in by_category}

    for task in tasks:
        cat = task["category"]
        diff = task["difficulty"]
        by_category[cat] += 1
        by_diff_per_cat[cat][diff] += 1

    expected_category = {"factoid_qa": 10, "multi_step_reasoning": 10, "code_generation": 10}
    if by_category != expected_category:
        errors.append(
            f"Category counts mismatch. Expected {expected_category}, found {by_category}"
        )

    expected_diff = {
        "factoid_qa": {"easy": 4, "medium": 3, "hard": 3},
        "multi_step_reasoning": {"easy": 3, "medium": 4, "hard": 3},
        "code_generation": {"easy": 3, "medium": 4, "hard": 3},
    }
    for cat, counts in by_diff_per_cat.items():
        if counts != expected_diff[cat]:
            errors.append(
                f"Difficulty counts mismatch for {cat}. "
                f"Expected {expected_diff[cat]}, found {counts}"
            )
    return errors


def _calc_expected_reasoning_values() -> dict[str, float]:
    return {
        "reasoning_04": 45 * (1.012 ** 5) + 32 * (1.025 ** 5),
        "reasoning_08": 100 + 2 * (70 + 49 + 34.3 + 24.01 + 16.807),
        "reasoning_09": 10000 * ((1 + 0.055 / 4) ** 12) - 10000,
        "reasoning_10": (85.5 + 85.5 * 0.085 + 85.5 * 0.2) / 3,
    }


def _check_numeric_sanity(tasks: list[dict]) -> list[str]:
    """Ensure key deterministic tasks have mathematically consistent ground truth."""
    errors: list[str] = []
    task_map = {t["id"]: t for t in tasks}
    expected = _calc_expected_reasoning_values()
    tolerances = {
        "reasoning_04": 0.6,
        "reasoning_08": 1.0,
        "reasoning_09": 5.0,
        "reasoning_10": 0.5,
    }

    for task_id, expected_value in expected.items():
        task = task_map.get(task_id)
        if task is None:
            errors.append(f"Missing sanity-check task: {task_id}")
            continue
        try:
            gt = float(str(task["ground_truth"]).replace(",", "").strip())
        except Exception:
            errors.append(f"Task {task_id} ground_truth is non-numeric: {task['ground_truth']}")
            continue
        tol = tolerances[task_id]
        if math.fabs(gt - expected_value) > tol:
            errors.append(
                f"Task {task_id} ground_truth={gt} inconsistent with expected "
                f"{expected_value:.4f} (tol={tol})"
            )
    return errors


def main() -> int:
    print("=" * 72)
    print("AgentCost - Phase 0/1 Audit")
    print("=" * 72)

    critical_errors: list[str] = []
    warnings: list[str] = []

    # Phase 0 checks
    print("\nPhase 0 checks")
    path_errors = _check_required_paths()
    if path_errors:
        critical_errors.extend(path_errors)
    else:
        _ok("Required project files and package skeleton are present")

    config = load_config()
    config_issues = validate_config(config)
    for issue in config_issues:
        if "has no valid API key" in issue:
            warnings.append(issue)
        else:
            critical_errors.append(issue)
    if not config_issues:
        _ok("Config schema and enabled model pricing checks passed")

    # Phase 1 checks
    print("\nPhase 1 checks")
    test_tasks = load_tasks(PROJECT_ROOT / "tasks" / "tasks.json")
    train_tasks = load_tasks(PROJECT_ROOT / "tasks" / "tasks_train.json")

    test_errors = validate_tasks(test_tasks)
    train_errors = validate_tasks(train_tasks)
    if not test_errors:
        _ok("Benchmark task schema is valid")
    else:
        critical_errors.extend([f"test_tasks: {e}" for e in test_errors])
    if not train_errors:
        _ok("Training task schema is valid")
    else:
        critical_errors.extend([f"train_tasks: {e}" for e in train_errors])

    dist_errors = _check_task_distribution(test_tasks)
    if dist_errors:
        critical_errors.extend(dist_errors)
    else:
        _ok("Task category and difficulty distribution match roadmap targets")

    overlap_warnings = check_train_test_overlap(test_tasks, train_tasks)
    critical_overlap = [w for w in overlap_warnings if "same prompt" in w or "ID overlap" in w]
    if critical_overlap:
        critical_errors.extend(critical_overlap)
    elif overlap_warnings:
        warnings.extend(overlap_warnings)
        _warn("No critical train/test overlap; minor overlaps were flagged")
    else:
        _ok("No train/test overlap detected")

    numeric_errors = _check_numeric_sanity(test_tasks)
    if numeric_errors:
        critical_errors.extend(numeric_errors)
    else:
        _ok("Deterministic numeric reasoning tasks are mathematically consistent")

    print("\nResults")
    if warnings:
        for warning in warnings:
            _warn(warning)
    if critical_errors:
        for error in critical_errors:
            _fail(error)
        print("\nStatus: FAILED (fix critical items above)")
        return 1

    print("  [OK] All Phase 0/1 checks passed")
    print("\nStatus: PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
