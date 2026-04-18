"""
Task loading, validation, and answer-evaluation helpers.
"""

import json
import re
from pathlib import Path
from typing import Any


def load_tasks(path: str | Path) -> list[dict[str, Any]]:
    """Load tasks from a JSON file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Task file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError("Task file must contain a JSON array of tasks")
    return data


def validate_tasks(tasks: list[dict[str, Any]]) -> list[str]:
    """Validate a list of task dicts. Returns list of error strings."""
    errors: list[str] = []
    required_keys = {"id", "question", "expected_answer", "eval_strategy"}
    valid_strategies = {"exact_match", "numeric_tolerance", "code_output", "set_match"}

    for i, task in enumerate(tasks):
        if not isinstance(task, dict):
            errors.append(f"Task {i}: not a dict")
            continue
        missing = required_keys - set(task.keys())
        if missing:
            errors.append(f"Task {i} (id={task.get('id', '?')}): missing keys {missing}")
        strategy = task.get("eval_strategy", "")
        if strategy and strategy not in valid_strategies:
            errors.append(
                f"Task {i} (id={task.get('id', '?')}): " 
                f"invalid eval_strategy '{strategy}'" 
            )
    return errors


def check_train_test_overlap(
    train: list[dict[str, Any]],
    test: list[dict[str, Any]],
) -> list[str]:
    """Return task IDs that appear in both train and test sets."""
    train_ids = {t.get("id") for t in train if "id" in t}
    test_ids = {t.get("id") for t in test if "id" in t}
    return sorted(train_ids & test_ids)


def _normalize_text(text: str) -> str:
    """Lowercase, strip whitespace and punctuation for comparison."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s.]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _extract_final_answer(text: str) -> str:
    """Pull the final answer from agent output."""
    patterns = [
        r"(?i)final\s+answer\s*:\s*(.+)",
        r"(?i)the\s+answer\s+is\s*:?\s*(.+)",
        r"(?i)answer\s*:\s*(.+)",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            answer = m.group(1).strip()
            sentence = re.match(r"(.+?)(?:\.(?!\d)|$)", answer)
            return sentence.group(1).strip() if sentence else answer

    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def exact_match(predicted: str, expected: str, params: dict[str, Any]) -> dict[str, Any]:
    """Case-insensitive exact match after normalization."""
    pred_norm = _normalize_text(_extract_final_answer(predicted))
    exp_norm = _normalize_text(expected)
    return {
        "correct": pred_norm == exp_norm,
        "predicted_normalized": pred_norm,
        "expected_normalized": exp_norm,
    }


def numeric_tolerance(predicted: str, expected: str, params: dict[str, Any]) -> dict[str, Any]:
    """Check if predicted number is within tolerance of expected."""
    tolerance = params.get("tolerance", 0.01)
    pred_text = _extract_final_answer(predicted)

    pred_nums = re.findall(r"-?\d+\.?\d*", pred_text)
    exp_nums = re.findall(r"-?\d+\.?\d*", expected)

    if not pred_nums or not exp_nums:
        return {
            "correct": False,
            "reason": "Could not extract numeric values",
            "predicted_raw": pred_text,
            "expected_raw": expected,
        }

    pred_val = float(pred_nums[-1])
    exp_val = float(exp_nums[-1])

    if exp_val == 0:
        is_correct = abs(pred_val) < tolerance
    else:
        is_correct = abs(pred_val - exp_val) / abs(exp_val) <= tolerance

    return {
        "correct": is_correct,
        "predicted_value": pred_val,
        "expected_value": exp_val,
        "tolerance": tolerance,
    }


def code_output_match(predicted: str, expected: str, params: dict[str, Any]) -> dict[str, Any]:
    """Compare code execution output."""
    ignore_case = params.get("ignore_case", True)
    pred = _extract_final_answer(predicted).strip()
    exp = expected.strip()

    if ignore_case:
        pred = pred.lower()
        exp = exp.lower()

    return {
        "correct": pred == exp,
        "predicted_stripped": pred,
        "expected_stripped": exp,
    }


def set_match(predicted: str, expected: str, params: dict[str, Any]) -> dict[str, Any]:
    """Compare unordered sets of items."""
    separator = params.get("separator", r"[,\n]")
    pred_text = _extract_final_answer(predicted)

    pred_items = {_normalize_text(x) for x in re.split(separator, pred_text) if x.strip()}
    exp_items = {_normalize_text(x) for x in re.split(separator, expected) if x.strip()}

    return {
        "correct": pred_items == exp_items,
        "predicted_items": sorted(pred_items),
        "expected_items": sorted(exp_items),
        "missing": sorted(exp_items - pred_items),
        "extra": sorted(pred_items - exp_items),
    }


EVALUATORS = {
    "exact_match": exact_match,
    "numeric_tolerance": numeric_tolerance,
    "code_output": code_output_match,
    "set_match": set_match,
}


def evaluate(task: dict[str, Any], agent_output: str) -> dict[str, Any]:
    """Evaluate an agent output against a task expected answer."""
    strategy = task.get("eval_strategy", "exact_match")
    expected = str(task.get("expected_answer", ""))
    params = task.get("eval_params", {})

    evaluator = EVALUATORS.get(strategy)
    if evaluator is None:
        return {
            "correct": False,
            "error": f"Unknown eval_strategy: {strategy}",
        }

    return evaluator(agent_output, expected, params)
