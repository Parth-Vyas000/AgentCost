"""Tests for the evaluation module."""
import sys
import json
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent_cost"))

from tasks.evaluation import (
    _normalize_text, _extract_final_answer,
    exact_match, numeric_tolerance, code_output_match, set_match,
    evaluate, validate_tasks, check_train_test_overlap, load_tasks,
)


def test_normalize_text():
    assert _normalize_text("  Hello  World  ") == "hello world"
    assert _normalize_text("") == ""


def test_extract_final_answer():
    assert _extract_final_answer("Final Answer: 1648") == "1648"
    assert _extract_final_answer("The answer is 42.5") == "42.5"
    assert _extract_final_answer("just text") == "just text"
    assert _extract_final_answer("") == ""


def test_extract_final_answer_decimal():
    assert _extract_final_answer("Final Answer: 42.5") == "42.5"
    assert _extract_final_answer("Answer: 3.14159") == "3.14159"


def test_exact_match_correct():
    result = exact_match("1648", "1648", {})
    assert result["correct"] is True


def test_exact_match_case_insensitive():
    result = exact_match("PARIS", "paris", {})
    assert result["correct"] is True


def test_exact_match_wrong():
    result = exact_match("wrong", "right", {})
    assert result["correct"] is False


def test_exact_match_with_prefix():
    result = exact_match("Final Answer: 1648", "1648", {})
    assert result["correct"] is True


def test_exact_match_whitespace():
    result = exact_match("  1648  ", "1648", {})
    assert result["correct"] is True


def test_numeric_tolerance_exact():
    result = numeric_tolerance("3.14", "3.14", {})
    assert result["correct"] is True


def test_numeric_tolerance_within():
    result = numeric_tolerance("3.15", "3.14", {"tolerance": 0.02})
    assert result["correct"] is True


def test_numeric_tolerance_outside():
    result = numeric_tolerance("3.15", "3.14", {"tolerance": 0.001})
    assert result["correct"] is False


def test_numeric_tolerance_from_text():
    result = numeric_tolerance("The answer is 42.5", "42.5", {"tolerance": 0.1})
    assert result["correct"] is True


def test_numeric_no_number():
    result = numeric_tolerance("not a number", "42", {})
    assert result["correct"] is False


def test_code_output_match_case():
    result = code_output_match("hello world", "Hello World", {})
    assert result["correct"] is True


def test_code_output_match_wrong():
    result = code_output_match("foo", "bar", {})
    assert result["correct"] is False


def test_set_match_reordered():
    result = set_match("a, b, c", "c, b, a", {})
    assert result["correct"] is True


def test_set_match_missing():
    result = set_match("a, b", "a, b, c", {})
    assert result["correct"] is False


def test_set_match_case():
    result = set_match("x, y, z", "X, Y, Z", {})
    assert result["correct"] is True


def test_evaluate_exact():
    task = {"expected_answer": "1648", "eval_strategy": "exact_match"}
    result = evaluate(task, "1648")
    assert result["correct"] is True


def test_evaluate_numeric():
    task = {
        "expected_answer": "3.14",
        "eval_strategy": "numeric_tolerance",
        "eval_params": {"tolerance": 0.02},
    }
    result = evaluate(task, "3.15")
    assert result["correct"] is True


def test_evaluate_unknown_strategy():
    task = {"expected_answer": "x", "eval_strategy": "unknown_type"}
    result = evaluate(task, "x")
    assert result["correct"] is False
    assert "error" in result


def test_validate_tasks_good():
    good = {
        "id": "t1",
        "question": "What is 2+2?",
        "expected_answer": "4",
        "eval_strategy": "exact_match",
    }
    errors = validate_tasks([good])
    assert errors == []


def test_validate_tasks_missing_keys():
    bad = {"id": "t2"}
    errors = validate_tasks([bad])
    assert len(errors) > 0


def test_validate_tasks_bad_strategy():
    bad = {
        "id": "t3",
        "question": "Q?",
        "expected_answer": "A",
        "eval_strategy": "nonexistent",
    }
    errors = validate_tasks([bad])
    assert len(errors) > 0


def test_train_test_overlap_none():
    assert check_train_test_overlap([{"id": "t1"}], [{"id": "t3"}]) == []


def test_train_test_overlap_detected():
    overlap = check_train_test_overlap([{"id": "t1"}], [{"id": "t1"}])
    assert "t1" in overlap


def test_load_tasks_missing_file():
    import pytest
    with pytest.raises(FileNotFoundError):
        load_tasks(Path("/nonexistent/tasks.json"))


def test_load_tasks_valid():
    tasks = [{"id": "t1", "question": "Q", "expected_answer": "A", "eval_strategy": "exact_match"}]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(tasks, f)
        f.flush()
        loaded = load_tasks(Path(f.name))
    assert len(loaded) == 1
    assert loaded[0]["id"] == "t1"
