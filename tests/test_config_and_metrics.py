"""Tests for config_loader, cost_calculator, and metrics DB."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent_cost"))

from harness.config_loader import load_config, validate_config, get_enabled_models
from metrics.cost_calculator import calculate_cost, estimate_total_cost
from metrics.db import MetricsDB


def test_load_config():
    config = load_config()
    assert isinstance(config, dict)
    assert "models" in config
    assert "architectures" in config


def test_validate_config():
    config = load_config()
    errors = validate_config(config)
    assert len(errors) == 0, f"Config validation errors: {errors}"


def test_get_enabled_models():
    config = load_config()
    enabled = get_enabled_models(config)
    assert isinstance(enabled, list)
    assert len(enabled) >= 2


def test_calculate_cost_free():
    model_cfg = {"pricing": {"input_per_1k": 0.0, "output_per_1k": 0.0}}
    result = calculate_cost(model_cfg, input_tokens=1000, output_tokens=500)
    assert result["total_cost"] == 0.0


def test_calculate_cost_paid():
    model_cfg = {"pricing": {"input_per_1k": 2.50, "output_per_1k": 10.00}}
    result = calculate_cost(model_cfg, input_tokens=1000, output_tokens=1000)
    assert result["input_cost"] == 2.50
    assert result["output_cost"] == 10.00
    assert result["total_cost"] == 12.50


def test_estimate_total_cost():
    model_cfg = {"pricing": {"input_per_1k": 0.0, "output_per_1k": 0.0}}
    estimate = estimate_total_cost(model_cfg, num_tasks=30)
    assert estimate["total_estimated_cost"] == 0.0


def test_metrics_db():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = str(Path(tmpdir) / "test.db")
        db = MetricsDB(db_path)

        stats = db.summary_stats()
        assert stats["total_runs"] == 0

        assert db.run_exists("t1", "gpt-4o", "react") is False

        run_result = {
            "task_id": "t1",
            "model": "gpt-4o",
            "architecture": "react",
            "output": "1648",
            "eval_result": {"correct": True},
            "error": None,
            "metrics": {
                "elapsed_seconds": 2.5,
                "input_tokens": 100,
                "output_tokens": 50,
                "cost": {"input_cost": 0.001, "output_cost": 0.002, "total_cost": 0.003},
                "tool_calls": {"search": 2, "calculator": 1},
                "total_tool_calls": 3,
            },
        }
        row_id = db.insert_run(run_result)
        assert row_id is not None and row_id > 0

        assert db.run_exists("t1", "gpt-4o", "react") is True

        dup_id = db.insert_run(run_result)
        assert dup_id is None

        stats = db.summary_stats()
        assert stats["total_runs"] == 1
        assert stats["correct_runs"] == 1

        csv_path = str(Path(tmpdir) / "export.csv")
        n = db.export_csv(csv_path)
        assert n == 1
        assert Path(csv_path).exists()

        db.close()
