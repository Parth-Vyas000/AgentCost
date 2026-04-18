"""
Declarative DSPy-style pipeline.

If dspy-ai is unavailable, falls back to a simple heuristic answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from architectures.base import BaseArchitecture, RunResult
from tasks.evaluation import load_tasks
from harness.config_loader import PROJECT_ROOT
from tools.registry import ToolRegistry


@dataclass
class DspyPipeline(BaseArchitecture):
    name: str = "dspy"

    def run(self, task_prompt: str, tools: ToolRegistry, model_cfg: dict[str, Any]) -> RunResult:  # type: ignore[override]
        model_name = model_cfg.get("model_name", "")
        metadata: dict[str, Any] = {
            "architecture": self.name,
            "model": model_name,
            "provider": model_cfg.get("provider", ""),
            "num_llm_calls": 0,
            "num_tool_calls": 0,
            "intermediate_steps": [],
        }

        try:
            import dspy  # type: ignore[import]
        except Exception:
            answer = f"(offline-dspy) {task_prompt[:200]}"
            return RunResult(answer=answer, metadata=metadata)

        train_path = PROJECT_ROOT / "tasks" / "tasks_train.json"
        train_tasks = load_tasks(train_path)

        examples = [{"question": t["prompt"], "answer": t["ground_truth"]} for t in train_tasks][:8]

        class QAProgram(dspy.Module):  # type: ignore[misc]
            def __init__(self):
                super().__init__()
                self.predict = dspy.Predict("question -> answer")

            def forward(self, question: str) -> Any:  # type: ignore[override]
                pred = self.predict(question=question)
                return pred

        class SimpleExample(dspy.Example):  # type: ignore[misc]
            pass

        dspy_examples = [SimpleExample(question=e["question"], answer=e["answer"]).with_inputs("question") for e in examples]

        program = QAProgram()
        optimizer = dspy.BootstrapFewShot()
        optimizer.compile(program, dspy_examples)

        pred = program(task_prompt)
        answer = getattr(pred, "answer", "")
        metadata["num_llm_calls"] = 1
        metadata["num_tool_calls"] = sum(tools.call_counts.values())

        return RunResult(answer=str(answer), metadata=metadata)

