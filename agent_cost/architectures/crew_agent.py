"""
Multi-agent CrewAI implementation with planner, researcher, executor.
Falls back gracefully when CrewAI is not installed or no API keys exist.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from architectures.base import BaseArchitecture, RunResult
from harness.config_loader import get_api_key, load_config
from tools.registry import ToolRegistry


@dataclass
class CrewArchitecture(BaseArchitecture):
    name: str = "crewai"

    def run(self, task_prompt: str, tools: ToolRegistry, model_cfg: dict[str, Any]) -> RunResult:  # type: ignore[override]
        provider = model_cfg.get("provider", "")
        model_name = model_cfg.get("model_name", "")
        api_key = get_api_key(provider)
        metadata: dict[str, Any] = {
            "architecture": self.name,
            "model": model_name,
            "provider": provider,
            "num_llm_calls": 0,
            "num_tool_calls": 0,
            "intermediate_steps": [],
        }

        if not api_key:
            answer = f"(offline-crewai) PLAN/RESEARCH/EXEC: {task_prompt[:200]}"
            return RunResult(answer=answer, metadata=metadata)

        try:
            from crewai import Agent, Crew, Task, Process  # type: ignore[import]
        except Exception:
            # CrewAI not installed — run a simulated multi-step pipeline
            answer = self._offline_crew(task_prompt, tools)
            metadata["num_tool_calls"] = sum(tools.call_counts.values())
            return RunResult(answer=answer, metadata=metadata)

        cfg = load_config()
        arch_cfg = cfg.get("architectures", {}).get("crewai", {})
        max_iter_per_agent = int(arch_cfg.get("max_iterations_per_agent", 5))

        tool_map = tools.as_crewai_tools()

        search_tools = [t for t in tool_map if t.name in {"search", "rag"}]
        exec_tools = [t for t in tool_map if t.name in {"calculator", "code_exec"}]

        planner = Agent(
            role="Planner",
            goal="Decompose the task into clear, ordered steps.",
            backstory="You are a meticulous planner who thinks in numbered steps.",
            allow_delegation=False,
            verbose=False,
            max_iter=max_iter_per_agent,
        )
        researcher = Agent(
            role="Researcher",
            goal="Gather relevant information from tools and summarize succinctly.",
            backstory="You are a focused researcher using web and local docs.",
            tools=search_tools,
            allow_delegation=False,
            verbose=False,
            max_iter=max_iter_per_agent,
        )
        executor = Agent(
            role="Executor",
            goal="Use the plan and research to produce the final answer.",
            backstory="You are precise and concise; only output the final answer.",
            tools=exec_tools,
            allow_delegation=False,
            verbose=False,
            max_iter=max_iter_per_agent,
        )

        plan_task = Task(
            description=f"Plan how to solve: {task_prompt}",
            expected_output="A numbered list of steps to solve the problem.",
            agent=planner,
        )
        research_task = Task(
            description="Research any needed facts for the plan.",
            expected_output="A concise summary of relevant facts found.",
            agent=researcher,
        )
        exec_task = Task(
            description="Produce the final answer using the plan and research.",
            expected_output="The final answer to the original question.",
            agent=executor,
        )

        crew = Crew(
            agents=[planner, researcher, executor],
            tasks=[plan_task, research_task, exec_task],
            process=Process.sequential,
            verbose=False,
        )

        result = crew.kickoff()
        metadata["num_llm_calls"] = 3  # one per agent minimum
        metadata["num_tool_calls"] = sum(tools.call_counts.values())

        return RunResult(answer=str(result), metadata=metadata)

    def _offline_crew(self, task_prompt: str, tools: ToolRegistry) -> str:
        """Simulate a 3-agent crew using tools directly (no LLM, no CrewAI)."""
        # Step 1: Plan — just echo decomposition
        plan = f"Steps to solve: {task_prompt[:150]}"

        # Step 2: Research — try search tool
        search_results = tools.search(task_prompt[:100], max_results=3)
        snippets = " | ".join(r.get("snippet", "")[:80] for r in search_results[:2]) if search_results else "(no results)"

        # Step 3: Execute — combine
        answer = f"(offline-crewai) Based on: {snippets[:200]}"
        return answer

