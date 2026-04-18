"""
Unified shared tool registry for all architectures.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from harness.config_loader import PROJECT_ROOT, load_config
from tools.calculator_tool import calculate
from tools.code_exec_tool import execute_code
from tools.file_io_tool import safe_read_file, safe_write_file
from tools.rag_tool import LocalRetriever
from tools.search_tool import search_web


ToolFn = Callable[..., Any]


@dataclass
class ToolCallLog:
    tool_name: str
    tool_input: dict[str, Any]
    tool_output: Any
    latency_ms: float
    success: bool


@dataclass
class ToolRegistry:
    docs_root: Path
    write_root: Path
    search_max_results: int = 5
    search_timeout_seconds: int = 10
    search_primary: str = "duckduckgo"
    search_fallback: str = "tavily"
    code_timeout_seconds: int = 30
    code_max_output_bytes: int = 10000
    retriever: LocalRetriever | None = None
    call_logs: list[ToolCallLog] = field(default_factory=list)
    call_counts: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_config(cls, config: dict[str, Any] | None = None) -> "ToolRegistry":
        cfg = config or load_config()
        tools_cfg = cfg.get("tools", {})
        rag_cfg = tools_cfg.get("rag", {})
        docs_root = PROJECT_ROOT / rag_cfg.get("docs_path", "tasks/docs")
        write_root = PROJECT_ROOT / "outputs" / "tool_io"
        write_root.mkdir(parents=True, exist_ok=True)
        retriever = LocalRetriever(docs_root=docs_root)

        search_cfg = tools_cfg.get("search", {})
        code_cfg = tools_cfg.get("code_exec", {})

        return cls(
            docs_root=docs_root,
            write_root=write_root,
            search_max_results=int(search_cfg.get("max_results", 5)),
            search_timeout_seconds=int(search_cfg.get("timeout_seconds", 10)),
            search_primary=str(search_cfg.get("primary", "duckduckgo")),
            search_fallback=str(search_cfg.get("fallback", "tavily")),
            code_timeout_seconds=int(code_cfg.get("timeout_seconds", 30)),
            code_max_output_bytes=int(code_cfg.get("max_output_bytes", 10000)),
            retriever=retriever,
        )

    def _record(self, tool_name: str, tool_input: dict[str, Any], output: Any, started: float) -> Any:
        latency_ms = (time.perf_counter() - started) * 1000.0
        success = not (isinstance(output, str) and output.startswith("Error:"))
        self.call_logs.append(
            ToolCallLog(
                tool_name=tool_name,
                tool_input=tool_input,
                tool_output=output,
                latency_ms=latency_ms,
                success=success,
            )
        )
        self.call_counts[tool_name] = self.call_counts.get(tool_name, 0) + 1
        return output

    # Tool functions
    def search(self, query: str, max_results: int | None = None) -> list[dict[str, Any]]:
        started = time.perf_counter()
        output = search_web(
            query=query,
            max_results=max_results or self.search_max_results,
            timeout_seconds=self.search_timeout_seconds,
            primary=self.search_primary,
            fallback=self.search_fallback,
        )
        return self._record("search", {"query": query, "max_results": max_results}, output, started)

    def calculator(self, expression: str) -> str:
        started = time.perf_counter()
        output = calculate(expression)
        return self._record("calculator", {"expression": expression}, output, started)

    def code_exec(self, code: str, language: str = "python", timeout: int | None = None) -> dict[str, Any]:
        started = time.perf_counter()
        output = execute_code(
            code=code,
            language=language,
            timeout=timeout or self.code_timeout_seconds,
            max_output_bytes=self.code_max_output_bytes,
        )
        return self._record("code_exec", {"language": language}, output, started)

    def rag(self, query: str, k: int = 3) -> list[str]:
        started = time.perf_counter()
        retriever = self.retriever or LocalRetriever(self.docs_root)
        output = retriever.retrieve(query=query, k=k)
        return self._record("rag", {"query": query, "k": k}, output, started)

    def read_file(self, path: str) -> str:
        started = time.perf_counter()
        output = safe_read_file(path=path, docs_root=self.docs_root)
        return self._record("read_file", {"path": path}, output, started)

    def write_file(self, path: str, content: str) -> str:
        started = time.perf_counter()
        output = safe_write_file(path=path, content=content, output_root=self.write_root)
        return self._record("write_file", {"path": path, "content_length": len(content or "")}, output, started)

    def get_tool_map(self) -> dict[str, ToolFn]:
        return {
            "search": self.search,
            "calculator": self.calculator,
            "code_exec": self.code_exec,
            "rag": self.rag,
            "read_file": self.read_file,
            "write_file": self.write_file,
        }

    def as_langchain_tools(self) -> list[Any]:
        tool_map = self.get_tool_map()
        try:
            from langchain_core.tools import Tool
        except Exception:
            return [SimpleTool(name=n, description=f"{n} tool", func=f) for n, f in tool_map.items()]
        return [Tool(name=name, description=f"{name} tool", func=fn) for name, fn in tool_map.items()]

    def as_crewai_tools(self) -> list[Any]:
        tool_map = self.get_tool_map()
        try:
            from crewai.tools import BaseTool

            class _WrappedTool(BaseTool):
                name: str
                description: str
                _fn: ToolFn

                def _run(self, *args: Any, **kwargs: Any) -> Any:
                    return self._fn(*args, **kwargs)

            tools = []
            for name, fn in tool_map.items():
                t = _WrappedTool()
                t.name = name
                t.description = f"{name} tool"
                t._fn = fn
                tools.append(t)
            return tools
        except Exception:
            return [SimpleTool(name=n, description=f"{n} tool", func=f) for n, f in tool_map.items()]

    def as_dspy_tools(self) -> dict[str, ToolFn]:
        return self.get_tool_map()


@dataclass
class SimpleTool:
    name: str
    description: str
    func: ToolFn
