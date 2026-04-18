"""
Single-agent ReAct implementation using LangChain when available, with a
minimal fallback loop if LangChain is not installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from architectures.base import BaseArchitecture, RunResult
from harness.config_loader import get_api_key
from tools.registry import ToolRegistry


@dataclass
class ReactAgent(BaseArchitecture):
    name: str = "react"
    max_iterations: int = 10
    stop_token: str = "Final Answer:"

    def run(self, task_prompt: str, tools: ToolRegistry, model_cfg: dict[str, Any]) -> RunResult:  # type: ignore[override]
        if not task_prompt:
            return RunResult(answer="", metadata={"error": "empty_prompt"})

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
            # Offline fallback: use tools directly without LLM calls
            answer = self._offline_react(task_prompt, tools)
            metadata["num_tool_calls"] = sum(tools.call_counts.values())
            return RunResult(answer=answer, metadata=metadata)

        try:
            from langchain_core.prompts import ChatPromptTemplate  # type: ignore[import]
        except Exception:
            answer = self._offline_react(task_prompt, tools)
            metadata["num_tool_calls"] = sum(tools.call_counts.values())
            return RunResult(answer=answer, metadata=metadata)

        llm = self._build_llm(provider=provider, model_name=model_name)
        langchain_tools = tools.as_langchain_tools()

        # Try to use LangChain agent with tools
        try:
            from langchain.agents import AgentExecutor, create_react_agent  # type: ignore[import]
            from langchain_core.prompts import PromptTemplate

            tool_names = ", ".join(t.name for t in langchain_tools)
            tool_descs = "\n".join(f"- {t.name}: {t.description}" for t in langchain_tools)

            react_prompt = PromptTemplate.from_template(
                "Answer the following question using the available tools.\n\n"
                "Tools available:\n{tools}\n\n"
                "Tool names: {tool_names}\n\n"
                "Use the following format:\n"
                "Question: the input question\n"
                "Thought: reason about what to do\n"
                "Action: the tool name\n"
                "Action Input: the input to the tool\n"
                "Observation: the tool result\n"
                "... (repeat Thought/Action/Observation as needed)\n"
                "Thought: I now know the final answer\n"
                "Final Answer: the final answer\n\n"
                "Question: {input}\n"
                "Thought: {agent_scratchpad}"
            )

            agent = create_react_agent(llm, langchain_tools, react_prompt)
            executor = AgentExecutor(
                agent=agent,
                tools=langchain_tools,
                max_iterations=self.max_iterations,
                handle_parsing_errors=True,
                verbose=False,
            )
            result = executor.invoke({"input": task_prompt})
            text = result.get("output", "")
            metadata["num_llm_calls"] = self.max_iterations  # approximate
        except Exception:
            # Fallback to simple one-shot LLM call
            from langchain_core.runnables import RunnablePassthrough

            sys_prompt = (
                "You are a helpful problem-solving agent. "
                "Answer the question directly and concisely. "
                f"Respond with '{self.stop_token} <answer>'."
            )
            prompt = ChatPromptTemplate.from_messages([
                ("system", sys_prompt),
                ("human", "{input}"),
            ])
            chain = {"input": RunnablePassthrough()} | prompt | llm
            resp = chain.invoke({"input": task_prompt})
            text = resp.content if hasattr(resp, "content") else str(resp)
            metadata["num_llm_calls"] = 1
        metadata["num_tool_calls"] = sum(tools.call_counts.values())

        return RunResult(answer=str(text), metadata=metadata)

    def _build_llm(self, provider: str, model_name: str):
        temperature = 0.0
        if provider == "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(model=model_name, temperature=temperature)
        if provider == "groq":
            from langchain_groq import ChatGroq

            return ChatGroq(model=model_name, temperature=temperature)
        if provider == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(model=model_name, temperature=temperature)
        if provider == "mistral":
            from langchain_mistralai import ChatMistralAI

            return ChatMistralAI(model=model_name, temperature=temperature)
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model_name, temperature=temperature)

    def _offline_react(self, task_prompt: str, tools: ToolRegistry) -> str:
        """Offline fallback: use tools directly without LLM calls."""
        # Try search
        search_results = tools.search(task_prompt[:100], max_results=3)
        if search_results:
            snippets = " | ".join(r.get("snippet", "")[:100] for r in search_results[:2])
            return f"(offline-react) {snippets[:300]}"

        # Try RAG
        rag_results = tools.rag(task_prompt[:100], k=2)
        if rag_results:
            return f"(offline-react) {rag_results[0][:300]}"

        return f"(offline-react) {task_prompt[:200]}"

