# AgentCost

> **Cost–Reliability Pareto Frontier of Agentic LLM Architectures**

Systematic benchmark comparing single-agent **ReAct**, multi-agent **CrewAI**, and declarative **DSPy** pipelines across budget and frontier model tiers — measuring cost, accuracy, latency, and variance to produce actionable Pareto frontiers for architecture selection.

---

## Quick Start

```bash
# 1. Clone & enter
git clone <repo-url> && cd Agent_cost

# 2. Create virtual environment
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux/Mac

# 3. Install dependencies
pip install -e ".[dev]"

# 4. Configure API keys
cp .env.example .env     # then edit .env with your keys

# 5. Verify environment
python agent_cost/scripts/verify_environment.py

# 6. Run tests
pytest tests/ -v

# 7. Run full benchmark (or --dry-run first)
python -m agent_cost.scripts.run_all --dry-run
python -m agent_cost.scripts.run_all
```

## Project Structure

```
agent_cost/
├── architectures/    # ReAct, CrewAI, DSPy implementations
├── tools/            # Shared tool registry (search, calc, code, RAG, file I/O)
├── tasks/            # Task suite, evaluation strategies, docs for RAG
├── metrics/          # Cost calculator, metrics collector, SQLite DB
├── harness/          # Config loader, retry logic, benchmark runner
├── analysis/         # Pareto frontier, statistics, visualization
├── scripts/          # CLI entry points (verify, audit, smoke, run_all)
├── report/           # Technical report (generated)
└── outputs/          # Figures, metrics.db, CSV exports
```

## Architectures

| Architecture | Type | Key Idea |
|---|---|---|
| **ReAct** | Single-agent loop | Thought → Action → Observation → repeat |
| **CrewAI** | Multi-agent crew | Planner → Researcher → Executor (3 agents) |
| **DSPy** | Declarative compiled | Signatures + BootstrapFewShot optimizer |

## Model Tiers

| Tier | Models | Pricing |
|---|---|---|
| Budget | Gemini 2.0 Flash, Llama 3.1 70B (Groq) | Free |
| Frontier | GPT-4o, Claude Sonnet 4 | $2.50–$15/1M tokens |

## Key Commands

```bash
# Environment check
python agent_cost/scripts/verify_environment.py

# Phase 0/1 audit (task suite validation)
python agent_cost/scripts/phase01_audit.py

# Quick smoke test
python agent_cost/scripts/smoke_architectures.py

# Full benchmark
python -m agent_cost.scripts.run_all

# Filtered run
python -m agent_cost.scripts.run_all --models gemini_flash --tasks factoid_01
```

## Testing

```bash
pytest tests/ -v              # all tests
pytest tests/ -v --tb=short   # compact output
pytest tests/ -k pareto       # filter by name
```

## License

MIT
