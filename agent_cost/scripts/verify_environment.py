"""
Phase 0 — Environment verification script.

Checks:
  1. Python version >= 3.11
  2. All required packages importable
  3. API key availability (which are set)
  4. DuckDuckGo search works (free, no key)
  5. Tool registry instantiation
  6. Architecture imports
  7. Config loads correctly

Usage:
    cd agent_cost
    python scripts/verify_environment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure agent_cost/ is on sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _ok(msg: str) -> None:
    print(f"  ✓ {msg}")


def _fail(msg: str) -> None:
    print(f"  ✗ {msg}")


def _warn(msg: str) -> None:
    print(f"  ⚠ {msg}")


def check_python_version() -> bool:
    v = sys.version_info
    ok = v >= (3, 11)
    if ok:
        _ok(f"Python {v.major}.{v.minor}.{v.micro}")
    else:
        _fail(f"Python {v.major}.{v.minor}.{v.micro} — need >= 3.11")
    return ok


def check_core_imports() -> int:
    """Check critical packages. Returns count of failures."""
    packages = {
        "yaml": "pyyaml",
        "dotenv": "python-dotenv",
        "tenacity": "tenacity",
        "pandas": "pandas",
        "numpy": "numpy",
        "scipy": "scipy",
        "matplotlib": "matplotlib",
        "seaborn": "seaborn",
    }
    fails = 0
    for module, pip_name in packages.items():
        try:
            __import__(module)
            _ok(f"import {module}")
        except ImportError:
            _fail(f"import {module} — install with: pip install {pip_name}")
            fails += 1
    return fails


def check_llm_frameworks() -> int:
    """Check LLM framework packages."""
    frameworks = {
        "langchain_core": "langchain-core",
        "langchain_openai": "langchain-openai",
        "duckduckgo_search": "duckduckgo-search",
    }
    optional = {
        "langchain_groq": "langchain-groq",
        "langchain_google_genai": "langchain-google-genai",
        "crewai": "crewai",
        "dspy": "dspy-ai",
        "groq": "groq",
        "google.generativeai": "google-generativeai",
    }

    fails = 0
    for module, pip_name in frameworks.items():
        try:
            __import__(module)
            _ok(f"import {module}")
        except ImportError:
            _fail(f"import {module} — install with: pip install {pip_name}")
            fails += 1

    for module, pip_name in optional.items():
        try:
            __import__(module)
            _ok(f"import {module} (optional)")
        except ImportError:
            _warn(f"import {module} not available — pip install {pip_name}")

    return fails


def check_api_keys() -> None:
    """Show which API keys are configured."""
    from harness.config_loader import get_api_key

    providers = ["google", "groq", "openai", "anthropic", "mistral", "tavily"]
    found = 0
    for provider in providers:
        key = get_api_key(provider)
        if key:
            masked = key[:4] + "..." + key[-4:] if len(key) > 10 else "****"
            _ok(f"{provider.upper()} API key: {masked}")
            found += 1
        else:
            _warn(f"{provider.upper()} API key: not set")

    if found == 0:
        _warn("No API keys found. Copy .env.example to .env and add at least one free-tier key.")
    else:
        _ok(f"{found} API key(s) configured")


def check_duckduckgo_search() -> bool:
    """Test DuckDuckGo search (free, no API key needed)."""
    try:
        from tools.search_tool import _search_duckduckgo
        results = _search_duckduckgo("Treaty of Westphalia year", max_results=2)
        if results:
            _ok(f"DuckDuckGo search works — got {len(results)} result(s)")
            return True
        else:
            _warn("DuckDuckGo search returned empty (might be rate-limited, try again)")
            return False
    except Exception as exc:
        _fail(f"DuckDuckGo search failed: {exc}")
        return False


def check_config() -> bool:
    """Verify config.yaml loads and validates."""
    from harness.config_loader import load_config, validate_config, get_enabled_models

    config = load_config()
    issues = validate_config(config)

    # Separate key warnings from real errors
    real_errors = [i for i in issues if "API key" not in i]
    key_warnings = [i for i in issues if "API key" in i]

    if real_errors:
        for e in real_errors:
            _fail(e)
        return False

    for w in key_warnings:
        _warn(w)

    enabled = get_enabled_models(config)
    if enabled:
        names = [m.get("name", "?") for m in enabled]
        _ok(f"Config valid — {len(enabled)} model(s) enabled: {', '.join(names)}")
    else:
        _warn("Config valid but no models enabled — enable at least one in config.yaml")

    return True


def check_tool_registry() -> bool:
    """Test tool registry instantiation."""
    try:
        from tools.registry import ToolRegistry
        tools = ToolRegistry.from_config()
        tool_map = tools.get_tool_map()
        _ok(f"ToolRegistry created — {len(tool_map)} tools: {', '.join(tool_map.keys())}")
        return True
    except Exception as exc:
        _fail(f"ToolRegistry failed: {exc}")
        return False


def check_architectures() -> bool:
    """Test architecture class imports."""
    try:
        from architectures.base import BaseArchitecture, RunResult
        from architectures.react_agent import ReactAgent
        from architectures.crew_agent import CrewArchitecture
        from architectures.dspy_pipeline import DspyPipeline

        for cls in [ReactAgent, CrewArchitecture, DspyPipeline]:
            instance = cls()
            _ok(f"Architecture '{instance.name}' loaded")
        return True
    except Exception as exc:
        _fail(f"Architecture import failed: {exc}")
        return False


def check_project_structure() -> int:
    """Verify critical files exist."""
    required = [
        PROJECT_ROOT / "config.yaml",
        PROJECT_ROOT / "harness" / "config_loader.py",
        PROJECT_ROOT / "harness" / "runner.py",
        PROJECT_ROOT / "harness" / "retry.py",
        PROJECT_ROOT / "tasks" / "evaluation.py",
        PROJECT_ROOT / "tools" / "registry.py",
        PROJECT_ROOT / "tools" / "search_tool.py",
        PROJECT_ROOT / "tools" / "calculator_tool.py",
        PROJECT_ROOT / "tools" / "code_exec_tool.py",
        PROJECT_ROOT / "tools" / "rag_tool.py",
        PROJECT_ROOT / "tools" / "file_io_tool.py",
        PROJECT_ROOT / "architectures" / "base.py",
        PROJECT_ROOT / "architectures" / "react_agent.py",
        PROJECT_ROOT / "architectures" / "crew_agent.py",
        PROJECT_ROOT / "architectures" / "dspy_pipeline.py",
        PROJECT_ROOT / "metrics" / "db.py",
        PROJECT_ROOT / "metrics" / "collector.py",
        PROJECT_ROOT / "metrics" / "cost_calculator.py",
    ]
    missing = 0
    for p in required:
        if p.exists():
            pass  # Don't print every file — too verbose
        else:
            _fail(f"Missing: {p.relative_to(PROJECT_ROOT)}")
            missing += 1

    if missing == 0:
        _ok(f"All {len(required)} critical files present")
    return missing


def main() -> int:
    print("=" * 60)
    print("  AgentCost — Phase 0 Environment Verification")
    print("=" * 60)

    all_ok = True

    print("\n[1] Python Version")
    if not check_python_version():
        all_ok = False

    print("\n[2] Core Dependencies")
    if check_core_imports() > 0:
        all_ok = False

    print("\n[3] LLM Frameworks")
    check_llm_frameworks()  # Optional failures don't block

    print("\n[4] API Keys")
    check_api_keys()

    print("\n[5] Project Structure")
    if check_project_structure() > 0:
        all_ok = False

    print("\n[6] Config Validation")
    if not check_config():
        all_ok = False

    print("\n[7] Tool Registry")
    if not check_tool_registry():
        all_ok = False

    print("\n[8] Architecture Imports")
    if not check_architectures():
        all_ok = False

    print("\n[9] DuckDuckGo Search (free)")
    check_duckduckgo_search()

    print("\n" + "=" * 60)
    if all_ok:
        print("  Phase 0 PASSED — environment is ready")
    else:
        print("  Phase 0 has issues — see failures above")
    print("=" * 60)

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
