"""
Quick local smoke test for all architectures using the current config.

Usage:
    python -m scripts.smoke_architectures
"""

from __future__ import annotations

from architectures import CrewArchitecture, DspyPipeline, ReactAgent
from harness.config_loader import get_enabled_models, load_config
from tools.registry import ToolRegistry


def main() -> int:
    cfg = load_config()
    models = get_enabled_models(cfg)
    if not models:
        print("No enabled models in config.yaml; enable at least one budget model.")
        return 1

    tools = ToolRegistry.from_config(cfg)
    prompt = "What year was the Treaty of Westphalia signed? Answer with just the year."

    for model_key, model_cfg in models.items():
        print(f"\n=== Model: {model_key} ===")
        for arch in [ReactAgent(), CrewArchitecture(), DspyPipeline()]:
            res = arch.run(prompt, tools, model_cfg)
            print(f"[{arch.name}] -> {res.answer[:120]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

