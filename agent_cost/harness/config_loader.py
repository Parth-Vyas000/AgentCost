"""
Configuration loader for AgentCost benchmark.
Loads config.yaml and .env, provides helper accessors.
"""

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")


def _default_config() -> dict[str, Any]:
    """Minimal fallback config when no YAML exists."""
    return {
        "models": {},
        "architectures": {},
        "tools": {},
        "harness": {
            "max_retries": 3,
            "base_delay": 2.0,
            "timeout_seconds": 120,
        },
    }


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load configuration from a YAML file."""
    if path is None:
        path = PROJECT_ROOT / "agent_cost" / "config.yaml"
    path = Path(path)

    if not path.exists():
        return _default_config()

    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    defaults = _default_config()
    for key, value in defaults.items():
        cfg.setdefault(key, value)

    return cfg


def get_api_key(provider: str) -> str | None:
    """Return the API key for provider from environment variables."""
    env_var = f"{provider.upper()}_API_KEY"
    return os.environ.get(env_var)


def get_enabled_models(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Return list of model configs where enabled is True."""
    models = config.get("models", {})
    enabled = []
    for name, mcfg in models.items():
        if mcfg.get("enabled", False):
            entry = dict(mcfg)
            entry["name"] = name
            enabled.append(entry)
    return enabled


def get_models_by_tier(
    config: dict[str, Any], tier: str
) -> list[dict[str, Any]]:
    """Return enabled models matching the given tier."""
    return [
        m for m in get_enabled_models(config) if m.get("tier") == tier
    ]


def validate_config(config: dict[str, Any]) -> list[str]:
    """Validate a configuration dictionary. Returns list of error strings."""
    errors: list[str] = []

    required_sections = ["models", "architectures", "tools"]
    for section in required_sections:
        if section not in config:
            errors.append(f"Missing required section: {section}")

    models = config.get("models", {})
    for name, mcfg in models.items():
        if 'provider' not in mcfg:
            errors.append(f"Model '{name}' missing 'provider'")
        if 'model_name' not in mcfg:
            errors.append(f"Model '{name}' missing 'model_name'")

    return errors
