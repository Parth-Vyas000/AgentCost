"""
Sandboxed Python code execution tool.

Security measures:
- Runs in an isolated temp directory (auto-cleaned).
- Timeout enforced via subprocess.
- Output size capped.
- Inheritable environment stripped to a minimal set.
- stdin disabled (no interactive prompts).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Minimal environment for the sandbox — blocks access to API keys, credentials,
# and most user-specific config while still allowing Python to run.
_SAFE_ENV_KEYS = {"PATH", "SYSTEMROOT", "TEMP", "TMP", "PYTHONHASHSEED"}


def _sandbox_env() -> dict[str, str]:
    """Build a minimal environment dict for the subprocess."""
    env = {k: v for k, v in os.environ.items() if k.upper() in _SAFE_ENV_KEYS}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def execute_code(
    code: str,
    language: str = "python",
    timeout: int = 30,
    max_output_bytes: int = 10000,
) -> dict[str, Any]:
    """Execute code in a sandboxed subprocess and return stdout/stderr metadata."""
    if language.lower() != "python":
        return {
            "stdout": "",
            "stderr": f"Unsupported language: {language}",
            "exit_code": -1,
            "timed_out": False,
        }

    if not (code or "").strip():
        return {
            "stdout": "",
            "stderr": "Error: empty code",
            "exit_code": -1,
            "timed_out": False,
        }

    with tempfile.TemporaryDirectory(prefix="agentcost_exec_") as tmpdir:
        sandbox = Path(tmpdir)
        script = sandbox / "main.py"
        script.write_text(code, encoding="utf-8")

        try:
            proc = subprocess.run(
                [sys.executable, str(script)],
                cwd=str(sandbox),
                capture_output=True,
                text=True,
                timeout=max(1, int(timeout)),
                env=_sandbox_env(),
                stdin=subprocess.DEVNULL,
            )
            stdout = (proc.stdout or "")[:max_output_bytes]
            stderr = (proc.stderr or "")[:max_output_bytes]
            return {
                "stdout": stdout,
                "stderr": stderr,
                "exit_code": int(proc.returncode),
                "timed_out": False,
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "stdout": (exc.stdout or "")[:max_output_bytes] if exc.stdout else "",
                "stderr": "Execution timed out",
                "exit_code": -1,
                "timed_out": True,
            }
