"""
Restricted file I/O tool.
"""

from __future__ import annotations

from pathlib import Path


def safe_read_file(path: str, docs_root: Path) -> str:
    target = _resolve_inside_root(path, docs_root)
    if not target.exists():
        return f"Error: file not found: {target.name}"
    if not target.is_file():
        return "Error: path is not a file"
    try:
        return target.read_text(encoding="utf-8")
    except Exception as exc:
        return f"Error: {exc}"


def safe_write_file(path: str, content: str, output_root: Path) -> str:
    target = _resolve_inside_root(path, output_root)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        target.write_text(content or "", encoding="utf-8")
        return str(target)
    except Exception as exc:
        return f"Error: {exc}"


def _resolve_inside_root(path: str, root: Path) -> Path:
    root = root.resolve()
    candidate = (root / path).resolve()
    if not str(candidate).startswith(str(root)):
        raise ValueError("path traversal detected")
    return candidate
