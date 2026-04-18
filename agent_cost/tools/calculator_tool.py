"""
Safe calculator tool using restricted AST evaluation.
"""

from __future__ import annotations

import ast
import math
import statistics
from decimal import Decimal
from fractions import Fraction
from typing import Any


_ALLOWED_NAMES = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "pow": pow,
    "math": math,
    "statistics": statistics,
    "Decimal": Decimal,
    "Fraction": Fraction,
}

_ALLOWED_NODE_TYPES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.USub,
    ast.UAdd,
    ast.Tuple,
    ast.List,
    ast.Attribute,
)


def calculate(expression: str) -> str:
    """Evaluate a math expression safely and return a string result."""
    expr = (expression or "").strip()
    if not expr:
        return "Error: empty expression"
    if len(expr) > 500:
        return "Error: expression too long"

    try:
        tree = ast.parse(expr, mode="eval")
        _validate_ast(tree)
        result = eval(compile(tree, "<calculator>", "eval"), {"__builtins__": {}}, _ALLOWED_NAMES)
        return str(result)
    except ZeroDivisionError:
        return "Error: division by zero"
    except Exception as exc:
        return f"Error: {exc}"


def _validate_ast(node: ast.AST) -> None:
    for child in ast.walk(node):
        if not isinstance(child, _ALLOWED_NODE_TYPES):
            raise ValueError(f"disallowed syntax: {type(child).__name__}")
        if isinstance(child, ast.Name):
            if child.id not in _ALLOWED_NAMES:
                raise ValueError(f"unknown identifier: {child.id}")
        if isinstance(child, ast.Attribute):
            base = child.value
            if not isinstance(base, ast.Name) or base.id not in {"math", "statistics"}:
                raise ValueError("attribute access only allowed on math/statistics")
        if isinstance(child, ast.Call):
            fn = child.func
            if isinstance(fn, ast.Name):
                if fn.id not in _ALLOWED_NAMES:
                    raise ValueError(f"function not allowed: {fn.id}")
            elif isinstance(fn, ast.Attribute):
                if not isinstance(fn.value, ast.Name) or fn.value.id not in {"math", "statistics"}:
                    raise ValueError("method call not allowed")
            else:
                raise ValueError("call target not allowed")
