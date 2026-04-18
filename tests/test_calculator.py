"""
Tests for the calculator tool.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent_cost"))

from tools.calculator_tool import calculate


def test_basic_arithmetic():
    assert calculate("2 + 3") == "5"
    assert calculate("10 * 5") == "50"
    assert calculate("100 / 4") == "25.0"
    assert calculate("2 ** 10") == "1024"


def test_math_functions():
    assert calculate("math.sqrt(144)") == "12.0"
    assert calculate("math.pi") == str(__import__("math").pi)
    assert calculate("abs(-42)") == "42"
    assert calculate("round(3.14159, 2)") == "3.14"


def test_edge_cases():
    assert calculate("1 / 0") == "Error: division by zero"
    assert calculate("") == "Error: empty expression"
    assert calculate("a" * 600) == "Error: expression too long"


def test_security():
    result = calculate("__import__('os').system('ls')")
    assert result.startswith("Error:")

    result = calculate("open('/etc/passwd').read()")
    assert result.startswith("Error:")

    result = calculate("exec('print(1)')")
    assert result.startswith("Error:")


if __name__ == "__main__":
    test_basic_arithmetic()
    test_math_functions()
    test_edge_cases()
    test_security()
    print("All calculator tests passed!")
