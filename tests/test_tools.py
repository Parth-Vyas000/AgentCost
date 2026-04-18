"""
Tests for the tool registry and individual tools.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent_cost"))

from tools.calculator_tool import calculate
from tools.code_exec_tool import execute_code
from tools.file_io_tool import safe_read_file, safe_write_file, _resolve_inside_root
from tools.rag_tool import LocalRetriever, _tokenize


def test_code_exec_basic():
    result = execute_code("print('hello')")
    assert result["stdout"].strip() == "hello"
    assert result["exit_code"] == 0
    assert result["timed_out"] is False


def test_code_exec_error():
    result = execute_code("raise ValueError('boom')")
    assert result["exit_code"] != 0
    assert "boom" in result["stderr"]


def test_code_exec_timeout():
    result = execute_code("import time; time.sleep(60)", timeout=2)
    assert result["timed_out"] is True


def test_code_exec_unsupported_language():
    result = execute_code("console.log('hi')", language="javascript")
    assert "Unsupported" in result["stderr"]


def test_file_io_path_traversal():
    import tempfile
    root = Path(tempfile.mkdtemp())
    try:
        _resolve_inside_root("../../etc/passwd", root)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_file_io_read_missing():
    import tempfile
    root = Path(tempfile.mkdtemp())
    result = safe_read_file("nonexistent.txt", root)
    assert "Error" in result


def test_file_io_write_and_read():
    import tempfile
    root = Path(tempfile.mkdtemp())
    written = safe_write_file("test.txt", "hello world", root)
    assert "test.txt" in written
    content = safe_read_file("test.txt", root)
    assert content == "hello world"


def test_tokenize():
    tokens = _tokenize("Hello, world! This is a test.")
    assert "hello" in tokens
    assert "world" in tokens
    assert "test" in tokens


def test_local_retriever_empty():
    import tempfile
    root = Path(tempfile.mkdtemp())
    retriever = LocalRetriever(root)
    results = retriever.retrieve("test query")
    assert results == []


def test_local_retriever_with_docs():
    import tempfile
    root = Path(tempfile.mkdtemp())
    (root / "doc1.txt").write_text("The Treaty of Westphalia was signed in 1648.")
    (root / "doc2.txt").write_text("Python is a programming language created by Guido van Rossum.")

    retriever = LocalRetriever(root)
    results = retriever.retrieve("Treaty of Westphalia", k=1)
    assert len(results) == 1
    assert "1648" in results[0]


if __name__ == "__main__":
    test_code_exec_basic()
    test_code_exec_error()
    test_code_exec_timeout()
    test_code_exec_unsupported_language()
    test_file_io_path_traversal()
    test_file_io_read_missing()
    test_file_io_write_and_read()
    test_tokenize()
    test_local_retriever_empty()
    test_local_retriever_with_docs()
    print("All tool tests passed!")
