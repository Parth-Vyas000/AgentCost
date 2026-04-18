"""
Lightweight local retrieval tool.

Uses simple token-overlap scoring to avoid paid dependencies.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


@dataclass
class DocumentChunk:
    doc_id: str
    text: str
    tokens: set[str]


class LocalRetriever:
    def __init__(self, docs_root: Path) -> None:
        self.docs_path = docs_root
        self._chunks: list[DocumentChunk] = []
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        self._chunks.clear()
        if not self.docs_path.exists():
            return

        for path in sorted(self.docs_path.glob("**/*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in {".txt", ".md", ".csv"}:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except Exception:
                continue
            normalized = text.strip()
            if not normalized:
                continue
            tokens = _tokenize(normalized)
            self._chunks.append(DocumentChunk(doc_id=path.name, text=normalized, tokens=tokens))

    def retrieve(self, query: str, k: int = 3) -> list[str]:
        self._load()
        q_tokens = _tokenize(query or "")
        if not q_tokens:
            return []
        scored: list[tuple[int, DocumentChunk]] = []
        for chunk in self._chunks:
            score = len(q_tokens.intersection(chunk.tokens))
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1].text for item in scored[: max(1, k)]]


def _tokenize(text: str) -> set[str]:
    return {m.group(0).lower() for m in _TOKEN_RE.finditer(text)}
