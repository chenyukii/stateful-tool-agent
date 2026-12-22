"""Two-stage BM25 dynamic tool router for large tool libraries."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    # Split camelCase and snake_case into lowercase search tokens.
    expanded = re.sub(r"([a-z])([A-Z])", r"\1 \2", text).replace("_", " ").replace("-", " ")
    return _TOKEN_RE.findall(expanded.lower())


@dataclass(frozen=True)
class ToolSpec:
    """Declarative specification for a callable tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    is_mutating: bool = False
    always_on: bool = False
    tags: tuple[str, ...] = field(default_factory=tuple)

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRouter:
    """BM25 retriever that selects top-K relevant tool schemas per conversation turn."""

    def __init__(self, tools: list[ToolSpec], k1: float = 1.5, b: float = 0.75) -> None:
        self._tools = list(tools)
        self._by_name = {t.name: t for t in self._tools}
        self._k1 = k1
        self._b = b

        self._doc_tokens: list[list[str]] = []
        self._doc_tfs: list[Counter[str]] = []
        df: Counter[str] = Counter()

        for tool in self._tools:
            props = tool.parameters.get("properties", {})
            param_text = " ".join(
                f"{pname} {pinfo.get('description', '')}"
                for pname, pinfo in props.items()
                if isinstance(pinfo, dict)
            )
            # Weight tool name & tags higher than parameter descriptions.
            raw = f"{tool.name} {tool.name} {' '.join(tool.tags)} {tool.description} {param_text}"
            toks = _tokenize(raw)
            self._doc_tokens.append(toks)
            tf = Counter(toks)
            self._doc_tfs.append(tf)
            for term in tf:
                df[term] += 1

        self._n_docs = len(self._tools)
        self._avg_dl = (
            sum(len(d) for d in self._doc_tokens) / self._n_docs if self._n_docs > 0 else 1.0
        )
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (self._n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def select(
        self,
        query: str,
        top_k: int = 8,
        pinned_names: set[str] | None = None,
    ) -> list[ToolSpec]:
        """Return always-on/pinned tools plus top-K BM25-ranked tools for the current query."""
        if not self._tools:
            return []
        if top_k >= len(self._tools):
            return list(self._tools)

        q_tokens = _tokenize(query)
        scored: list[tuple[float, int, ToolSpec]] = []
        for idx, tool in enumerate(self._tools):
            score = 0.0
            dl = len(self._doc_tokens[idx]) or 1
            tf = self._doc_tfs[idx]
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + self._k1 * (1.0 - self._b + self._b * dl / self._avg_dl)
                score += idf * (freq * (self._k1 + 1.0)) / denom
            scored.append((score, idx, tool))

        scored.sort(key=lambda item: (-item[0], item[1]))

        selected: list[ToolSpec] = []
        seen: set[str] = set()

        # 1. Include always_on and explicitly pinned tools first.
        for tool in self._tools:
            if tool.always_on or (pinned_names and tool.name in pinned_names):
                selected.append(tool)
                seen.add(tool.name)

        # 2. Fill up to top_k with highest BM25-scored tools.
        for _score, _idx, tool in scored:
            if len(selected) >= top_k:
                break
            if tool.name not in seen:
                selected.append(tool)
                seen.add(tool.name)

        return selected

    def get(self, name: str) -> ToolSpec | None:
        return self._by_name.get(name)
