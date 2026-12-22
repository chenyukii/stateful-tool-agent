"""Tiered memory system: WorkingMemory (verified slots) + EpisodicMemory (retrievable facts)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

_WORD_RE = re.compile(r"[a-z0-9_]+")
_TRACKED_KEYS = {
    "user_id",
    "customer_id",
    "order_id",
    "reservation_id",
    "flight_id",
    "account_id",
    "email",
    "status",
    "tier",
    "membership",
}


def _tokens(text: str) -> set[str]:
    raw = _WORD_RE.findall(text.lower())
    out: set[str] = set()
    for tok in raw:
        out.add(tok)
        if len(tok) >= 4 and tok.endswith("s"):
            out.add(tok[:-1])
    return out


@dataclass
class EpisodicEntry:
    """A discrete fact, preference, or verified outcome stored across turns/sessions."""

    content: str
    tags: tuple[str, ...] = field(default_factory=tuple)
    turn_index: int = 0


class WorkingMemory:
    """Structured key-value slots for verified entities and active task constraints."""

    def __init__(self) -> None:
        self._slots: dict[str, Any] = {}
        self._constraints: list[str] = []

    def set_slot(self, key: str, value: Any) -> None:
        if value is not None and value != "":
            self._slots[key] = value

    def get_slot(self, key: str) -> Any:
        return self._slots.get(key)

    def add_constraint(self, constraint: str) -> None:
        cleaned = constraint.strip()
        if cleaned and cleaned not in self._constraints:
            self._constraints.append(cleaned)

    def ingest_tool_result(self, tool_name: str, result_text: str) -> None:
        """Automatically extract verified IDs and statuses from JSON tool outputs."""
        try:
            payload = json.loads(result_text)
        except (ValueError, TypeError):
            return
        if isinstance(payload, dict):
            for key, val in payload.items():
                if key in _TRACKED_KEYS and isinstance(val, (str, int, float, bool)):
                    self.set_slot(key, val)
                elif isinstance(val, dict):
                    for sub_k, sub_v in val.items():
                        if sub_k in _TRACKED_KEYS and isinstance(sub_v, (str, int, float, bool)):
                            self.set_slot(f"{key}.{sub_k}", sub_v)

    def render(self) -> str:
        if not self._slots and not self._constraints:
            return ""
        lines: list[str] = ["[Working Memory — Verified Entities & Constraints]"]
        for k, v in self._slots.items():
            lines.append(f"- {k}: {v}")
        for c in self._constraints:
            lines.append(f"- constraint: {c}")
        return "\n".join(lines)


class EpisodicMemory:
    """In-memory episodic store with lightweight lexical overlap retrieval."""

    def __init__(self, initial_entries: list[EpisodicEntry] | None = None) -> None:
        self._entries: list[EpisodicEntry] = list(initial_entries or [])

    def add(self, content: str, tags: tuple[str, ...] = (), turn_index: int = 0) -> None:
        cleaned = content.strip()
        if not cleaned:
            return
        if any(e.content == cleaned for e in self._entries):
            return
        self._entries.append(EpisodicEntry(content=cleaned, tags=tags, turn_index=turn_index))

    def search(self, query: str, top_k: int = 4) -> list[EpisodicEntry]:
        if not self._entries:
            return []
        q_toks = _tokens(query)
        if not q_toks:
            return self._entries[-top_k:]

        scored: list[tuple[float, int, EpisodicEntry]] = []
        for idx, entry in enumerate(self._entries):
            e_toks = _tokens(entry.content + " " + " ".join(entry.tags))
            overlap = len(q_toks & e_toks)
            if overlap > 0:
                score = overlap / (len(q_toks) ** 0.5)
                scored.append((score, idx, entry))

        scored.sort(key=lambda item: (-item[0], -item[1]))
        return [item[2] for item in scored[:top_k]]

    @property
    def entries(self) -> list[EpisodicEntry]:
        return list(self._entries)


class MemoryManager:
    """Coordinates WorkingMemory and EpisodicMemory injection into multi-turn prompts."""

    def __init__(
        self,
        enable_working: bool = True,
        enable_episodic: bool = True,
        episodic_top_k: int = 4,
        initial_episodes: list[EpisodicEntry] | None = None,
    ) -> None:
        self.enable_working = enable_working
        self.enable_episodic = enable_episodic
        self.episodic_top_k = episodic_top_k
        self.working = WorkingMemory()
        self.episodic = EpisodicMemory(initial_entries=initial_episodes)

    def record_tool_outcome(self, tool_name: str, output: str, turn_index: int) -> None:
        if self.enable_working:
            self.working.ingest_tool_result(tool_name, output)
        if self.enable_episodic and output.startswith("PolicyViolation"):
            self.episodic.add(output[:200], tags=("policy", tool_name), turn_index=turn_index)

    def render_context_block(self, query: str) -> str:
        sections: list[str] = []
        if self.enable_working:
            wm = self.working.render()
            if wm:
                sections.append(wm)
        if self.enable_episodic:
            hits = self.episodic.search(query, top_k=self.episodic_top_k)
            if hits:
                lines = ["[Episodic Memory — Relevant Past Facts]"]
                for entry in hits:
                    lines.append(f"- {entry.content}")
                sections.append("\n".join(lines))
        return "\n\n".join(sections)
