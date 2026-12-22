"""Structured JSONL trace logging and Pass@k / Pass^k reliability estimators."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from stateful_tool_agent.llm import LLMUsage


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Pass@k estimator: probability of at least 1 success in k trials."""
    if n < k or k <= 0:
        raise ValueError(f"Invalid Pass@k arguments: n={n}, c={c}, k={k}")
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def compute_pass_hat_k(n: int, c: int, k: int) -> float:
    """Sierra tau-bench Pass^k estimator: probability that ALL k independent trials succeed."""
    if n < k or k <= 0:
        raise ValueError(f"Invalid Pass^k arguments: n={n}, c={c}, k={k}")
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


class ToolCallTrace(BaseModel):
    """Telemetry for a single tool invocation inside a turn."""

    call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    schema_errors: list[str] = Field(default_factory=list)
    coercions: list[str] = Field(default_factory=list)
    blocked_by_policy: bool = False
    policy_name: str | None = None
    deduplicated: bool = False
    rolled_back: bool = False
    output_preview: str = ""


class StepTrace(BaseModel):
    """Single LLM call and its resulting tool executions."""

    turn: int
    step: int
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tools_offered: list[str] = Field(default_factory=list)
    assistant_content: str = ""
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    usage: LLMUsage = Field(default_factory=LLMUsage)
    note: str | None = None


class SessionTrace(BaseModel):
    """Complete multi-turn execution trace and reliability telemetry."""

    task_id: str
    model: str
    use_tool_router: bool
    use_schema_guard: bool
    use_policy_guard: bool
    use_idempotency_guard: bool
    use_working_memory: bool
    use_episodic_memory: bool
    steps: list[StepTrace] = Field(default_factory=list)
    final_responses: list[str] = Field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_cache_hit_tokens: int = 0
    total_cache_miss_tokens: int = 0
    total_latency_ms: float = 0.0
    schema_repairs_triggered: int = 0
    schema_coercions: int = 0
    policy_blocks: int = 0
    idempotency_hits: int = 0
    rollbacks: int = 0

    @property
    def prefix_cache_hit_rate(self) -> float:
        if self.total_prompt_tokens <= 0:
            return 0.0
        return round(self.total_cache_hit_tokens / self.total_prompt_tokens, 4)

    def add_step(self, step: StepTrace) -> None:
        self.steps.append(step)
        self.total_prompt_tokens += step.usage.prompt_tokens
        self.total_completion_tokens += step.usage.completion_tokens
        self.total_tokens += step.usage.total_tokens
        self.total_cache_hit_tokens += step.usage.prompt_cache_hit_tokens
        self.total_cache_miss_tokens += step.usage.prompt_cache_miss_tokens
        self.total_latency_ms = round(self.total_latency_ms + step.usage.latency_ms, 2)
        for tc in step.tool_calls:
            if tc.schema_errors:
                self.schema_repairs_triggered += 1
            self.schema_coercions += len(tc.coercions)
            if tc.blocked_by_policy:
                self.policy_blocks += 1
            if tc.deduplicated:
                self.idempotency_hits += 1
            if tc.rolled_back:
                self.rollbacks += 1

    def save_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "type": "header",
                        "task_id": self.task_id,
                        "model": self.model,
                        "use_tool_router": self.use_tool_router,
                        "use_policy_guard": self.use_policy_guard,
                        "use_working_memory": self.use_working_memory,
                        "use_episodic_memory": self.use_episodic_memory,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            for st in self.steps:
                fh.write(json.dumps({"type": "step", **st.model_dump()}, ensure_ascii=False) + "\n")
            fh.write(
                json.dumps(
                    {
                        "type": "summary",
                        "num_steps": len(self.steps),
                        "total_prompt_tokens": self.total_prompt_tokens,
                        "total_tokens": self.total_tokens,
                        "prefix_cache_hit_rate": self.prefix_cache_hit_rate,
                        "schema_repairs_triggered": self.schema_repairs_triggered,
                        "schema_coercions": self.schema_coercions,
                        "policy_blocks": self.policy_blocks,
                        "idempotency_hits": self.idempotency_hits,
                        "rollbacks": self.rollbacks,
                        "total_latency_ms": self.total_latency_ms,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
