"""Single-source configuration and ablation switches for stateful-tool-agent."""

from __future__ import annotations

import os

from pydantic import BaseModel, Field


class AgentConfig(BaseModel):
    """Controls model settings, dynamic tool routing, safety guards, and memory ablations."""

    # Model & API settings
    model: str = Field(default_factory=lambda: os.getenv("STATEFUL_AGENT_MODEL", "deepseek-chat"))
    base_url: str | None = Field(
        default_factory=lambda: os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    )
    api_key: str | None = Field(
        default_factory=lambda: os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    )
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_completion_tokens: int = Field(default=1024, ge=64)

    # Two-stage dynamic tool retrieval ablation
    use_tool_router: bool = Field(
        default=False,
        description="Enable BM25 top-K dynamic tool schema injection instead of all tools.",
    )
    tool_router_top_k: int = Field(default=8, ge=1)

    # Reliability & Safety guard ablations
    use_schema_guard: bool = Field(
        default=True,
        description="Validate & coerce tool arguments with structured self-repair hints.",
    )
    use_policy_guard: bool = Field(
        default=True,
        description="Enforce declarative business-policy rules before mutating tool execution.",
    )
    use_idempotency_guard: bool = Field(
        default=True,
        description="Deduplicate repeated mutating tool calls via deterministic idempotency keys.",
    )

    # Tiered Memory ablation
    use_working_memory: bool = Field(
        default=True,
        description="Maintain verified entity slots & constraints across multi-turn steps.",
    )
    use_episodic_memory: bool = Field(
        default=True,
        description="Retrieve relevant past facts/preferences from episodic memory.",
    )
    episodic_top_k: int = Field(default=4, ge=1)

    # Loop budgets
    max_steps_per_turn: int = Field(default=8, ge=1)
    max_total_tokens: int = Field(default=60_000, ge=1000)
    max_repeated_calls: int = Field(default=3, ge=2)
