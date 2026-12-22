"""End-to-end tests for StatefulToolAgent and Pass@k / Pass^k estimators."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from stateful_tool_agent.agent import StatefulToolAgent
from stateful_tool_agent.config import AgentConfig
from stateful_tool_agent.llm import LLMResponse, LLMUsage, ToolCall
from stateful_tool_agent.tool_router import ToolSpec
from stateful_tool_agent.tracer import compute_pass_at_k, compute_pass_hat_k
from stateful_tool_agent.transaction import PolicyRule


class ScriptedLLM:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        self.calls.append(messages)
        if not self._responses:
            return LLMResponse(
                content="Done.",
                usage=LLMUsage(prompt_tokens=20, completion_tokens=5, total_tokens=25),
            )
        return self._responses.pop(0)


def _u() -> LLMUsage:
    return LLMUsage(
        prompt_tokens=150,
        completion_tokens=30,
        total_tokens=180,
        prompt_cache_hit_tokens=90,
        prompt_cache_miss_tokens=60,
        latency_ms=12.0,
    )


def test_pass_at_k_and_pass_hat_k_math() -> None:
    # 2 successes out of 3 trials -> Pass@1 = 2/3, Pass@3 = 1.0, Pass^3 = 0.0, Pass^2 = 1/3
    assert compute_pass_at_k(3, 2, 1) == pytest.approx(2 / 3)
    assert compute_pass_at_k(3, 2, 3) == pytest.approx(1.0)
    assert compute_pass_hat_k(3, 2, 3) == pytest.approx(0.0)
    assert compute_pass_hat_k(3, 2, 2) == pytest.approx(1 / 3)
    assert compute_pass_hat_k(3, 3, 3) == pytest.approx(1.0)


def test_stateful_agent_end_to_end_guards_and_memory(tmp_path: Path) -> None:
    tools = [
        ToolSpec(
            name="get_order",
            description="Fetch order details by order_id.",
            parameters={
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
                "additionalProperties": False,
            },
            always_on=True,
        ),
        ToolSpec(
            name="cancel_order",
            description="Cancel a pending order.",
            parameters={
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
                "additionalProperties": False,
            },
            is_mutating=True,
        ),
    ]
    state: dict[str, Any] = {
        "orders": {"ORD-7": {"order_id": "ORD-7", "status": "pending", "cancelled": False}},
        "cancel_calls": 0,
    }

    def get_order(st: dict[str, Any], order_id: str) -> dict[str, Any]:
        return dict(st["orders"][order_id])

    def cancel_order(st: dict[str, Any], order_id: str) -> dict[str, Any]:
        st["orders"][order_id]["status"] = "cancelled"
        st["orders"][order_id]["cancelled"] = True
        st["cancel_calls"] += 1
        return {"order_id": order_id, "status": "cancelled"}

    llm = ScriptedLLM(
        [
            # Turn 1 step 1: bad schema (missing required order_id) -> schema repair
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="get_order", arguments={})],
                usage=_u(),
            ),
            # Turn 1 step 2: valid get_order -> populates WorkingMemory slot order_id=ORD-7
            LLMResponse(
                tool_calls=[ToolCall(id="c2", name="get_order", arguments={"order_id": "ORD-7"})],
                usage=_u(),
            ),
            # Turn 1 step 3: final answer
            LLMResponse(content="Order ORD-7 is pending.", usage=_u()),
            # Turn 2 step 1: cancel_order twice (second must be deduplicated by idempotency!)
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c3", name="cancel_order", arguments={"order_id": "ORD-7"}),
                    ToolCall(id="c4", name="cancel_order", arguments={"order_id": "ORD-7"}),
                ],
                usage=_u(),
            ),
            # Turn 2 step 2: final answer
            LLMResponse(content="Order ORD-7 has been cancelled.", usage=_u()),
        ]
    )

    cfg = AgentConfig(model="stub", api_key="test", use_tool_router=True, tool_router_top_k=2)
    agent = StatefulToolAgent(
        config=cfg,
        system_prompt="You are a retail support agent.",
        tools=tools,
        handlers={"get_order": get_order, "cancel_order": cancel_order},
        state=state,
        policies=[PolicyRule("noop", "always allow", lambda _t, _a, _s: None)],
        llm=llm,
        task_id="test_session",
    )

    trace = agent.run_conversation(["Check order ORD-7", "Go ahead and cancel it"])
    assert state["orders"]["ORD-7"]["cancelled"] is True
    assert state["cancel_calls"] == 1  # second cancel deduplicated!
    assert trace.schema_repairs_triggered == 1
    assert trace.idempotency_hits == 1
    # Turn 2 system memory block should contain order_id: ORD-7 from WorkingMemory
    assert any("order_id: ORD-7" in str(m.get("content", "")) for m in llm.calls[3])

    out_jsonl = tmp_path / "session.jsonl"
    trace.save_jsonl(out_jsonl)
    assert out_jsonl.is_file()
