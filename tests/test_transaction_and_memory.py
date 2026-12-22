"""Tests for TransactionGuard (policy, idempotency, rollback) and MemoryManager."""

from __future__ import annotations

from typing import Any

from stateful_tool_agent.memory import EpisodicEntry, MemoryManager
from stateful_tool_agent.tool_router import ToolSpec
from stateful_tool_agent.transaction import PolicyRule, TransactionGuard


def _refund_spec() -> ToolSpec:
    return ToolSpec(
        name="issue_refund",
        description="Refund an order.",
        parameters={"type": "object", "properties": {"order_id": {"type": "string"}}},
        is_mutating=True,
    )


def test_policy_guard_blocks_clearance_refund() -> None:
    state: dict[str, Any] = {
        "orders": {"O1": {"status": "delivered", "clearance": True, "refunded": False}},
        "refund_count": 0,
    }

    def handle_refund(st: dict[str, Any], order_id: str) -> dict[str, Any]:
        st["orders"][order_id]["refunded"] = True
        st["refund_count"] += 1
        return {"order_id": order_id, "status": "refunded"}

    no_clearance = PolicyRule(
        name="no_clearance_refund",
        description="Clearance items are final sale.",
        check=lambda tool, args, st: (
            "Clearance items cannot be refunded."
            if tool == "issue_refund" and st["orders"][args["order_id"]]["clearance"]
            else None
        ),
    )

    guard = TransactionGuard(
        tools=[_refund_spec()],
        handlers={"issue_refund": handle_refund},
        state=state,
        policies=[no_clearance],
    )
    out = guard.execute("issue_refund", {"order_id": "O1"})
    assert out.executed is False
    assert out.blocked_by_policy is True
    assert state["orders"]["O1"]["refunded"] is False
    assert guard.policy_blocks == 1


def test_idempotency_guard_prevents_double_refund() -> None:
    state: dict[str, Any] = {"refunds": 0}

    def handle_refund(st: dict[str, Any], order_id: str) -> dict[str, Any]:
        st["refunds"] += 1
        return {"order_id": order_id, "refund_num": st["refunds"]}

    guard = TransactionGuard(
        tools=[_refund_spec()],
        handlers={"issue_refund": handle_refund},
        state=state,
        enable_idempotency=True,
    )
    first = guard.execute("issue_refund", {"order_id": "O2"})
    second = guard.execute("issue_refund", {"order_id": "O2"})

    assert first.executed is True
    assert second.executed is False
    assert second.deduplicated is True
    assert state["refunds"] == 1
    assert guard.idempotency_hits == 1


def test_transaction_guard_rolls_back_partial_mutation_on_error() -> None:
    state: dict[str, Any] = {"balance": 1000, "log": []}

    def buggy_transfer(st: dict[str, Any], order_id: str) -> dict[str, Any]:
        st["balance"] -= 250
        st["log"].append(order_id)
        raise RuntimeError("downstream payment gateway failed")

    guard = TransactionGuard(
        tools=[_refund_spec()],
        handlers={"issue_refund": buggy_transfer},
        state=state,
    )
    out = guard.execute("issue_refund", {"order_id": "O3"})
    assert out.executed is False
    assert out.rolled_back is True
    assert state["balance"] == 1000
    assert state["log"] == []


def test_memory_manager_extracts_slots_and_retrieves_episodes() -> None:
    mgr = MemoryManager(
        initial_episodes=[
            EpisodicEntry(
                content="Customer prefers window seats and email receipts.", tags=("pref",)
            ),
            EpisodicEntry(content="Previous baggage claim BC-9 was resolved.", tags=("baggage",)),
        ]
    )
    mgr.record_tool_outcome(
        "get_order", '{"order_id": "ORD-99", "status": "delivered"}', turn_index=1
    )
    mgr.record_tool_outcome(
        "issue_refund", "PolicyViolation [no_clearance]: Final sale.", turn_index=2
    )

    block = mgr.render_context_block("send receipt for my seat preference")
    assert "order_id: ORD-99" in block
    assert "status: delivered" in block
    assert "window seats" in block
