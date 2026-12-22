"""Tests for BM25 ToolRouter and SchemaGuard validation/coercion."""

from __future__ import annotations

from stateful_tool_agent.schema_guard import SchemaGuard
from stateful_tool_agent.tool_router import ToolRouter, ToolSpec


def _sample_specs() -> list[ToolSpec]:
    specs = [
        ToolSpec(
            name="get_user_profile",
            description="Look up a customer profile by email or user_id.",
            parameters={"type": "object", "properties": {"user_id": {"type": "string"}}},
            always_on=True,
            tags=("customer", "lookup"),
        ),
        ToolSpec(
            name="issue_refund",
            description="Issue a monetary refund for an order to the original payment method.",
            parameters={
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "amount_cents": {"type": "integer", "minimum": 1},
                    "reason": {"type": "string", "enum": ["damaged", "late", "cancelled"]},
                    "expedited": {"type": "boolean"},
                },
                "required": ["order_id", "amount_cents"],
                "additionalProperties": False,
            },
            is_mutating=True,
            tags=("billing", "refund"),
        ),
        ToolSpec(
            name="rebook_flight",
            description="Change a passenger's flight reservation to a new departure date.",
            parameters={"type": "object", "properties": {"reservation_id": {"type": "string"}}},
            is_mutating=True,
            tags=("airline", "flight"),
        ),
    ]
    # Add 12 distractor tools to test real top-K retrieval
    for i in range(12):
        specs.append(
            ToolSpec(
                name=f"warehouse_sensor_{i}",
                description=f"Read temperature and humidity telemetry from aisle {i}.",
                parameters={"type": "object", "properties": {"aisle": {"type": "integer"}}},
                tags=("iot", "warehouse"),
            )
        )
    return specs


def test_tool_router_selects_relevant_tools_and_keeps_always_on() -> None:
    router = ToolRouter(_sample_specs())
    selected = router.select("Please issue a refund for my damaged order", top_k=3)
    names = [t.name for t in selected]

    assert len(names) == 3
    assert "get_user_profile" in names  # always_on preserved
    assert "issue_refund" in names  # top BM25 match


def test_schema_guard_coerces_valid_types_and_rejects_bad_ones() -> None:
    guard = SchemaGuard(_sample_specs())

    # Coerce stringified int and bool
    res = guard.validate(
        "issue_refund",
        {"order_id": "ORD-1", "amount_cents": "2500", "reason": "damaged", "expedited": "true"},
    )
    assert res.ok is True
    assert res.coerced_args["amount_cents"] == 2500
    assert res.coerced_args["expedited"] is True
    assert len(res.coercions) == 2

    # Reject bool passed as integer, bad enum, extra arg, missing required
    bad = guard.validate(
        "issue_refund",
        {"amount_cents": True, "reason": "bored", "extra_field": 1},
    )
    assert bad.ok is False
    msg = bad.format_repair_prompt("issue_refund")
    assert "Missing required field 'order_id'" in msg
    assert "expected integer, got boolean" in msg
    assert "not in allowed enum" in msg
    assert "Unexpected argument 'extra_field'" in msg


def test_schema_guard_suggests_close_tool_name() -> None:
    guard = SchemaGuard(_sample_specs())
    res = guard.validate("issue_refnd", {})
    assert res.ok is False
    assert "issue_refund" in res.errors[0]
