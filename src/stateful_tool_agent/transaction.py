"""Transactional safety layer: policy guards, idempotency deduplication, and state rollback."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from stateful_tool_agent.tool_router import ToolSpec

PolicyCheckFn = Callable[[str, dict[str, Any], dict[str, Any]], str | None]


@dataclass(frozen=True)
class PolicyRule:
    """Declarative business-policy rule checked before executing a tool."""

    name: str
    description: str
    check: PolicyCheckFn  # Returns rejection reason string if violated, else None


@dataclass
class ExecutionOutcome:
    """Result of executing a tool call through TransactionGuard."""

    executed: bool
    blocked_by_policy: bool = False
    deduplicated: bool = False
    rolled_back: bool = False
    policy_name: str | None = None
    output: str = ""


def compute_idempotency_key(tool_name: str, arguments: dict[str, Any]) -> str:
    """Compute a deterministic hash key for a mutating tool invocation."""
    canonical = json.dumps(
        {"tool": tool_name, "args": arguments},
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class TransactionGuard:
    """Wraps stateful tool execution with policy checks, idempotency, and snapshot rollback."""

    def __init__(
        self,
        tools: list[ToolSpec],
        handlers: dict[str, Callable[..., Any]],
        state: dict[str, Any],
        policies: list[PolicyRule] | None = None,
        enable_policy_guard: bool = True,
        enable_idempotency: bool = True,
    ) -> None:
        self._specs = {t.name: t for t in tools}
        self._handlers = dict(handlers)
        self.state = state
        self._policies = list(policies or [])
        self.enable_policy_guard = enable_policy_guard
        self.enable_idempotency = enable_idempotency

        self._idempotency_cache: dict[str, str] = {}
        self._snapshots: list[tuple[str, dict[str, Any]]] = [("initial", copy.deepcopy(self.state))]
        self.policy_blocks: int = 0
        self.idempotency_hits: int = 0
        self.rollbacks: int = 0

    def snapshot(self, label: str) -> None:
        self._snapshots.append((label, copy.deepcopy(self.state)))

    def rollback_last(self) -> str:
        """Restore self.state in-place to the latest snapshot."""
        label, snap = self._snapshots[-1]
        self.state.clear()
        self.state.update(copy.deepcopy(snap))
        self.rollbacks += 1
        return label

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> ExecutionOutcome:
        spec = self._specs.get(tool_name)
        handler = self._handlers.get(tool_name)
        if spec is None or handler is None:
            return ExecutionOutcome(
                executed=False,
                output=f"Error: Tool '{tool_name}' is not registered.",
            )

        # 1. Policy Guard (always checked before mutation)
        if self.enable_policy_guard:
            for rule in self._policies:
                violation = rule.check(tool_name, arguments, self.state)
                if violation:
                    self.policy_blocks += 1
                    return ExecutionOutcome(
                        executed=False,
                        blocked_by_policy=True,
                        policy_name=rule.name,
                        output=f"PolicyViolation [{rule.name}]: {violation}",
                    )

        # 2. Idempotency Guard for mutating tools
        idem_key: str | None = None
        if self.enable_idempotency and spec.is_mutating:
            idem_key = compute_idempotency_key(tool_name, arguments)
            if idem_key in self._idempotency_cache:
                self.idempotency_hits += 1
                cached = self._idempotency_cache[idem_key]
                return ExecutionOutcome(
                    executed=False,
                    deduplicated=True,
                    output=f"[idempotent replay key={idem_key}] {cached}",
                )

        # 3. Take pre-mutation snapshot for automatic rollback on runtime exception
        if spec.is_mutating:
            self.snapshot(f"before_{tool_name}")

        try:
            raw_result = handler(self.state, **arguments)
            output = (
                raw_result
                if isinstance(raw_result, str)
                else json.dumps(raw_result, ensure_ascii=False)
            )
            if idem_key is not None:
                self._idempotency_cache[idem_key] = output
            return ExecutionOutcome(executed=True, output=output)
        except Exception as exc:  # noqa: BLE001
            rolled_back = False
            if spec.is_mutating:
                self.rollback_last()
                rolled_back = True
            return ExecutionOutcome(
                executed=False,
                rolled_back=rolled_back,
                output=f"ToolError ({type(exc).__name__}): {exc}"
                + (" [state rolled back]" if rolled_back else ""),
            )
