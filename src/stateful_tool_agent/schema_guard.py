"""Schema validation, safe type coercion, and structured self-repair feedback for tool calls."""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import Any

from stateful_tool_agent.tool_router import ToolSpec


@dataclass
class ValidationResult:
    """Result of validating and coercing a tool call against its JSON Schema."""

    ok: bool
    coerced_args: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    coercions: list[str] = field(default_factory=list)

    def format_repair_prompt(self, tool_name: str) -> str:
        lines = [f"SchemaError for tool '{tool_name}':"]
        for err in self.errors:
            lines.append(f"- {err}")
        lines.append("Fix the arguments to match the tool schema and retry.")
        return "\n".join(lines)


def _coerce_value(
    key: str,
    value: Any,
    prop_schema: dict[str, Any],
) -> tuple[bool, Any, str | None, str | None]:
    """Validate and safely coerce a single argument against a JSON Schema property."""
    expected_type = prop_schema.get("type")
    if expected_type is None:
        return True, value, None, None

    if value is None:
        if expected_type == "null" or (isinstance(expected_type, list) and "null" in expected_type):
            return True, None, None, None
        return False, value, f"Field '{key}' cannot be null (expected {expected_type}).", None

    # Handle union types like ["string", "null"]
    if isinstance(expected_type, list):
        non_null = [t for t in expected_type if t != "null"]
        expected_type = non_null[0] if non_null else "string"

    coercion_note: str | None = None
    coerced = value

    if expected_type == "boolean":
        if isinstance(value, bool):
            pass
        elif isinstance(value, str) and value.strip().lower() in ("true", "false"):
            coerced = value.strip().lower() == "true"
            coercion_note = f"{key}: str({value!r}) -> bool({coerced})"
        else:
            return (
                False,
                value,
                f"Field '{key}' expected boolean, got {type(value).__name__} ({value!r}).",
                None,
            )

    elif expected_type == "integer":
        if isinstance(value, bool):
            return (
                False,
                value,
                f"Field '{key}' expected integer, got boolean ({value!r}).",
                None,
            )
        if isinstance(value, int):
            pass
        elif isinstance(value, str) and value.strip().lstrip("-").isdigit():
            coerced = int(value.strip())
            coercion_note = f"{key}: str({value!r}) -> int({coerced})"
        elif isinstance(value, float) and value.is_integer():
            coerced = int(value)
            coercion_note = f"{key}: float({value!r}) -> int({coerced})"
        else:
            return (
                False,
                value,
                f"Field '{key}' expected integer, got {type(value).__name__} ({value!r}).",
                None,
            )

    elif expected_type == "number":
        if isinstance(value, bool):
            return (
                False,
                value,
                f"Field '{key}' expected number, got boolean ({value!r}).",
                None,
            )
        if isinstance(value, (int, float)):
            coerced = float(value)
        elif isinstance(value, str):
            try:
                coerced = float(value.strip())
                coercion_note = f"{key}: str({value!r}) -> float({coerced})"
            except ValueError:
                return False, value, f"Field '{key}' expected number, got {value!r}.", None
        else:
            return (
                False,
                value,
                f"Field '{key}' expected number, got {type(value).__name__}.",
                None,
            )

    elif expected_type == "string":
        if not isinstance(value, str):
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                coerced = str(value)
                coercion_note = f"{key}: {type(value).__name__}({value!r}) -> str({coerced!r})"
            else:
                return (
                    False,
                    value,
                    f"Field '{key}' expected string, got {type(value).__name__}.",
                    None,
                )

    elif expected_type == "array":
        if not isinstance(value, list):
            return (
                False,
                value,
                f"Field '{key}' expected array, got {type(value).__name__}.",
                None,
            )

    elif expected_type == "object" and not isinstance(value, dict):
        return (
            False,
            value,
            f"Field '{key}' expected object, got {type(value).__name__}.",
            None,
        )

    # Enum constraint check
    enum_vals = prop_schema.get("enum")
    if isinstance(enum_vals, list) and coerced not in enum_vals:
        return (
            False,
            value,
            f"Field '{key}' value {coerced!r} is not in allowed enum {enum_vals}.",
            None,
        )

    # Numeric bounds check
    minimum = prop_schema.get("minimum")
    if minimum is not None and isinstance(coerced, (int, float)) and coerced < minimum:
        return False, value, f"Field '{key}' value {coerced} is below minimum {minimum}.", None

    maximum = prop_schema.get("maximum")
    if maximum is not None and isinstance(coerced, (int, float)) and coerced > maximum:
        return False, value, f"Field '{key}' value {coerced} exceeds maximum {maximum}.", None

    return True, coerced, None, coercion_note


class SchemaGuard:
    """Validates tool names and arguments against ToolSpec JSON Schemas."""

    def __init__(self, tools: list[ToolSpec]) -> None:
        self._by_name = {t.name: t for t in tools}

    def validate(self, tool_name: str, arguments: dict[str, Any]) -> ValidationResult:
        spec = self._by_name.get(tool_name)
        if spec is None:
            close = difflib.get_close_matches(tool_name, list(self._by_name.keys()), n=3)
            hint = f" Did you mean: {', '.join(close)}?" if close else ""
            return ValidationResult(
                ok=False,
                errors=[f"Unknown tool '{tool_name}'.{hint}"],
            )

        schema = spec.parameters
        props: dict[str, Any] = schema.get("properties", {})
        required: list[str] = schema.get("required", [])
        allow_extra = schema.get("additionalProperties", True)

        errors: list[str] = []
        coercions: list[str] = []
        coerced_args: dict[str, Any] = {}

        for req in required:
            if req not in arguments or arguments[req] is None:
                errors.append(f"Missing required field '{req}'.")

        for key, val in arguments.items():
            if key not in props:
                if allow_extra is False:
                    close = difflib.get_close_matches(key, list(props.keys()), n=2)
                    hint = f" Did you mean: {', '.join(close)}?" if close else ""
                    errors.append(f"Unexpected argument '{key}'.{hint}")
                else:
                    coerced_args[key] = val
                continue

            ok, coerced, err, note = _coerce_value(key, val, props[key])
            if not ok and err is not None:
                errors.append(err)
            else:
                coerced_args[key] = coerced
                if note is not None:
                    coercions.append(note)

        return ValidationResult(
            ok=len(errors) == 0,
            coerced_args=coerced_args,
            errors=errors,
            coercions=coercions,
        )
