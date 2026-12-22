"""Official BFCL v3 Multi-Turn (200 tasks) Two-Stage ToolRouter benchmark.

Downloads the official Berkeley Function Calling Leaderboard v3 multi-turn base
dataset and all 8 official multi-turn tool schema catalogs from Hugging Face,
then evaluates stateful_tool_agent.tool_router.ToolRouter Recall@K and schema
prompt reduction across all ground-truth multi-turn tool calls.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx

from stateful_tool_agent.tool_router import ToolRouter, ToolSpec

HF_BASE = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main"
FUNC_DOC_FILES = [
    "multi_turn_func_doc/gorilla_file_system.json",
    "multi_turn_func_doc/math_api.json",
    "multi_turn_func_doc/message_api.json",
    "multi_turn_func_doc/posting_api.json",
    "multi_turn_func_doc/ticket_api.json",
    "multi_turn_func_doc/trading_bot.json",
    "multi_turn_func_doc/travel_booking.json",
    "multi_turn_func_doc/vehicle_control.json",
]

CACHE_DIR = Path(__file__).parent / "cache" / "bfcl_v3"
RESULTS_PATH = Path(__file__).parent / "results" / "bfcl_v3_routing_results.json"

_FUNC_CALL_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def _fetch_cached(rel_path: str) -> str:
    target = CACHE_DIR / rel_path
    if target.is_file():
        return target.read_text(encoding="utf-8")
    resp = httpx.get(f"{HF_BASE}/{rel_path}", follow_redirects=True, timeout=30.0)
    resp.raise_for_status()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(resp.text, encoding="utf-8")
    return resp.text


def load_bfcl_catalog() -> list[ToolSpec]:
    """Load all official BFCL multi-turn tool specs across the 8 domain files."""
    specs: list[ToolSpec] = []
    seen: set[str] = set()
    for rel in FUNC_DOC_FILES:
        domain = Path(rel).stem
        text = _fetch_cached(rel)
        for line in text.splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            name = raw["name"]
            if name in seen:
                continue
            seen.add(name)
            specs.append(
                ToolSpec(
                    name=name,
                    description=raw.get("description", ""),
                    parameters=raw.get("parameters", {"type": "object", "properties": {}}),
                    tags=(domain,),
                )
            )
    return specs


def load_bfcl_multi_turn() -> list[tuple[dict[str, Any], dict[str, Any]]]:
    q_lines = _fetch_cached("BFCL_v3_multi_turn_base.json").strip().splitlines()
    a_lines = _fetch_cached("possible_answer/BFCL_v3_multi_turn_base.json").strip().splitlines()
    return [(json.loads(q), json.loads(a)) for q, a in zip(q_lines, a_lines, strict=True)]


def main() -> None:
    catalog = load_bfcl_catalog()
    pairs = load_bfcl_multi_turn()
    router = ToolRouter(catalog)

    full_schema_chars = len(json.dumps([t.to_openai_schema() for t in catalog]))
    catalog_names = {t.name for t in catalog}

    k_values = [8, 12, 16, 24, 32]
    stats: dict[int, dict[str, int]] = {
        k: {"gt_tools": 0, "recalled_tools": 0, "gt_turns": 0, "exact_turns": 0, "schema_chars": 0}
        for k in k_values
    }

    total_turns = 0
    for q_obj, a_obj in pairs:
        turns = q_obj["question"]
        gt_turns = a_obj["ground_truth"]
        pinned: set[str] = set()
        for turn_msgs, gt_calls in zip(turns, gt_turns, strict=True):
            user_text = " ".join(m.get("content", "") for m in turn_msgs if isinstance(m, dict))
            gt_names: list[str] = []
            for call_str in gt_calls:
                m = _FUNC_CALL_RE.match(call_str.strip())
                if m and m.group(1) in catalog_names:
                    gt_names.append(m.group(1))
            if not gt_names:
                continue
            total_turns += 1
            gt_set = set(gt_names)

            for k in k_values:
                selected = router.select(user_text, top_k=k, pinned_names=pinned)
                sel_names = {t.name for t in selected}
                hits = len(gt_set & sel_names)
                stats[k]["gt_tools"] += len(gt_set)
                stats[k]["recalled_tools"] += hits
                stats[k]["gt_turns"] += 1
                if gt_set.issubset(sel_names):
                    stats[k]["exact_turns"] += 1
                stats[k]["schema_chars"] += len(json.dumps([t.to_openai_schema() for t in selected]))

            # Simulate multi-turn pinning of tools already used in earlier turns
            pinned.update(gt_set)

    summary_rows: list[dict[str, Any]] = []
    print(f"Official BFCL v3 Multi-Turn: {len(pairs)} tasks, {total_turns} tool-calling turns, {len(catalog)} total tools ({full_schema_chars:,} schema chars)")
    for k in k_values:
        s = stats[k]
        tool_recall = s["recalled_tools"] / s["gt_tools"]
        turn_exact = s["exact_turns"] / s["gt_turns"]
        avg_chars = s["schema_chars"] / s["gt_turns"]
        reduction = 1.0 - (avg_chars / full_schema_chars)
        row = {
            "top_k": k,
            "tool_recall": round(tool_recall, 4),
            "turn_all_tools_recalled": round(turn_exact, 4),
            "avg_schema_chars": round(avg_chars, 1),
            "schema_size_reduction": round(reduction, 4),
        }
        summary_rows.append(row)
        print(
            f"  Top-{k:2d} | Tool Recall={tool_recall:6.2%} | Turn Full-Set Recall={turn_exact:6.2%} | "
            f"Schema Size={avg_chars:8.1f} chars (-{reduction:5.1%})"
        )

    payload = {
        "benchmark": "Official BFCL v3 Multi-Turn Base (200 tasks, full 8-domain tool catalog)",
        "num_tasks": len(pairs),
        "num_tool_turns": total_turns,
        "catalog_size": len(catalog),
        "full_schema_chars": full_schema_chars,
        "results": summary_rows,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
