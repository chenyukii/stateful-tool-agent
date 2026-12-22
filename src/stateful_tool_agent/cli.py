"""CLI entry point for stateful-tool-agent."""

from __future__ import annotations

import json
from pathlib import Path

import click

from stateful_tool_agent.tracer import compute_pass_at_k, compute_pass_hat_k


@click.group()
def main() -> None:
    """stateful-tool-agent: reliable multi-turn tool-use & stateful memory agent."""


@main.command("pass-k")
@click.option("--trials", "-n", type=int, required=True, help="Total trials per task.")
@click.option("--passed", "-c", type=int, required=True, help="Successful trials.")
@click.option("--k", type=int, default=3, show_default=True, help="Target k for Pass@k / Pass^k.")
def pass_k_cmd(trials: int, passed: int, k: int) -> None:
    """Compute unbiased Pass@k and Sierra tau-bench Pass^k reliability metrics."""
    p_at_k = compute_pass_at_k(trials, passed, k)
    p_hat_k = compute_pass_hat_k(trials, passed, k)
    click.echo(f"Pass@{k}: {p_at_k:.4f} ({p_at_k:.1%})")
    click.echo(f"Pass^{k}: {p_hat_k:.4f} ({p_hat_k:.1%})")


@main.command("inspect-trace")
@click.argument("trace_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def inspect_trace(trace_file: Path) -> None:
    """Print a concise summary of a saved JSONL session trace."""
    header: dict[str, object] = {}
    summary: dict[str, object] = {}
    steps = 0
    for line in trace_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        kind = row.get("type")
        if kind == "header":
            header = row
        elif kind == "step":
            steps += 1
        elif kind == "summary":
            summary = row
    click.echo(f"Task:    {header.get('task_id')} | Model: {header.get('model')}")
    click.echo(
        f"Steps:   {steps} | Tokens: {summary.get('total_tokens', 0)} | "
        f"CacheHit: {summary.get('prefix_cache_hit_rate', 0.0):.1%}"
    )
    click.echo(
        f"Guards:  schema_repairs={summary.get('schema_repairs_triggered', 0)}, "
        f"policy_blocks={summary.get('policy_blocks', 0)}, "
        f"idempotency_hits={summary.get('idempotency_hits', 0)}, "
        f"rollbacks={summary.get('rollbacks', 0)}"
    )
