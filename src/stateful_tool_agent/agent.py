"""Core multi-turn StatefulToolAgent combining routing, schema guard, transactions, and memory."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from stateful_tool_agent.config import AgentConfig
from stateful_tool_agent.llm import LLMClient, OpenAICompatibleLLM, ToolCall
from stateful_tool_agent.memory import EpisodicEntry, MemoryManager
from stateful_tool_agent.schema_guard import SchemaGuard
from stateful_tool_agent.tool_router import ToolRouter, ToolSpec
from stateful_tool_agent.tracer import SessionTrace, StepTrace, ToolCallTrace
from stateful_tool_agent.transaction import PolicyRule, TransactionGuard


def _call_sig(tc: ToolCall) -> str:
    return f"{tc.name}:{json.dumps(tc.arguments, sort_keys=True, ensure_ascii=False)}"


def _assistant_msg(content: str, tool_calls: list[ToolCall]) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": tc.raw_arguments or json.dumps(tc.arguments, ensure_ascii=False),
                },
            }
            for tc in tool_calls
        ]
    return msg


class StatefulToolAgent:
    """Multi-turn tool-use agent with dynamic routing, schema/policy guards, and tiered memory."""

    def __init__(
        self,
        config: AgentConfig,
        system_prompt: str,
        tools: list[ToolSpec],
        handlers: dict[str, Callable[..., Any]],
        state: dict[str, Any],
        policies: list[PolicyRule] | None = None,
        initial_episodes: list[EpisodicEntry] | None = None,
        llm: LLMClient | None = None,
        task_id: str = "session",
    ) -> None:
        self.config = config
        self.system_prompt = system_prompt
        self.tools = list(tools)
        self.llm: LLMClient = llm or OpenAICompatibleLLM(
            model=config.model,
            api_key=config.api_key,
            base_url=config.base_url,
        )

        self.router = ToolRouter(self.tools)
        self.schema_guard = SchemaGuard(self.tools)
        self.tx_guard = TransactionGuard(
            tools=self.tools,
            handlers=handlers,
            state=state,
            policies=policies,
            enable_policy_guard=config.use_policy_guard,
            enable_idempotency=config.use_idempotency_guard,
        )
        self.memory = MemoryManager(
            enable_working=config.use_working_memory,
            enable_episodic=config.use_episodic_memory,
            episodic_top_k=config.episodic_top_k,
            initial_episodes=initial_episodes,
        )

        self.history: list[dict[str, Any]] = []
        self._used_tools: set[str] = set()
        self._turn_count = 0
        self.trace = SessionTrace(
            task_id=task_id,
            model=config.model,
            use_tool_router=config.use_tool_router,
            use_schema_guard=config.use_schema_guard,
            use_policy_guard=config.use_policy_guard,
            use_idempotency_guard=config.use_idempotency_guard,
            use_working_memory=config.use_working_memory,
            use_episodic_memory=config.use_episodic_memory,
        )

    def _select_tools_for_query(self, query: str) -> list[ToolSpec]:
        if not self.config.use_tool_router:
            return list(self.tools)
        return self.router.select(
            query=query,
            top_k=self.config.tool_router_top_k,
            pinned_names=self._used_tools,
        )

    def _build_messages(self, query: str) -> list[dict[str, Any]]:
        sys_msg: dict[str, Any] = {"role": "system", "content": self.system_prompt}
        mem_block = self.memory.render_context_block(query)
        if mem_block:
            # Place memory block after static system prompt to preserve system prefix stability.
            return [sys_msg, {"role": "system", "content": mem_block}, *self.history]
        return [sys_msg, *self.history]

    def run_turn(self, user_message: str) -> str:
        """Execute one user turn (potentially involving multiple tool calls) and return reply."""
        self._turn_count += 1
        turn_idx = self._turn_count
        self.history.append({"role": "user", "content": user_message})

        selected_specs = self._select_tools_for_query(user_message)
        openai_tools = [t.to_openai_schema() for t in selected_specs]
        offered_names = [t.name for t in selected_specs]

        recent_sigs: list[str] = []
        final_reply = ""

        for step_idx in range(1, self.config.max_steps_per_turn + 1):
            if self.trace.total_tokens >= self.config.max_total_tokens:
                final_reply = "Stopped: token budget reached."
                break

            messages = self._build_messages(user_message)
            resp = self.llm.complete(
                messages=messages,
                tools=openai_tools,
                temperature=self.config.temperature,
                max_tokens=self.config.max_completion_tokens,
            )

            self.history.append(_assistant_msg(resp.content, resp.tool_calls))

            if not resp.tool_calls:
                self.trace.add_step(
                    StepTrace(
                        turn=turn_idx,
                        step=step_idx,
                        tools_offered=offered_names,
                        assistant_content=resp.content,
                        usage=resp.usage,
                    )
                )
                final_reply = resp.content
                break

            tc_traces: list[ToolCallTrace] = []
            step_sigs: list[str] = []

            for tc in resp.tool_calls:
                step_sigs.append(_call_sig(tc))
                if tc.parse_error:
                    obs = f"Error: {tc.parse_error}"
                    tc_traces.append(
                        ToolCallTrace(
                            call_id=tc.id,
                            name=tc.name,
                            arguments=tc.arguments,
                            schema_errors=[tc.parse_error],
                            output_preview=obs[:200],
                        )
                    )
                else:
                    call_args = dict(tc.arguments)
                    schema_errs: list[str] = []
                    coercions: list[str] = []

                    if self.config.use_schema_guard:
                        vres = self.schema_guard.validate(tc.name, call_args)
                        if not vres.ok:
                            schema_errs = vres.errors
                            obs = vres.format_repair_prompt(tc.name)
                            tc_traces.append(
                                ToolCallTrace(
                                    call_id=tc.id,
                                    name=tc.name,
                                    arguments=call_args,
                                    schema_errors=schema_errs,
                                    output_preview=obs[:200],
                                )
                            )
                            self.history.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc.id,
                                    "name": tc.name,
                                    "content": obs,
                                }
                            )
                            continue
                        call_args = vres.coerced_args
                        coercions = vres.coercions

                    outcome = self.tx_guard.execute(tc.name, call_args)
                    obs = outcome.output
                    self._used_tools.add(tc.name)
                    self.memory.record_tool_outcome(tc.name, obs, turn_index=turn_idx)
                    tc_traces.append(
                        ToolCallTrace(
                            call_id=tc.id,
                            name=tc.name,
                            arguments=call_args,
                            coercions=coercions,
                            blocked_by_policy=outcome.blocked_by_policy,
                            policy_name=outcome.policy_name,
                            deduplicated=outcome.deduplicated,
                            rolled_back=outcome.rolled_back,
                            output_preview=obs[:200],
                        )
                    )

                self.history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": obs,
                    }
                )

            recent_sigs.extend(step_sigs)
            repeated = (
                len(recent_sigs) >= self.config.max_repeated_calls
                and len(set(recent_sigs[-self.config.max_repeated_calls :])) == 1
            )
            step_trace = StepTrace(
                turn=turn_idx,
                step=step_idx,
                tools_offered=offered_names,
                assistant_content=resp.content,
                tool_calls=tc_traces,
                usage=resp.usage,
                note="loop_stopped" if repeated else None,
            )
            self.trace.add_step(step_trace)
            if repeated:
                final_reply = "Stopped: repeated identical tool call detected."
                break

        self.trace.final_responses.append(final_reply)
        return final_reply

    def run_conversation(self, user_turns: list[str]) -> SessionTrace:
        """Run a scripted sequence of user turns and return the accumulated SessionTrace."""
        for msg in user_turns:
            self.run_turn(msg)
        return self.trace
