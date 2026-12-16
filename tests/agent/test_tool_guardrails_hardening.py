"""Regression tests for ToolCallGuardrailController loop-cap enforcement and thread safety."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from agent.tool_guardrails import (
    LoopCapConfig,
    ToolCallGuardrailConfig,
    ToolCallGuardrailController,
)


def test_delegate_task_batch_cannot_bypass_max_subagents() -> None:
    ctrl = ToolCallGuardrailController(
        ToolCallGuardrailConfig(loop_caps=LoopCapConfig(max_subagents=5))
    )
    # Single oversized batch at count=0 must be blocked immediately.
    d1 = ctrl.before_call("delegate_task", {"tasks": [{"goal": f"t{i}"} for i in range(6)]})
    assert d1.action == "block"
    assert d1.code == "loop_subagent_cap"
    assert ctrl._turn_subagent_count == 0

    # Batch of 4 allowed, then batch of 2 (4 + 2 > 5) must be blocked.
    d2 = ctrl.before_call("delegate_task", {"tasks": [{"goal": f"a{i}"} for i in range(4)]})
    assert d2.allows_execution is True
    assert ctrl._turn_subagent_count == 4

    d3 = ctrl.before_call("delegate_task", {"tasks": [{"goal": f"b{i}"} for i in range(2)]})
    assert d3.action == "block"
    assert d3.code == "loop_subagent_cap"
    assert ctrl._turn_subagent_count == 4


def test_parallel_before_call_enforces_exact_web_search_cap() -> None:
    ctrl = ToolCallGuardrailController(
        ToolCallGuardrailConfig(loop_caps=LoopCapConfig(max_web_searches=5))
    )

    def call_search(idx: int):
        return ctrl.before_call("web_search", {"query": f"q{idx}"})

    with ThreadPoolExecutor(max_workers=10) as pool:
        decisions = list(pool.map(call_search, range(20)))

    allowed = [d for d in decisions if d.allows_execution]
    blocked = [d for d in decisions if d.action == "block" and d.code == "loop_web_search_cap"]
    assert len(allowed) == 5
    assert len(blocked) == 15
    assert ctrl._turn_web_search_count == 5
