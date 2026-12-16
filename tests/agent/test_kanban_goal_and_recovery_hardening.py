"""Regression tests for goal-mode failure propagation and interruptible jittered recovery."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from agent import kanban_turn_recovery as rec
from gateway import session_kanban as sk
from hermes_cli import cli_single_query as csq
from hermes_cli.kanban_db import KANBAN_RATE_LIMIT_EXIT_CODE
from hermes_cli.turn_exit import turn_exit_code


def test_recovery_delay_seconds_jitter_bounded() -> None:
    assert rec.recovery_delay_seconds(1) == 15.0
    samples = [rec.recovery_delay_seconds(1, jitter_ratio=0.2) for _ in range(30)]
    assert all(15.0 <= s <= 18.0 for s in samples)
    assert len(set(samples)) > 1


def test_recover_failed_kanban_turns_aborts_promptly_on_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_int")
    monkeypatch.setattr(rec, "RECOVERY_DELAYS_SECONDS", (30.0,))
    interrupted = threading.Event()
    ticks = 0
    turns = 0

    def on_tick() -> None:
        nonlocal ticks
        ticks += 1

    def turn_fn(_nudge: str) -> None:
        nonlocal turns
        turns += 1

    timer = threading.Timer(0.05, interrupted.set)
    timer.start()
    start = time.monotonic()
    try:
        attempts = rec.recover_failed_kanban_turns(
            turn_fn,
            lambda: {"failed": True, "failure_retryable": True, "failure_reason": "timeout"},
            claim_check=lambda: True,
            is_interrupted=interrupted.is_set,
            on_wait_tick=on_tick,
            poll_interval=0.02,
        )
    finally:
        timer.cancel()

    elapsed = time.monotonic() - start
    assert elapsed < 2.0
    assert attempts == 1
    assert turns == 0
    assert ticks >= 1


def test_managed_goal_mode_stops_on_followup_rate_limit_without_blocking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turns = [
        {"final_response": "step 1 ok", "failed": False, "completed": True},
        {"final_response": "", "failed": True, "failure_reason": "rate_limit", "completed": False},
        {"final_response": "should not run", "failed": False, "completed": True},
    ]
    call_count = 0
    blocked_reasons: list[str] = []

    def fake_run_card_turn(_agent, _ctx, _prompt, _history, **_kwargs):
        nonlocal call_count
        idx = call_count
        call_count += 1
        return turns[idx]

    monkeypatch.setattr(sk, "_run_card_turn", fake_run_card_turn)
    monkeypatch.setattr(sk, "_stored_conversation", lambda _a: [])
    monkeypatch.setattr(sk, "_bound_claim_is_live", lambda _c: True)

    from hermes_cli import goals as goals_mod
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    class _DummyConn:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(kbc, "connect_closing", lambda: _DummyConn())
    monkeypatch.setattr(kb, "goal_run_status", lambda *_a, **_k: "running")
    monkeypatch.setattr(kb, "block_task", lambda _c, _tid, reason="", **_k: blocked_reasons.append(reason))
    monkeypatch.setattr(
        goals_mod,
        "judge_goal",
        lambda *_a, **_k: ("CONTINUE", "keep going", False, None, False),
    )

    agent = SimpleNamespace(session_id="sess-goal", _interrupt_requested=False, _touch_activity=lambda desc: None)
    frame = {"text": "initial prompt"}
    context = {
        "task_id": "t_goal_rl",
        "run_id": 7,
        "goal_mode": True,
        "goal_text": "Finish the feature",
        "goal_max_turns": 3,
        "skills": [],
        "context": "",
    }
    res = sk._run_task_turns(agent, frame, [], context)

    assert call_count == 2
    assert blocked_reasons == []
    assert turn_exit_code(res, kanban_worker=True) == KANBAN_RATE_LIMIT_EXIT_CODE


def test_quiet_single_query_recomputes_exit_code_from_goal_followup_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_q_rl")
    monkeypatch.setenv("HERMES_KANBAN_GOAL_MODE", "1")
    captured_codes: list[int] = []

    cli = SimpleNamespace(
        session_id="sess-1",
        conversation_history=[],
        agent=SimpleNamespace(
            session_id="sess-1",
            run_conversation=lambda **_k: {"final_response": "turn 1 ok", "failed": False, "completed": True},
        ),
    )

    import cli as cli_mod
    from hermes_cli import quiet_single_query as qsq

    monkeypatch.setattr(
        cli_mod,
        "_run_kanban_goal_loop_q",
        lambda _cli, _resp: {"final_response": "", "failed": True, "failure_reason": "rate_limit"},
    )
    monkeypatch.setattr(qsq, "exit_single_query", lambda code: captured_codes.append(code))
    monkeypatch.setattr(qsq, "continue_quiet_notify_completions", lambda *_a, **_k: None)
    monkeypatch.setattr(cli_mod, "_sync_cli_session_id_from_agent", lambda _c: None)

    from agent import kanban_turn_recovery as rec_mod

    monkeypatch.setattr(rec_mod, "recover_failed_kanban_turns", lambda *_a, **_k: 0)

    csq._run_quiet_single_query(cli, "do task")

    assert captured_codes == [KANBAN_RATE_LIMIT_EXIT_CODE]
