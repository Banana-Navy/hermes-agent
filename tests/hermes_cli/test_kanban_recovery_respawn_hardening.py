"""Regression tests for owner recovery zombie fence, NULL payloads, and respawn guard."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_respawn_guard as kbrg
from hermes_cli import kanban_owner_recovery as kor
from hermes_cli.process_identity import worker_birth


def _create_ready_task(conn, title: str = "test task") -> str:
    tid = kb.create_task(conn, title=title)
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (tid,))
    return tid


def test_zombie_owner_pauses_reclaim_when_admission_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "kanban.db"
    conn = kbc.connect(kb.init_db(db_path))
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        # Wait until child exits without reaping -> zombie process.
        deadline = time.monotonic() + 5.0
        zproc = psutil.Process(proc.pid)
        while time.monotonic() < deadline:
            if zproc.status() == psutil.STATUS_ZOMBIE:
                break
            time.sleep(0.02)
        assert zproc.status() == psutil.STATUS_ZOMBIE
        birth = worker_birth(zproc)

        tid = _create_ready_task(conn, "zombie owner")
        claim_lock = f"{kb._host_prefix()}claim-z"
        now = int(time.time())
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO task_runs (task_id, profile, status, started_at, outcome) "
                "VALUES (?, 'coder', 'running', ?, NULL)",
                (tid, now - 600),
            )
            run_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
            conn.execute(
                "UPDATE tasks SET status='in_progress', current_run_id=?, "
                "worker_pid=?, claim_lock=? WHERE id=?",
                (run_id, proc.pid, claim_lock, tid),
            )
            conn.execute(
                "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) "
                "VALUES (?, ?, 'worker_bound', ?, ?)",
                (tid, run_id, json.dumps({"pid": os.getpid(), "started_at": now, "claim_lock": claim_lock}), now),
            )

        receipt = {"pid": proc.pid, "birth": birth, "admission_id": "adm-z"}
        monkeypatch.setattr(kor, "_owner_receipt", lambda _c, _t: receipt)
        monkeypatch.setattr(kor, "_admission_row", lambda _r: ("started", None))

        assert kor.owner_reclaim_paused(conn, tid) is True
        assert kor.owner_reclaim_blocked(conn, tid) is True
    finally:
        proc.wait(timeout=5)
        conn.close()


def test_managed_run_exit_code_tolerates_null_payload_and_none_pid(tmp_path: Path) -> None:
    db_path = tmp_path / "kanban.db"
    conn = kbc.connect(kb.init_db(db_path))
    try:
        tid = _create_ready_task(conn, "null payload")
        now = int(time.time())
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO task_runs (task_id, profile, status, started_at, outcome) "
                "VALUES (?, 'coder', 'running', ?, NULL)",
                (tid, now),
            )
            run_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
            conn.execute(
                "UPDATE tasks SET status='in_progress', current_run_id=?, claim_lock='lock-1' WHERE id=?",
                (run_id, tid),
            )
            conn.execute(
                "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) "
                "VALUES (?, ?, 'worker_result', NULL, ?)",
                (tid, run_id, now),
            )

        assert kor.managed_run_exit_code(conn, tid, None, "lock-1") is None

        # A worker_result lacking pid must not match worker_pid=None.
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) "
                "VALUES (?, ?, 'worker_result', ?, ?)",
                (tid, run_id, json.dumps({"claim_lock": "lock-1", "exit_code": 0}), now + 1),
            )
        assert kor.managed_run_exit_code(conn, tid, None, "lock-1") is None
        assert kor.managed_run_exit_code(conn, tid, 12345, None) is None
    finally:
        conn.close()


def test_respawn_guard_rate_limited_does_not_bypass_active_pr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "0")
    db_path = tmp_path / "kanban.db"
    conn = kbc.connect(kb.init_db(db_path))
    try:
        tid = _create_ready_task(conn, "pr already open")
        now = int(time.time())
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO task_runs (task_id, profile, status, started_at, ended_at, outcome, error) "
                "VALUES (?, 'coder', 'ended', ?, ?, 'rate_limited', '429 rate limit exceeded')",
                (tid, now - 60, now - 10),
            )
            conn.execute(
                "UPDATE tasks SET last_failure_error = '429 rate limit exceeded' WHERE id = ?",
                (tid,),
            )
            conn.execute(
                "INSERT INTO task_comments (task_id, author, body, created_at) "
                "VALUES (?, 'coder', 'Opened https://github.com/Banana-Navy/hermes-agent/pull/42', ?)",
                (tid, now - 5),
            )

        assert kbrg.check_respawn_guard(conn, tid) == "active_pr"
    finally:
        conn.close()


def test_respawn_guard_latest_run_handles_mixed_text_and_int_ended_at(tmp_path: Path) -> None:
    db_path = tmp_path / "kanban.db"
    conn = kbc.connect(kb.init_db(db_path))
    try:
        tid = _create_ready_task(conn, "mixed ended_at")
        now = int(time.time())
        with kb.write_txn(conn):
            # Old run with ISO TEXT ended_at (in SQLite TEXT sorts > INTEGER).
            conn.execute(
                "INSERT INTO task_runs (task_id, profile, status, started_at, ended_at, outcome, error) "
                "VALUES (?, 'coder', 'ended', ?, '2020-01-01T00:00:00Z', 'gave_up', 'provider authentication failed')",
                (tid, 1577836000),
            )
            # Newer run with INTEGER ended_at and non-auth outcome.
            conn.execute(
                "INSERT INTO task_runs (task_id, profile, status, started_at, ended_at, outcome, error) "
                "VALUES (?, 'coder', 'ended', ?, ?, 'blocked', NULL)",
                (tid, now - 60, now - 5),
            )
            conn.execute(
                "UPDATE tasks SET last_failure_error = 'provider authentication failed' WHERE id = ?",
                (tid,),
            )

        assert kbrg.check_respawn_guard(conn, tid) is None
    finally:
        conn.close()
