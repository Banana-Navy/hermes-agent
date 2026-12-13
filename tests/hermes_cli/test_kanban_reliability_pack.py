"""Unit tests for the Hermes kanban reliability pack:
1. Pre-flight workspace validation in ``kanban create``
2. Soft-deadline checkpoint notice in worker context + 80% dispatcher warning
3. Auto-resume git state preamble on retry attempts
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pytest

from hermes_cli import kanban as kcli
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kdisp


def _init_git_repo(repo_dir: Path) -> None:
    subprocess.run(["git", "init", "-q", str(repo_dir)], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "Test"], check=True)
    (repo_dir / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "init"], check=True)


def test_workspace_preflight_rejects_missing_and_non_git(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"
    err = kcli._validate_workspace_preflight("worktree", str(missing))
    assert err is not None and "does not exist" in err

    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    err_non_git = kcli._validate_workspace_preflight("worktree", str(plain_dir))
    assert err_non_git is not None and "not a git repository" in err_non_git

    # Plain directory is valid for dir:<path>
    assert kcli._validate_workspace_preflight("dir", str(plain_dir)) is None

    # Valid git repository passes worktree:<path>
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    assert kcli._validate_workspace_preflight("worktree", str(repo)) is None
    assert kcli._validate_workspace_preflight("scratch", None) is None


def test_worker_context_includes_soft_deadline_and_retry_resume_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes-home"))
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    # Simulate partial uncommitted edit left behind by attempt 1
    (repo / "README.md").write_text("hello\npartial progress\n", encoding="utf-8")

    conn = kbc.connect(tmp_path / "kanban.db")
    try:
        tid = kb.create_task(
            conn,
            title="Test soft deadline and resume",
            body="Do the thing.",
            assignee="code-builder",
            workspace_kind="dir",
            workspace_path=str(repo),
            max_runtime_seconds=2700,
        )
        # Attempt 1: soft deadline present, no resume section yet
        ctx1 = kb.build_worker_context(conn, tid)
        assert "Soft deadline: 2160s (36m)" in ctx1
        assert "### Resume state in workspace" not in ctx1

        # Simulate a closed failed run (attempt 1 timed out)
        now = int(time.time())
        conn.execute(
            "INSERT INTO task_runs (task_id, profile, status, started_at, ended_at, outcome, error) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (tid, "code-builder", "timed_out", now - 2700, now - 5, "timed_out", "elapsed 2705s > limit 2700s"),
        )
        conn.commit()

        # Attempt 2: resume section appears with commit + dirty file
        ctx2 = kb.build_worker_context(conn, tid)
        assert "### Resume state in workspace" in ctx2
        assert "init" in ctx2
        assert "M README.md" in ctx2
    finally:
        conn.close()


def test_enforce_max_runtime_emits_soft_deadline_once_without_killing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes-home"))
    conn = kbc.connect(tmp_path / "kanban.db")
    try:
        tid = kb.create_task(
            conn,
            title="Long running card",
            assignee="code-builder",
            max_runtime_seconds=1000,
        )
        now = int(time.time())
        lock = f"{kb._host_prefix()}99999"
        cur = conn.execute(
            "INSERT INTO task_runs (task_id, profile, status, started_at) VALUES (?, ?, ?, ?)",
            (tid, "code-builder", "running", now - 850),
        )
        run_id = cur.lastrowid
        conn.execute(
            "UPDATE tasks SET status = 'running', worker_pid = 99999, claim_lock = ?, "
            "started_at = ?, current_run_id = ? WHERE id = ?",
            (lock, now - 850, run_id, tid),
        )
        conn.commit()

        signalled: list[tuple[int, int]] = []
        timed_out = kdisp.enforce_max_runtime(conn, signal_fn=lambda pid, sig: signalled.append((pid, sig)))
        assert timed_out == []
        assert signalled == []

        # Warning emitted once (event + dispatcher comment)
        events = conn.execute(
            "SELECT kind FROM task_events WHERE task_id = ? AND kind = 'soft_deadline_warned'",
            (tid,),
        ).fetchall()
        assert len(events) == 1
        comments = conn.execute(
            "SELECT author, body FROM task_comments WHERE task_id = ? AND author = 'dispatcher'",
            (tid,),
        ).fetchall()
        assert len(comments) == 1
        assert "[soft-deadline]" in comments[0]["body"]

        # Second tick before limit does NOT duplicate the warning
        kdisp.enforce_max_runtime(conn, signal_fn=lambda pid, sig: signalled.append((pid, sig)))
        events_after = conn.execute(
            "SELECT kind FROM task_events WHERE task_id = ? AND kind = 'soft_deadline_warned'",
            (tid,),
        ).fetchall()
        assert len(events_after) == 1
    finally:
        conn.close()
