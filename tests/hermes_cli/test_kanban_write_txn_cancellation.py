"""Regression tests for SQLite write_txn and connection cleanup on BaseException."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import sqlite_safe_read


def test_write_txn_rolls_back_on_cancelled_error(tmp_path: Path) -> None:
    db_path = tmp_path / "kanban.db"
    conn = kbc.connect(kb.init_db(db_path))
    try:
        with pytest.raises(asyncio.CancelledError):
            with kb.write_txn(conn):
                conn.execute(
                    "INSERT INTO task_events (task_id, kind, payload, created_at) "
                    "VALUES ('t1', 'test', '{}', 1)"
                )
                raise asyncio.CancelledError()

        assert conn.in_transaction is False
        assert conn.execute("SELECT COUNT(*) FROM task_events").fetchone()[0] == 0

        # Subsequent write_txn must succeed cleanly (no poisoned transaction).
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO task_events (task_id, kind, payload, created_at) "
                "VALUES ('t2', 'test', '{}', 2)"
            )
        assert conn.execute("SELECT COUNT(*) FROM task_events").fetchone()[0] == 1
    finally:
        conn.close()


def test_nested_write_txn_rolls_back_savepoint_on_cancelled_error(tmp_path: Path) -> None:
    db_path = tmp_path / "kanban.db"
    conn = kbc.connect(kb.init_db(db_path))
    try:
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO task_events (task_id, kind, payload, created_at) "
                "VALUES ('outer', 'test', '{}', 1)"
            )
            with pytest.raises(asyncio.CancelledError):
                with kb.write_txn(conn, allow_nested=True):
                    conn.execute(
                        "INSERT INTO task_events (task_id, kind, payload, created_at) "
                        "VALUES ('inner', 'test', '{}', 2)"
                    )
                    raise asyncio.CancelledError()
        assert conn.in_transaction is False
        rows = [r[0] for r in conn.execute("SELECT task_id FROM task_events").fetchall()]
        assert rows == ["outer"]
    finally:
        conn.close()


def test_write_txn_rolls_back_on_commit_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "kanban.db"
    conn = kbc.connect(kb.init_db(db_path))
    real_exec = kbc._execute_boundary_with_retry

    def cancel_on_commit(c, sql: str) -> None:
        if sql == "COMMIT":
            raise asyncio.CancelledError()
        real_exec(c, sql)

    monkeypatch.setattr(kbc, "_execute_boundary_with_retry", cancel_on_commit)
    try:
        with pytest.raises(asyncio.CancelledError):
            with kb.write_txn(conn):
                conn.execute(
                    "INSERT INTO task_events (task_id, kind, payload, created_at) "
                    "VALUES ('t3', 'test', '{}', 3)"
                )
        assert conn.in_transaction is False
        assert conn.execute("SELECT COUNT(*) FROM task_events").fetchone()[0] == 0
    finally:
        conn.close()


def test_open_configured_closes_connection_on_cancelled_error(tmp_path: Path) -> None:
    db_path = tmp_path / "cancel_open.db"

    def cancel_under_lock(_conn):
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        kbc._open_configured(db_path, cancel_under_lock)

    assert sqlite_safe_read.has_live_connection(db_path) is False
