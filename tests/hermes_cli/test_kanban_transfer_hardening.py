"""Regression tests for kanban_transfer path traversal protection and atomic import cleanup."""

from __future__ import annotations

import json
import sqlite3
import tarfile
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_transfer as kt


def test_relocate_imported_rows_drops_path_traversal_attachments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes_home"))
    secret = tmp_path / "host_secret.txt"
    secret.write_text("top-secret\n", encoding="utf-8")

    slug = "imported-sec"
    kb.write_board_metadata(slug, name=slug)
    kb.init_db(board=slug)
    with kbc.connect_closing(board=slug) as conn:
        tid = kb.create_task(conn, title="t1")
        with kb.write_txn(conn):
            conn.execute("PRAGMA foreign_keys = OFF")
            conn.execute(
                "INSERT INTO task_attachments (task_id, filename, stored_path, content_type, size, created_at) "
                "VALUES (?, 'host_secret.txt', ?, 'text/plain', 11, 1)",
                (str(tmp_path), str(secret)),
            )
            conn.execute(
                "INSERT INTO task_attachments (task_id, filename, stored_path, content_type, size, created_at) "
                "VALUES ('../../..', 'host_secret.txt', ?, 'text/plain', 11, 1)",
                (str(secret),),
            )
            # Valid attachment inside attachments_root/<tid>/good.txt
            good = kb.attachments_root(slug) / tid / "good.txt"
            good.parent.mkdir(parents=True, exist_ok=True)
            good.write_text("safe\n", encoding="utf-8")
            conn.execute(
                "INSERT INTO task_attachments (task_id, filename, stored_path, content_type, size, created_at) "
                "VALUES (?, 'good.txt', '/old/path/good.txt', 'text/plain', 5, 1)",
                (tid,),
            )

        stats, _warnings = kt._relocate_imported_rows(conn, slug)
        rows = conn.execute("SELECT filename, stored_path FROM task_attachments").fetchall()

    assert stats["attachments"] == 1
    assert [r["filename"] for r in rows] == ["good.txt"]
    assert Path(rows[0]["stored_path"]).resolve().is_relative_to(kb.attachments_root(slug).resolve())


def test_import_board_cleans_up_board_dir_on_corrupt_sqlite_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes_home"))

    archive_src = tmp_path / "bad_board"
    archive_src.mkdir()
    (archive_src / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "board": "corrupt-board"}),
        encoding="utf-8",
    )
    (archive_src / "kanban.db").write_bytes(b"not a valid sqlite database")

    archive_path = tmp_path / "corrupt-board.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tf:
        tf.add(archive_src, arcname="corrupt-board")

    with pytest.raises((sqlite3.DatabaseError, ValueError, RuntimeError)):
        kt.import_board(str(archive_path))

    assert not kb.board_dir("corrupt-board").exists()
