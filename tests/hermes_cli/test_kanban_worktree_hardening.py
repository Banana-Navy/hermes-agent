"""Regression tests for kanban worktree isolation, rollback, and safe teardown."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db_workspace as kbw


def _run_git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"git {' '.join(args)} failed: {res.stderr or res.stdout}"
    return res


def _init_repo_with_origin(tmp_path: Path) -> tuple[Path, Path]:
    bare = tmp_path / "origin.git"
    bare.mkdir()
    _run_git(bare, "init", "--bare")

    repo = tmp_path / "repo"
    repo.mkdir()
    _run_git(repo, "init", "-b", "main")
    _run_git(repo, "config", "user.name", "Hermes Test")
    _run_git(repo, "config", "user.email", "hermes-test@example.com")
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    _run_git(repo, "add", "README.md")
    _run_git(repo, "commit", "-m", "init")
    _run_git(repo, "remote", "add", "origin", str(bare))
    _run_git(repo, "push", "-u", "origin", "main")
    return repo, bare


def test_ensure_git_worktree_replaces_empty_non_worktree_dir(tmp_path: Path) -> None:
    repo, _ = _init_repo_with_origin(tmp_path)
    target = repo / ".worktrees" / "t_empty"
    target.mkdir(parents=True)

    kbw._ensure_git_worktree(repo, target, "wt/t_empty")

    assert kbw._is_linked_worktree_checkout(target) is True
    assert kbw._git_current_branch(target) == "wt/t_empty"


def test_ensure_git_worktree_refuses_non_empty_non_worktree_dir(tmp_path: Path) -> None:
    repo, _ = _init_repo_with_origin(tmp_path)
    target = repo / ".worktrees" / "t_nonempty"
    target.mkdir(parents=True)
    (target / "stray.txt").write_text("do not overwrite\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="not a linked git worktree"):
        kbw._ensure_git_worktree(repo, target, "wt/t_nonempty")

    assert (target / "stray.txt").read_text(encoding="utf-8") == "do not overwrite\n"


def test_ensure_git_worktree_rolls_back_partial_dir_and_branch_on_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _ = _init_repo_with_origin(tmp_path)
    target = repo / ".worktrees" / "t_timeout"
    branch = "wt/t_timeout"
    real_git = kbw._git
    timed_out_once = {"done": False}

    def flaky_git(cwd: Path, *args: str, timeout: float = 30):
        if args[:2] == ("worktree", "add") and not timed_out_once["done"]:
            timed_out_once["done"] = True
            target.mkdir(parents=True, exist_ok=True)
            (target / "partial").write_text("halfway\n", encoding="utf-8")
            real_git(repo, "branch", branch, "HEAD", timeout=15)
            raise subprocess.TimeoutExpired(cmd=["git", *args], timeout=timeout)
        return real_git(cwd, *args, timeout=timeout)

    monkeypatch.setattr(kbw, "_git", flaky_git)

    with pytest.raises(RuntimeError, match="timed out"):
        kbw._ensure_git_worktree(repo, target, branch)

    assert not target.exists()
    assert not kbw._git_branch_exists(repo, branch)

    # Retry now succeeds cleanly.
    kbw._ensure_git_worktree(repo, target, branch)
    assert kbw._is_linked_worktree_checkout(target) is True
    assert kbw._git_current_branch(target) == branch


def test_cleanup_worktree_preserves_embedded_repo_via_removal_blocker(tmp_path: Path) -> None:
    repo, _ = _init_repo_with_origin(tmp_path)
    (repo / ".gitignore").write_text("ignored_sub/\n", encoding="utf-8")
    _run_git(repo, "add", ".gitignore")
    _run_git(repo, "commit", "-m", "ignore sub")
    _run_git(repo, "push", "origin", "main")

    target = repo / ".worktrees" / "t_embed"
    kbw._ensure_git_worktree(repo, target, "wt/t_embed")
    _run_git(target, "push", "-u", "origin", "wt/t_embed")

    embedded = target / "ignored_sub"
    embedded.mkdir()
    _run_git(embedded, "init", "-b", "main")
    _run_git(embedded, "config", "user.name", "Hermes Test")
    _run_git(embedded, "config", "user.email", "hermes-test@example.com")
    (embedded / "data.txt").write_text("private\n", encoding="utf-8")
    _run_git(embedded, "add", "data.txt")
    _run_git(embedded, "commit", "-m", "private commit")

    kbw._cleanup_worktree_workspace("t_embed", str(target), "wt/t_embed")

    assert target.exists(), "Worktree holding an ignored embedded git repo must be preserved"
    assert (embedded / "data.txt").exists()


def test_cleanup_worktree_does_not_delete_unpushed_wt_branch_when_head_detached(
    tmp_path: Path,
) -> None:
    repo, _ = _init_repo_with_origin(tmp_path)
    target = repo / ".worktrees" / "t_detached"
    branch = "wt/t_detached"
    kbw._ensure_git_worktree(repo, target, branch)

    # Create an unpushed commit on wt/t_detached, then detach HEAD onto origin/main.
    (target / "work.txt").write_text("unpushed\n", encoding="utf-8")
    _run_git(target, "add", "work.txt")
    _run_git(target, "commit", "-m", "unpushed work on wt branch")
    _run_git(target, "checkout", "--detach", "origin/main")

    kbw._cleanup_worktree_workspace("t_detached", str(target), branch)

    # Worktree was clean and detached on pushed commit, so it may be removed,
    # but wt/t_detached MUST NOT be force-deleted because HEAD was not on it.
    assert kbw._git_branch_exists(repo, branch) is True
