"""``scripts/temp_worktree.py``: the worktree goes, work never does."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not found")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "temp_worktree.py"
spec = importlib.util.spec_from_file_location("temp_worktree", SCRIPT)
tw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tw)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for who in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{who}_NAME", "test")
        monkeypatch.setenv(f"GIT_{who}_EMAIL", "test@example.com")
    r = tmp_path / "repos" / "project"
    r.mkdir(parents=True)
    _git(r, "init", "-q")
    (r / "a.txt").write_text("a")
    (r / ".gitignore").write_text("cache/\n")
    _git(r, "add", ".")
    _git(r, "commit", "-q", "-m", "first")
    return r


def _run(repo: Path, root: Path, code: str, *options: str) -> int:
    argv = ["--root", str(root), *options, "HEAD", "--", sys.executable, "-c", code]
    return tw.main(argv, repo=repo)


def test_the_worktree_is_removed_and_the_exit_code_kept(repo, tmp_path):
    out = tmp_path / "out"
    seen = tmp_path / "seen.txt"
    code = (
        "import pathlib, sys; pathlib.Path('cache').mkdir(); "
        "pathlib.Path('cache/x').write_text('x'); "
        f"pathlib.Path({str(seen)!r}).write_text(pathlib.Path('a.txt').read_text()); sys.exit(5)"
    )
    assert _run(repo, out, code) == 5
    assert seen.read_text() == "a"
    assert list(out.iterdir()) == []
    assert len(_git(repo, "worktree", "list").splitlines()) == 1


def test_uncommitted_work_keeps_the_worktree(repo, tmp_path, capsys):
    out = tmp_path / "out"
    assert _run(repo, out, "open('new.txt', 'w').write('n')") == 3
    (left,) = out.iterdir()
    assert (left / "new.txt").read_text() == "n"
    assert str(left) in capsys.readouterr().err


def test_commits_on_a_detached_head_become_a_branch(repo, tmp_path):
    out = tmp_path / "out"
    code = "import subprocess; subprocess.check_call('git commit -q --allow-empty -m work'.split())"
    assert _run(repo, out, code) == 0
    assert list(out.iterdir()) == []
    (kept,) = _git(repo, "for-each-ref", "--format=%(refname:short)", "refs/heads/kept").split()
    assert _git(repo, "log", "-1", "--format=%s", kept).strip() == "work"


def test_no_worktree_beside_the_repository(repo):
    with pytest.raises(SystemExit, match="choose another place"):
        tw.place(repo, repo.parent / "copy")
    assert not (repo.parent / "copy").exists()
