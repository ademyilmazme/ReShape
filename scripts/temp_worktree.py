"""Run a command in a temporary worktree of this repository, outside the folder that holds the
repository, and remove the worktree afterwards::

    python scripts/temp_worktree.py HEAD -- python -m pytest -q tests/architecture
    python scripts/temp_worktree.py --branch try-x Development -- <command>

``{}`` in the command is replaced by the worktree's path; the command also starts there. Without
``--branch`` the worktree is detached. The removal is never forced: a worktree with uncommitted
or untracked files stays, and its path is printed (files Git ignores do not count and are lost).
Commits made on a detached HEAD are kept as a branch ``kept/<name>``. Shared data are not copied
or linked: pass their path (``RESHAPE_BENCH_DATA``). Exit code: the command's, or 3 if the
worktree had to stay.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def git(*args: str, repo: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def place(repo: Path, root: Path | None = None) -> Path:
    """A new empty folder for the worktree, never inside the folder that holds ``repo``."""
    root = Path(tempfile.gettempdir() if root is None else root).resolve()
    if root.is_relative_to(repo.resolve().parent):
        raise SystemExit(f"{root} is inside {repo.resolve().parent}: choose another place")
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="reshape-wt-", dir=root))


def remove(path: Path, start: str, repo: Path) -> str | None:
    """Remove the worktree; the reason if it has to stay."""
    head = git("rev-parse", "HEAD", repo=path).stdout.strip()
    detached = git("symbolic-ref", "-q", "HEAD", repo=path).returncode != 0
    held = git("for-each-ref", "--contains", head, "refs/heads", repo=repo).stdout.strip()
    if detached and head != start and not held:
        kept = git("branch", f"kept/{path.name}", head, repo=repo)
        if kept.returncode:
            return kept.stderr.strip()
        print(f"commits kept on branch kept/{path.name}", file=sys.stderr)
    done = git("worktree", "remove", str(path), repo=repo)
    return done.stderr.strip() if done.returncode else None


def main(argv: list[str] | None = None, repo: Path = REPO) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("::")[0])
    ap.add_argument("ref", help="commit or branch to check out")
    ap.add_argument("--branch", help="create this branch at REF for the worktree")
    ap.add_argument("--root", type=Path, help="where to put it (default: the system's temp folder)")
    ap.add_argument("command", nargs=argparse.REMAINDER, help="-- command and its arguments")
    a = ap.parse_args(argv)
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command:
        ap.error("no command given")
    path = place(repo, a.root)
    how = ["-b", a.branch] if a.branch else ["--detach"]
    made = git("worktree", "add", *how, str(path), a.ref, repo=repo)
    if made.returncode:
        path.rmdir()
        print(made.stderr.strip(), file=sys.stderr)
        return 2
    start = git("rev-parse", "HEAD", repo=path).stdout.strip()
    code = 1
    try:
        code = subprocess.run([c.replace("{}", str(path)) for c in command], cwd=path).returncode
    finally:
        why = remove(path, start, repo)
        if why:
            print(f"worktree left at {path}: {why}", file=sys.stderr)
            code = 3
    return code


if __name__ == "__main__":
    raise SystemExit(main())
