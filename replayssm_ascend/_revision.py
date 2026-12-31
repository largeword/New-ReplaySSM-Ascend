"""Read a checkout's revision without requiring a Git executable on the NPU host."""

import re
from pathlib import Path


def git_commit(root: Path) -> str:
    """Return the commit of this checkout only, never an enclosing repository."""
    try:
        git = root / ".git"
        if git.is_file():  # Submodule or linked worktree.
            pointer = git.read_text().strip()
            if not pointer.startswith("gitdir: "):
                return "unknown"
            git = root / pointer.removeprefix("gitdir: ")
        commit = (git / "HEAD").read_text().strip()
        if commit.startswith("ref: "):
            ref = commit.removeprefix("ref: ")
            if not ref.startswith("refs/") or ".." in Path(ref).parts:
                return "unknown"
            common = git / "commondir"
            if common.is_file():
                git = git / common.read_text().strip()
            try:
                commit = (git / ref).read_text().strip()
            except FileNotFoundError:
                with (git / "packed-refs").open() as refs:
                    for line in refs:
                        oid, _, name = line.rstrip().partition(" ")
                        if name == ref:
                            commit = oid
                            break
    except (OSError, ValueError):
        return "unknown"
    return commit if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit) else "unknown"
