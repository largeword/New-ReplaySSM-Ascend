"""Read a checkout's revision without requiring a Git executable on the NPU host."""

import re
from importlib import metadata, util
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


def _package_commit(root: Path) -> str:
    revision = git_commit(root.parent)
    if revision != "unknown":
        return revision
    # setuptools-scm wheels can retain a short Git revision even without .git.
    try:
        source = (root / "_version.py").read_text()
    except (OSError, ValueError):
        return "unknown"
    match = re.search(r"""^__commit_id__\s*=\s*(?:commit_id\s*=\s*)?['"]g?([0-9a-f]{7,64})['"]""", source, re.M)
    return match[1] if match else "unknown"


def upstream_revisions() -> str:
    """Identify editable installs without importing either runtime or probing hardware."""
    fields = []
    for name, package in (("vllm", "vllm"), ("ascend", "vllm_ascend")):
        try:
            version = metadata.version(package)
        except metadata.PackageNotFoundError:
            version = "unknown"
        try:
            spec = util.find_spec(package)
            root = Path(spec.origin).resolve().parent if spec and spec.origin else None
        except (ImportError, OSError, ValueError):
            root = None
        commit = _package_commit(root) if root else "unknown"
        fields.append(f"{name}_version={version} {name}={root or 'unknown'} {name}_commit={commit}")
    return " ".join(fields)
