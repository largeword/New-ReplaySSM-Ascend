"""Run-time commit lookup also works on Ascend hosts without a git executable."""

from replayssm_ascend._revision import git_commit


def test_checkout_revision_ignores_enclosing_repository_and_invalid_head(tmp_path):
    git = tmp_path / ".git"
    git.mkdir()
    revision = "abcdef01" * 5
    (git / "HEAD").write_text(f"{revision}\n")
    assert git_commit(tmp_path) == revision

    copied = tmp_path / "copied-project"
    copied.mkdir()
    assert git_commit(copied) == "unknown"
    (git / "HEAD").write_text("unresolved/branch\n")
    assert git_commit(tmp_path) == "unknown"


def test_linked_worktree_reads_packed_and_loose_refs(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    git = tmp_path / "common"
    worktree = git / "worktrees/checkout"
    worktree.mkdir(parents=True)
    (checkout / ".git").write_text("gitdir: ../common/worktrees/checkout\n")
    (worktree / "HEAD").write_text("ref: refs/heads/feature/test\n")
    (worktree / "commondir").write_text("../..\n")
    assert git_commit(checkout) == "unknown"

    packed, current = "a" * 40, "b" * 40
    (git / "packed-refs").write_text(f"# pack-refs\n{current} refs/heads/main\n{packed} refs/heads/feature/test\n")
    assert git_commit(checkout) == packed
    branch = git / "refs/heads/feature/test"
    branch.parent.mkdir(parents=True)
    branch.write_text(f"{current}\n")
    assert git_commit(checkout) == current


def test_candidate_cache_tracks_editable_upstream_commits_and_wheels(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from replayssm_ascend import _revision, serve

    def spec(package):
        return SimpleNamespace(origin=str(tmp_path / package / package / "__init__.py"))

    monkeypatch.setattr(_revision.util, "find_spec", spec)
    wheel = tmp_path / "vllm/vllm"
    wheel.mkdir(parents=True)
    (wheel / "_version.py").write_text("__commit_id__ = commit_id = 'g123456789'\nraise AssertionError()")
    git = tmp_path / "vllm_ascend/.git"
    git.mkdir(parents=True)
    (git / "HEAD").write_text("b" * 40)
    versions = _revision.upstream_revisions()
    assert "vllm_commit=123456789" in versions and "ascend_commit=" + "b" * 40 in versions
    key = serve._cache_key({}, "candidate", "fused")
    (git / "HEAD").write_text("c" * 40)
    assert key != serve._cache_key({}, "candidate", "fused")
