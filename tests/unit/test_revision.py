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
