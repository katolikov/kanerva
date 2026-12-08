"""Which project a folder belongs to."""

import hashlib
import os
import shutil
import subprocess

import pytest

from kanerva.paths import project_root, project_scope

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def git(folder, *args):
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com", "-c", "protocol.file.allow=always"]
    subprocess.run(["git", "-C", str(folder), *identity, *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    folder = tmp_path / "repo"
    (folder / "src").mkdir(parents=True)
    git(folder, "init", "-q")
    git(folder, "commit", "-q", "--allow-empty", "-m", "start")
    return folder


def test_a_repository_is_one_project_from_any_of_its_folders(repo):
    root = os.path.realpath(repo)
    assert project_scope(str(repo)) == f"project:repo-{hashlib.sha1(root.encode()).hexdigest()[:8]}"
    assert project_scope(str(repo / "src")) == project_scope(str(repo))


def test_a_worktree_has_the_memory_of_its_repository(repo, tmp_path):
    tree = tmp_path / "feature"
    git(repo, "worktree", "add", "-q", str(tree), "-b", "feature")
    (tree / "src").mkdir(exist_ok=True)
    assert project_scope(str(tree / "src")) == project_scope(str(repo))
    assert project_root(str(tree / "src")) == os.path.realpath(tree)


def test_worktrees_of_a_bare_repository_share_one_memory(repo, tmp_path):
    bare = tmp_path / "project" / ".bare"
    subprocess.run(["git", "clone", "-q", "--bare", str(repo), str(bare)], check=True, capture_output=True)
    git(bare, "worktree", "add", "-q", str(tmp_path / "project" / "one"), "-b", "one")
    git(bare, "worktree", "add", "-q", str(tmp_path / "project" / "two"), "-b", "two")
    assert project_scope(str(tmp_path / "project" / "one")) == project_scope(str(tmp_path / "project" / "two"))
    assert project_scope(str(tmp_path / "project" / "one")).startswith("project:project-")


def test_a_submodule_is_a_project_of_its_own(repo, tmp_path):
    library = tmp_path / "library"
    library.mkdir()
    git(library, "init", "-q")
    git(library, "commit", "-q", "--allow-empty", "-m", "start")
    git(repo, "submodule", "add", "-q", str(library), "vendor/library")
    inside = os.path.realpath(repo / "vendor" / "library")
    assert project_scope(inside) == f"project:library-{hashlib.sha1(inside.encode()).hexdigest()[:8]}"


def test_outside_git_a_project_is_the_folder_the_agent_started_in(tmp_path, monkeypatch):
    (tmp_path / "plain" / "src").mkdir(parents=True)
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.setenv("KANERVA_PROJECT_DIR", str(tmp_path / "plain"))
    assert project_scope(str(tmp_path / "plain" / "src")) == project_scope(str(tmp_path / "plain")) == project_scope()
    assert project_root(str(tmp_path / "plain" / "src")) == os.path.realpath(tmp_path / "plain")
    assert project_scope(str(tmp_path / "elsewhere")) != project_scope()
