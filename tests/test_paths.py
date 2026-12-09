"""Which project a folder belongs to."""

import hashlib
import os
import shutil
import subprocess

import pytest

from kanerva import Memory
from kanerva.paths import project_root, project_scope, same_remote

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


def test_the_ways_to_reach_one_remote_have_one_name():
    names = {same_remote(url) for url in (
        "git@github.com:Owner/Repo.git", "https://github.com/owner/repo", "https://someone@github.com/owner/repo.git/",
        "ssh://git@github.com:22/owner/repo.git",
    )}
    assert names == {"github.com/owner/repo"}
    assert same_remote("https://github.com/owner/other") != same_remote("https://github.com/owner/repo")


def test_a_repository_keeps_its_memory_when_its_folder_moves(repo, tmp_path):
    git(repo, "remote", "add", "origin", "git@example.com:team/service.git")
    with Memory(tmp_path / "m.sqlite") as memory:
        first = memory.scope_of(str(repo))
        assert first == project_scope(str(repo))
        memory.write("Run the suite with make test-all", scope=first, kind="semantic")
        repo.rename(tmp_path / "renamed")
        assert memory.scope_of(str(tmp_path / "renamed" / "src")) == first
        assert project_scope(str(tmp_path / "renamed")) != first
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(tmp_path / "renamed"), str(clone)], check=True, capture_output=True)
    git(clone, "remote", "set-url", "origin", "https://example.com/team/service")
    with Memory(tmp_path / "m.sqlite") as later:
        assert later.scope_of(str(clone)) == first
        assert [item.text for item in later.retrieve("how do I run the suite", 100, scope=later.scope_of(str(clone))).items] == ["Run the suite with make test-all"]


def test_a_repository_without_a_remote_is_known_by_its_place(repo, tmp_path):
    with Memory(tmp_path / "m.sqlite") as memory:
        first = memory.scope_of(str(repo))
        repo.rename(tmp_path / "renamed")
        assert memory.scope_of(str(tmp_path / "renamed")) != first
        assert memory.db.execute("SELECT count(*) FROM projects").fetchone()[0] == 0


def test_adopting_a_scope_takes_its_repository_along(repo, tmp_path):
    git(repo, "remote", "add", "origin", "git@example.com:team/service.git")
    with Memory(tmp_path / "m.sqlite") as memory:
        first = memory.scope_of(str(repo))
        memory.write("Run the suite with make test-all", scope=first, kind="semantic")
        assert memory.adopt(first, "project:elsewhere") == (1, 0)
        assert memory.scope_of(str(repo)) == "project:elsewhere"


def test_the_hooks_follow_a_repository_that_moved(repo, tmp_path, monkeypatch):
    from kanerva import hooks
    from kanerva.mcp_server import Server

    monkeypatch.setenv("KANERVA_HOME", str(tmp_path / "home"))
    git(repo, "remote", "add", "origin", "git@example.com:team/service.git")
    monkeypatch.setenv("KANERVA_PROJECT_DIR", str(repo))
    server = Server()
    server.call("memory_remember", {"text": "Run the suite with make test-all from the repository root"})
    server.mem.close()
    repo.rename(tmp_path / "renamed")
    moved = str(tmp_path / "renamed")
    assert "make test-all" in hooks.handle("prompt", {"session_id": "s", "cwd": moved, "prompt": "how do I run the test suite?"})
    monkeypatch.setenv("KANERVA_PROJECT_DIR", moved)
    again = Server()
    assert again.call("memory_search", {"query": "how do I run the test suite"})["memories"]
    again.mem.close()
