"""Store location and project scopes."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path


def home() -> Path:
    return Path(os.environ.get("KANERVA_HOME", Path.home() / ".kanerva")).expanduser()


def db_path() -> Path:
    return home() / "memory.sqlite"


def _git_layout(base: str) -> tuple[str, str, str] | None:
    """The working tree that holds ``base``, its git folder and the git folder of its repository, or None outside git."""
    try:
        out = subprocess.run(
            ["git", "-C", base, "rev-parse", "--show-toplevel", "--git-dir", "--git-common-dir"],
            capture_output=True, text=True, timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = [line.strip() for line in out.stdout.splitlines()]
    if out.returncode != 0 or len(lines) != 3 or not lines[0]:
        return None
    return lines[0], os.path.realpath(os.path.join(base, lines[1])), os.path.realpath(os.path.join(base, lines[2]))


def _plain_root(base: str) -> str:
    """Outside git, a project is the folder its agent started in, wherever inside it the agent has moved to since."""
    here = Path(base).resolve()
    started = os.environ.get("KANERVA_PROJECT_DIR")
    if started:
        anchor = Path(started).resolve()
        if anchor == here or anchor in here.parents:
            return str(anchor)
    return str(here)


def _base(cwd: str | None) -> str:
    return cwd or os.environ.get("KANERVA_PROJECT_DIR") or os.getcwd()


def project_root(cwd: str | None = None) -> str:
    """The folder that file paths are named from: the working tree that holds ``cwd``."""
    base = _base(cwd)
    layout = _git_layout(base)
    return layout[0] if layout else _plain_root(base)


def repository_root(cwd: str | None = None) -> str:
    """The folder a project's memory belongs to.

    A working tree added with ``git worktree`` has the memory of the repository it was added from, so a branch checked out
    beside the main tree starts with what the project already knows. Everywhere else this is ``project_root``.
    """
    base = _base(cwd)
    layout = _git_layout(base)
    if layout is None:
        return _plain_root(base)
    top, git_dir, common = layout
    if git_dir == common or not os.path.isdir(common):
        return top
    return os.path.dirname(common) if os.path.basename(common).startswith(".") else common


def project_scope(cwd: str | None = None) -> str:
    root = repository_root(cwd)
    return f"project:{Path(root).name}-{hashlib.sha1(root.encode()).hexdigest()[:8]}"
