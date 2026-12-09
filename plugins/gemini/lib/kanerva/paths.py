"""Store location and project scopes."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path

_WITH_SCHEME = re.compile(r"[a-z][a-z0-9+.-]*://(?:[^@/]*@)?([^/:]+)(?::\d+)?/(.*)", re.I)
_SCP_LIKE = re.compile(r"(?:[^@/]*@)?([^/:]+):(?!/)(.*)")  # git@host:owner/name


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


def _repository(base: str) -> tuple[str, tuple[str, str, str] | None]:
    """The folder the memory of ``base`` belongs to, and the git layout it was read from, if there is one."""
    layout = _git_layout(base)
    if layout is None:
        return _plain_root(base), None
    top, git_dir, common = layout
    if git_dir == common or not os.path.isdir(common):
        return top, layout
    return (os.path.dirname(common) if os.path.basename(common).startswith(".") else common), layout


def repository_root(cwd: str | None = None) -> str:
    """The folder a project's memory belongs to.

    A working tree added with ``git worktree`` has the memory of the repository it was added from, so a branch checked out
    beside the main tree starts with what the project already knows. Everywhere else this is ``project_root``.
    """
    return _repository(_base(cwd))[0]


def _scope(root: str) -> str:
    return f"project:{Path(root).name}-{hashlib.sha1(root.encode()).hexdigest()[:8]}"


def project_scope(cwd: str | None = None) -> str:
    return _scope(repository_root(cwd))


def same_remote(url: str) -> str:
    """An address of a remote without what differs between ways to reach it: the scheme, the user, the port and ``.git``."""
    url = url.strip().strip('"')
    found = _WITH_SCHEME.fullmatch(url) or _SCP_LIKE.fullmatch(url)
    host, path = found.groups() if found else ("", url)
    path = path.rstrip("/")
    return f"{host}/{path[:-4] if path.endswith('.git') else path}".strip("/").lower()


def _origin(config: Path) -> str | None:
    """The address of ``origin`` in a git config file, read without starting git."""
    try:
        lines = config.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    inside = False
    for line in lines:
        line = line.strip()
        if line.startswith("["):
            inside = line.replace(" ", "").lower() == '[remote"origin"]'
        elif inside and line.lower().startswith("url") and "=" in line:
            return line.split("=", 1)[1].strip() or None
    return None


def project(cwd: str | None = None) -> tuple[str, str | None]:
    """The scope a folder has by its place on disk, and a name for its repository that does not depend on that place.

    The name comes from the address of ``origin``, so it is the same after the folder is moved or renamed, and in a
    second clone. It is a hash, since an address can say more than a store needs to keep. A folder outside git, and
    a repository without ``origin``, have no such name.
    """
    root, layout = _repository(_base(cwd))
    address = _origin(Path(layout[2], "config")) if layout else None
    identity = "remote:" + hashlib.sha1(same_remote(address).encode()).hexdigest()[:16] if address else None
    return _scope(root), identity
