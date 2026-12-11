"""The guide for agents, ``USAGE.md``: its text, and the copy kept beside the store."""

from __future__ import annotations

import os
from pathlib import Path

from .paths import home

NAME = "USAGE.md"
SOURCE = Path(__file__).with_name(NAME)


def text() -> str:
    return SOURCE.read_text(encoding="utf-8")


def kept_path() -> Path:
    """Where the copy lives: one place for every agent, however the plugin was installed."""
    return home() / NAME


def keep() -> Path | None:
    """Write the guide beside the store unless the copy there is current, and return its path.

    An instruction file can name that copy, and it follows the plugin when the plugin is updated. A folder that cannot be
    written costs the copy and nothing else.
    """
    path = kept_path()
    try:
        wanted = text()
        if not path.exists() or path.read_text(encoding="utf-8") != wanted:
            path.parent.mkdir(parents=True, exist_ok=True)
            fresh = path.with_name(f"{NAME}.{os.getpid()}")
            fresh.write_text(wanted, encoding="utf-8")
            os.replace(fresh, path)
        return path
    except OSError:
        return None
