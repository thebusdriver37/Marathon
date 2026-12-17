"""Versioned, proposer-editable harness text for benchmark runs.

Marathon's defaults apply unless MARATHON_HARNESS_DIR is set. A configured
harness fails closed on a missing file so a typo cannot silently run the
defaults and be scored as an edit. Text is read once per process, which pins a
router to the harness it started with for the length of a run.
"""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path

FILES = (
    "system_prompt.md",
    "runtime.md",
    "memory.md",
    "recovery/stalled.md",
    "recovery/stalled_final.md",
    "recovery/tool_protocol.md",
)


def harness_dir() -> Path | None:
    configured = os.getenv("MARATHON_HARNESS_DIR")
    return Path(configured).expanduser().resolve() if configured else None


@functools.lru_cache(maxsize=None)
def _load(directory: Path) -> dict[str, str]:
    return {name: (directory / name).read_text(encoding="utf-8") for name in FILES}


def harness_text(name: str, default: str) -> str:
    directory = harness_dir()
    return default if directory is None else _load(directory)[name]


def harness_sha() -> str:
    """Content identity of the loaded harness, or "" when using the defaults."""
    directory = harness_dir()
    if directory is None:
        return ""
    digest = hashlib.sha256()
    for name, text in sorted(_load(directory).items()):
        digest.update(f"{name}\0{len(text.encode('utf-8'))}\0".encode())
        digest.update(text.encode("utf-8"))
    return digest.hexdigest()[:12]
