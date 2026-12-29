"""Shared pipeline utilities used by both prep adapter and QA pipeline."""

from __future__ import annotations

import os


def env(name: str) -> str:
    """Read a required environment variable, stripping whitespace."""
    val = os.environ.get(name, "").strip()
    if not val:
        raise RuntimeError(f"Required environment variable {name} is not set")
    return val


def env_bool(name: str, default: bool = False) -> bool:
    """Read a boolean environment variable."""
    return os.environ.get(name, str(default)).lower() in ("true", "1", "yes")
