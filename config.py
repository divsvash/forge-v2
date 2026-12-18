"""
config.py — where Forge keeps things, and which model it talks to.

Phase 05 (public beta) problem: every path in Forge was computed relative
to the source file (`Path(__file__).parent`). That is fine when you run
`python forge.py` from a clone, and wrong once Forge is pip-installed,
because the "source directory" is then site-packages: the SQLite memory and
run records would be written into the Python install.

Everything here is environment-driven and defaults to the previous
behaviour, so a plain clone behaves exactly as before:

  FORGE_HOME       data dir for forge_memory.db and runs/   (default: source dir)
  FORGE_WORKSPACE  directory the agent may read/write       (default: ../workspace)
  FORGE_MODEL      Ollama model tag                         (default: qwen2.5-coder:3b)
  OLLAMA_HOST      Ollama base URL                          (default: http://localhost:11434)

Functions, not constants, so callers (and tests) can re-read the
environment. Modules still bind their own module-level constants at import
(DB_PATH, RUNS_DIR, WORKSPACE) because the test-suite patches those.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_MODEL = "qwen2.5-coder:3b"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
_SOURCE_DIR = Path(__file__).resolve().parent


def data_dir() -> Path:
    """Directory holding forge_memory.db and runs/. Created if FORGE_HOME is set."""
    env = os.environ.get("FORGE_HOME", "").strip()
    if not env:
        return _SOURCE_DIR
    path = Path(env).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def workspace_dir() -> Path:
    """The only directory the agent's file tools may touch."""
    env = os.environ.get("FORGE_WORKSPACE", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return _SOURCE_DIR.parent / "workspace"


def model_name() -> str:
    return os.environ.get("FORGE_MODEL", "").strip() or DEFAULT_MODEL


def ollama_url() -> str:
    """Base URL, tolerant of the bare host:port form Ollama itself documents."""
    raw = os.environ.get("OLLAMA_HOST", "").strip() or DEFAULT_OLLAMA_URL
    if "://" not in raw:
        raw = "http://" + raw
    return raw.rstrip("/")
