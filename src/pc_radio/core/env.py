"""Minimal stdlib .env loader so API keys stay in gitignored .env files, never in source code."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_ENV_PATH = Path(__file__).resolve().parents[3] / ".env"


def load_dotenv(path: str | Path | None = None) -> None:
    """Populate os.environ from a local .env file without overriding existing env vars."""
    candidates = [Path(path)] if path is not None else [Path.cwd() / ".env", DEFAULT_ENV_PATH]
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        for raw_line in resolved.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


def require_gemini_api_key() -> str:
    """Load .env and return GEMINI_API_KEY, raising a clear error if missing."""
    load_dotenv()
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add `GEMINI_API_KEY=your_key` to a local `.env` file "
            "(gitignored) or export GEMINI_API_KEY in your shell."
        )
    return key
