"""Writing files."""
from __future__ import annotations

import os
from pathlib import Path


def write_atomic(path: Path, text: str, newline: str | None = None) -> Path:
    """Write `text` (UTF-8) to `path` through a temporary file, so a failure never leaves a truncated
    file behind. newline: as in open() (None: the platform's line ending). Returns `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    try:
        partial.write_text(text, encoding="utf-8", newline=newline)
        os.replace(partial, path)
    finally:
        if partial.exists():
            try:
                partial.unlink()
            except OSError:
                pass
    return path
