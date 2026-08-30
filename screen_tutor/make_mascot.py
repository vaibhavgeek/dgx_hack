"""Backwards-compat shim: generate the default mascot PNG.

The real implementation now lives in `screen_tutor.character`. This
module is kept so `main.py`'s auto-generation path (and any external
scripts) still work.
"""
from __future__ import annotations

from pathlib import Path

from .character import Character


def make_default_mascot(path: Path, size: int = 512) -> Path:
    return Character(size=size).save_still(path, expression="idle")


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("assets/mascot.png")
    p = make_default_mascot(out)
    print(f"wrote {p}")
