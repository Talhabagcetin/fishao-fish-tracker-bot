from __future__ import annotations

import sys
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"))


def bundle_data_dir() -> Path:
    """Return directory containing read-only bundled JSON data files."""
    if is_frozen():
        return Path(sys._MEIPASS) / "data"  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent.parent / "data"


def app_runtime_dir() -> Path:
    """Return writable directory next to the .exe (or repo root in dev mode)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def bundle_assets_dir() -> Path:
    """Return directory containing bundled assets (icon, logo)."""
    if is_frozen():
        return Path(sys._MEIPASS) / "assets"  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent.parent / "assets"
