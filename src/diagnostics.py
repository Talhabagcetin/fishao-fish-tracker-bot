"""Cheap, never-raising evidence files friends can send back (debug_failed/)."""
from __future__ import annotations

import platform
import time
from pathlib import Path
from typing import Optional

from .catch_logic import _kind_files
from .version import display_version

_ENERGY_MIN_INTERVAL_S = 10.0
_last_energy_save = 0.0
_info_written = False


def save_energy_frame(out_dir: Path, frame, keep: int = 20, now: Optional[float] = None) -> bool:
    """Save an energy frame the reader failed on; at most one file per 10 s. Never raises."""
    global _last_energy_save
    try:
        mono = time.monotonic()
        if _last_energy_save and mono - _last_energy_save < _ENERGY_MIN_INTERVAL_S:
            return False
        if frame is None or getattr(frame, "size", 0) == 0:
            return False
        from .imageio import imwrite_unicode

        _last_energy_save = mono
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"_{int((time.time() % 1) * 1000):03d}"
        imwrite_unicode(out_dir / f"energy_{ts}.png", frame)
        files = sorted(_kind_files(out_dir, "energy_"), key=lambda p: (p.stat().st_mtime, p.name))
        for old in files[: max(0, len(files) - keep)]:
            try:
                old.unlink()
            except OSError:
                pass
        return True
    except Exception:
        return False


def _dpi_scale() -> str:
    try:
        import ctypes

        u = ctypes.windll.user32
        try:
            return f"{u.GetDpiForSystem() / 96.0:.2f}"
        except Exception:
            dc = u.GetDC(0)
            try:
                return f"{ctypes.windll.gdi32.GetDeviceCaps(dc, 88) / 96.0:.2f}"
            finally:
                u.ReleaseDC(0, dc)
    except Exception:
        return "unknown"


def _roi_size(roi) -> str:
    try:
        return f"{int(roi.width)}x{int(roi.height)}" if roi is not None else "none"
    except Exception:
        return "unknown"


def write_info_once(out_dir: Path, popup_roi=None, energy_roi=None, version: str = "") -> bool:
    """Append one system-info block to info.txt, once per app start. Never raises."""
    global _info_written
    if _info_written:
        return False
    _info_written = True
    try:
        try:
            import mss

            with mss.mss() as sct:
                m = sct.monitors[1]
                screen = f"{m['width']}x{m['height']}"
        except Exception:
            screen = "unknown"
        try:
            from .game_window import GameWindowTracker

            rect, minimized = GameWindowTracker().poll()
            game = f"{rect[2]}x{rect[3]} at ({rect[0]},{rect[1]})" if rect else (
                "minimized" if minimized else "not found"
            )
        except Exception:
            game = "unknown"
        lines = [
            f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} ---",
            f"app_version: {version or display_version()}",
            f"cpu: {platform.processor() or 'unknown'}",
            f"screen: {screen}",
            f"dpi_scale: {_dpi_scale()}",
            f"game_client: {game}",
            f"popup_roi: {_roi_size(popup_roi)}",
            f"energy_roi: {_roi_size(energy_roi)}",
            "",
        ]
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "info.txt", "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return True
    except Exception:
        return False


_CATCH_LOG_KEEP = 500


def log_catch(
    out_dir: Path,
    stars: int,
    raw_name: str,
    fish_name: str,
    official_stars,
    exp: int,
    keep: int = _CATCH_LOG_KEEP,
    raw_exp: str = "",
) -> bool:
    """Append one line per recorded catch to catches.log, trimmed to the last `keep` lines. Never raises."""
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "catches.log"
        raw = str(raw_name).replace("\n", " ").replace("\t", " ")
        line = (
            f"{time.strftime('%Y-%m-%d %H:%M:%S')}\tstars={stars}\traw={raw!r}\t"
            f"name={fish_name!r}\tofficial={official_stars if official_stars is not None else '-'}\t"
            f"exp={exp}\traw_exp={str(raw_exp).replace(chr(10), ' ').replace(chr(9), ' ')!r}\n"
        )
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
        if path.stat().st_size > keep * 160:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            if len(lines) > keep:
                path.write_text("".join(lines[-keep:]), encoding="utf-8")
        return True
    except Exception:
        return False
