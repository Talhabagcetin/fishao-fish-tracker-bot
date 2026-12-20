"""Locate the FISHAO game window (read-only Win32 queries) and pure helpers for ROI shifting.

Only ctypes window *queries* are used (FindWindow/EnumWindows/GetClientRect/ClientToScreen/
IsIconic/IsWindow). Nothing is ever sent to the game window.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Optional

from .config import ROI

GAME_TITLE = "FISHAO - Reborn"
GAME_TITLE_PREFIX = "FISHAO -"
TRACKER_TITLE = "FISHAO Star Tracker"
SIZE_TOLERANCE_PX = 2


def is_game_title(title: str) -> bool:
    """Game window titles start with "FISHAO -"; our own window (any version suffix) never counts."""
    return title.startswith(GAME_TITLE_PREFIX) and TRACKER_TITLE not in title

STATUS_OK = "ok"
STATUS_MOVED = "moved"
STATUS_RESIZED = "resized"
STATUS_MINIMIZED = "minimized"
STATUS_NOT_FOUND = "not_found"

Rect = tuple[int, int, int, int]  # left, top, width, height (screen pixels)


# ---------------------------------------------------------------- pure helpers

def to_relative(roi: ROI, origin: Rect) -> ROI:
    """Absolute screen ROI -> ROI relative to the window client origin."""
    return ROI(roi.left - origin[0], roi.top - origin[1], roi.width, roi.height)


def to_absolute(rel: ROI, origin: Rect) -> ROI:
    """Window-relative ROI -> absolute screen ROI for the given window origin."""
    return ROI(rel.left + origin[0], rel.top + origin[1], rel.width, rel.height)


def shift_roi(roi: Optional[ROI], dx: int, dy: int) -> Optional[ROI]:
    if roi is None:
        return None
    if dx == 0 and dy == 0:
        return roi
    return ROI(roi.left + dx, roi.top + dy, roi.width, roi.height)


def same_size(a: Rect, b: Rect) -> bool:
    return abs(a[2] - b[2]) <= SIZE_TOLERANCE_PX and abs(a[3] - b[3]) <= SIZE_TOLERANCE_PX


def decide_status(
    anchor: Optional[Rect],
    current: Optional[Rect],
    minimized: bool = False,
) -> tuple[str, int, int]:
    """Return (status, dx, dy). `current` None means the window was not found.

    dx/dy is the shift to apply to anchor-time ROIs (0,0 unless status is "moved"/"ok").
    With no anchor we cannot tell anything, so a found window is simply "ok" with no shift.
    """
    if minimized:
        return STATUS_MINIMIZED, 0, 0
    if current is None:
        return STATUS_NOT_FOUND, 0, 0
    if current[2] <= 0 or current[3] <= 0:
        return STATUS_MINIMIZED, 0, 0
    if anchor is None:
        return STATUS_OK, 0, 0
    if not same_size(anchor, current):
        return STATUS_RESIZED, 0, 0
    dx, dy = current[0] - anchor[0], current[1] - anchor[1]
    return (STATUS_MOVED if (dx or dy) else STATUS_OK), dx, dy


def rect_to_roi(rect: Optional[Rect]) -> Optional[ROI]:
    return ROI(*rect) if rect is not None else None


def anchor_to_rect(anchor: Optional[ROI]) -> Optional[Rect]:
    if anchor is None:
        return None
    return (anchor.left, anchor.top, anchor.width, anchor.height)


def migrate_anchors(config, rect: Optional[Rect]) -> bool:
    """Old configs: ROIs but no anchors. Adopt the current game rect for each existing group.

    Returns True if anything changed. Does nothing when the game was not found.
    """
    if rect is None:
        return False
    changed = False
    if (config.roi is not None or config.popup_roi is not None) and config.popup_anchor is None:
        config.popup_anchor = ROI(*rect)
        changed = True
    if config.energy_roi is not None and config.energy_anchor is None:
        config.energy_anchor = ROI(*rect)
        changed = True
    return changed


def set_group_anchor(config, group: str, rect: Optional[Rect]) -> None:
    """A group was just (re)selected at the current game rect. Only that group's anchor changes.

    rect None (game not found) -> anchor None: the group is then used at its absolute position.
    """
    if group == "popup":
        config.popup_anchor = rect_to_roi(rect)
    elif group == "energy":
        config.energy_anchor = rect_to_roi(rect)
    else:
        raise ValueError(group)


# ---------------------------------------------------------------- Win32 lookups

def _user32():
    import ctypes

    return ctypes.windll.user32


def _window_title(hwnd) -> str:
    import ctypes

    u = _user32()
    n = u.GetWindowTextLengthW(hwnd)
    if n <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(n + 1)
    u.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def find_game_window() -> Optional[int]:
    """Handle of the visible top-level FISHAO game window, or None."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    u = _user32()
    u.FindWindowW.restype = wintypes.HWND
    u.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    u.IsWindowVisible.argtypes = [wintypes.HWND]
    u.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    u.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]

    hwnd = u.FindWindowW(None, GAME_TITLE)
    if hwnd and u.IsWindowVisible(hwnd):
        return int(hwnd)

    found: list[int] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _cb(h, _lp):
        try:
            if u.IsWindowVisible(h):
                title = _window_title(h)
                if is_game_title(title):
                    found.append(int(h))
                    return False
        except Exception:
            pass
        return True

    u.EnumWindows(_cb, 0)
    return found[0] if found else None


@dataclass
class WindowInfo:
    rect: Optional[Rect]  # client rect in screen px; None when gone
    minimized: bool
    gone: bool


def get_client_rect(hwnd: Optional[int]) -> WindowInfo:
    """Client-area rect (screen pixels) plus minimized/gone flags."""
    if sys.platform != "win32" or not hwnd:
        return WindowInfo(None, False, True)
    import ctypes
    from ctypes import wintypes

    u = _user32()
    u.IsWindow.argtypes = [wintypes.HWND]
    u.IsIconic.argtypes = [wintypes.HWND]
    u.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    u.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    if not u.IsWindow(hwnd):
        return WindowInfo(None, False, True)
    if u.IsIconic(hwnd):
        return WindowInfo(None, True, False)
    rc = wintypes.RECT()
    if not u.GetClientRect(hwnd, ctypes.byref(rc)):
        return WindowInfo(None, False, True)
    pt = wintypes.POINT(0, 0)
    if not u.ClientToScreen(hwnd, ctypes.byref(pt)):
        return WindowInfo(None, False, True)
    return WindowInfo((int(pt.x), int(pt.y), int(rc.right - rc.left), int(rc.bottom - rc.top)), False, False)


class GameWindowTracker:
    """Stateful convenience wrapper: re-finds the window when its handle goes stale."""

    def __init__(self) -> None:
        self._hwnd: Optional[int] = None

    def poll(self) -> tuple[Optional[Rect], bool]:
        """Return (rect_or_None, minimized). rect None + minimized False == not found."""
        if self._hwnd is None:
            self._hwnd = find_game_window()
        if self._hwnd is None:
            return None, False
        info = get_client_rect(self._hwnd)
        if info.gone:
            self._hwnd = find_game_window()
            if self._hwnd is None:
                return None, False
            info = get_client_rect(self._hwnd)
            if info.gone:
                self._hwnd = None
                return None, False
        if info.minimized:
            return None, True
        return info.rect, False
