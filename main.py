from __future__ import annotations

import ctypes
import sys
import tkinter as tk

from src.overlay import StarTrackerOverlay


def _enable_windows_dpi_awareness() -> None:
    """Ensure Tkinter coordinates match physical screen pixels used by mss on Windows."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per-monitor DPI aware
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def main() -> None:
    _enable_windows_dpi_awareness()
    try:
        import cv2

        cv2.setNumThreads(1)
    except Exception:
        pass
    root = tk.Tk()
    StarTrackerOverlay(root)
    root.mainloop()


if __name__ == "__main__":
    main()
