from __future__ import annotations

import mss
import numpy as np

from .config import ROI


class ScreenCapturer:
    """Purely passive OS-level screen region reader using mss.

    Never interacts with any game window, process, memory, or input device.
    """

    def __init__(self) -> None:
        self._sct = mss.mss()

    def grab_bgr(self, roi: ROI) -> np.ndarray:
        """Capture the given ROI and return an OpenCV-compatible BGR numpy array."""
        raw = self._sct.grab(roi.as_mss_monitor())
        # mss returns BGRA; drop alpha channel
        frame = np.asarray(raw, dtype=np.uint8)
        return frame[:, :, :3].copy()

    def close(self) -> None:
        self._sct.close()
