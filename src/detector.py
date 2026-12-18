from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import cv2
import numpy as np

from .config import DetectorConfig


@dataclass
class DetectionResult:
    stars: int
    slot_ratios: list[float]
    mask: np.ndarray


class StarDetector:
    """Detects 0-5 lit yellow/gold stars inside a cropped ROI image."""

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._gold_lower = np.array(self.config.hsv_lower, dtype=np.uint8)
        self._gold_upper = np.array(self.config.hsv_upper, dtype=np.uint8)
        self._cream_lower = np.array([10, 5, 195], dtype=np.uint8)
        self._cream_upper = np.array([45, 80, 255], dtype=np.uint8)

    def detect(self, bgr_frame: np.ndarray, build_debug_mask: bool = True) -> DetectionResult:
        if bgr_frame is None or bgr_frame.size == 0:
            empty = np.zeros((1, 1), dtype=np.uint8)
            return DetectionResult(stars=0, slot_ratios=[0.0] * 5, mask=empty)

        hsv = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2HSV)

        # Fast-path reject: check FISHAO's cream popup background FIRST before running
        # gold masking + morphology. Skips ~70% of OpenCV work on non-popup map/water frames!
        if self.config.require_cream_bg:
            cream_mask = cv2.inRange(hsv, self._cream_lower, self._cream_upper)
            cream_ratio = float(np.count_nonzero(cream_mask)) / float(cream_mask.size)
            if cream_ratio < self.config.min_cream_bg_ratio:
                if build_debug_mask:
                    mask = cv2.inRange(hsv, self._gold_lower, self._gold_upper)
                    return DetectionResult(
                        stars=0, slot_ratios=self._compute_slot_ratios(mask), mask=mask
                    )
                return DetectionResult(stars=0, slot_ratios=[0.0] * 5, mask=cream_mask)

        mask = cv2.inRange(hsv, self._gold_lower, self._gold_upper)
        # Light morphological cleanup to remove single-pixel noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)

        slot_ratios = self._compute_slot_ratios(mask)

        if self.config.mode == "contours":
            stars = self._count_contours(mask)
        else:
            stars = self._count_slots(slot_ratios)

        return DetectionResult(stars=stars, slot_ratios=slot_ratios, mask=mask)

    def _compute_slot_ratios(self, mask: np.ndarray) -> list[float]:
        height, width = mask.shape[:2]
        if width < 5 or height < 1:
            return [0.0] * 5

        ratios: list[float] = []
        for idx in range(5):
            x0 = int(round(idx * width / 5))
            x1 = int(round((idx + 1) * width / 5))
            slot = mask[:, x0:x1]
            if slot.size == 0:
                ratios.append(0.0)
            else:
                ratios.append(float(np.count_nonzero(slot)) / float(slot.size))
        return ratios

    def _count_slots(self, slot_ratios: list[float]) -> int:
        # Solid yellow background (e.g. sand/map/UI > 65% yellow) is never a star icon
        if any(ratio > self.config.slot_gold_max for ratio in slot_ratios):
            return 0

        lit = [ratio >= self.config.slot_gold_threshold for ratio in slot_ratios]
        if not any(lit):
            return 0

        if not self.config.require_contiguous_left:
            return sum(lit)

        # In FISHAO, stars always light up contiguously from left (1..N).
        # If there is a gap (e.g. [True, False, True, False, False]) or slot 1 is dark,
        # treat it as background noise rather than a catch popup.
        count = 0
        seen_unlit = False
        for is_lit in lit:
            if is_lit:
                if seen_unlit:
                    return 0
                count += 1
            else:
                seen_unlit = True
        return count

    def _count_contours(self, mask: np.ndarray) -> int:
        total_area = float(mask.shape[0] * mask.shape[1])
        if total_area <= 0:
            return 0
        min_area = total_area * self.config.min_contour_area_ratio
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [c for c in contours if cv2.contourArea(c) >= min_area]
        return min(len(valid), 5)


_GREEN_BTN_LOWER = np.array([35, 100, 100], dtype=np.uint8)
_GREEN_BTN_UPPER = np.array([80, 255, 255], dtype=np.uint8)


def is_fishdex_button_visible(bgr_frame: np.ndarray, min_green_ratio: float = 0.18) -> bool:
    """Confirm the FISHAO catch popup is actually open by checking the green VIEW IN FISHDEX button."""
    if bgr_frame is None or bgr_frame.size == 0:
        return False
    hsv = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2HSV)
    green_mask = cv2.inRange(hsv, _GREEN_BTN_LOWER, _GREEN_BTN_UPPER)
    ratio = float(np.count_nonzero(green_mask)) / float(green_mask.size)
    return ratio >= min_green_ratio


class TrackerState(Enum):
    IDLE = "idle"
    PENDING = "pending"
    RECORDED = "recorded"


class CatchStateMachine:
    """Debounces frame-by-frame star counts so each catch popup is counted exactly once.

    - Handles sequential star pop-in animations (e.g. 1 -> 2 -> 3 -> 4) by waiting
      until the star count remains stable for `settle_seconds` before recording.
    - Also handles ultra-fast manual popup closes: if stars were visible for at least
      `min_presence_seconds` and then disappear before `settle_seconds`, it immediately
      records the peak star count observed instead of dropping the catch.
    """

    def __init__(
        self,
        settle_seconds: float = 0.08,
        reset_seconds: float = 0.08,
        min_presence_seconds: float = 0.025,
    ) -> None:
        self.settle_seconds = settle_seconds
        self.reset_seconds = reset_seconds
        self.min_presence_seconds = min_presence_seconds
        self.state = TrackerState.IDLE
        self._candidate_stars: int = 0
        self._peak_stars: int = 0
        self._first_seen_at: Optional[float] = None
        self._stable_since: Optional[float] = None
        self._zero_since: Optional[float] = None
        # True if the last confirmation came from the settle path (stars still visible),
        # False if it came from the fast-close path (popup vanished before settling).
        self.last_confirm_settled: bool = False

    def reset(self) -> None:
        self.state = TrackerState.IDLE
        self._candidate_stars = 0
        self._peak_stars = 0
        self._first_seen_at = None
        self._stable_since = None
        self._zero_since = None

    def ignore_current_popup(self) -> None:
        """Start in RECORDED state so an already-open calibration popup is not counted."""
        self.state = TrackerState.RECORDED
        self._candidate_stars = 0
        self._peak_stars = 0
        self._first_seen_at = None
        self._stable_since = None
        self._zero_since = None

    def update(self, stars: int, now: Optional[float] = None) -> Optional[int]:
        """Feed the latest detected star count (0..5).

        Returns the star count (1..5) on the exact frame a catch is confirmed,
        otherwise returns None.
        """
        ts = time.monotonic() if now is None else now
        stars = max(0, min(5, int(stars)))

        if self.state == TrackerState.IDLE:
            if stars > 0:
                self.state = TrackerState.PENDING
                self._candidate_stars = stars
                self._peak_stars = stars
                self._first_seen_at = ts
                self._stable_since = ts
                self._zero_since = None
            return None

        if self.state == TrackerState.PENDING:
            if stars == 0:
                confirmed: Optional[int] = None
                if (
                    self._first_seen_at is not None
                    and self._peak_stars > 0
                    and (ts - self._first_seen_at) >= self.min_presence_seconds
                ):
                    confirmed = self._peak_stars
                self.reset()
                if confirmed is not None:
                    self.last_confirm_settled = False
                return confirmed

            if stars > self._peak_stars:
                self._peak_stars = stars

            if stars != self._candidate_stars:
                self._candidate_stars = stars
                self._stable_since = ts
                return None

            if self._stable_since is not None and (ts - self._stable_since) >= self.settle_seconds:
                confirmed = self._peak_stars
                self.state = TrackerState.RECORDED
                self._zero_since = None
                self.last_confirm_settled = True
                return confirmed
            return None

        # TrackerState.RECORDED: wait until popup disappears continuously for reset_seconds
        if stars == 0:
            if self._zero_since is None:
                self._zero_since = ts
            elif (ts - self._zero_since) >= self.reset_seconds:
                self.reset()
        else:
            self._zero_since = None
        return None
