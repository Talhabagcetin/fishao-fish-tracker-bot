from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from .paths import app_runtime_dir

DEFAULT_CONFIG_PATH = app_runtime_dir() / "config.json"


@dataclass
class ROI:
    left: int
    top: int
    width: int
    height: int

    def as_mss_monitor(self) -> dict[str, int]:
        return {
            "left": int(self.left),
            "top": int(self.top),
            "width": int(self.width),
            "height": int(self.height),
        }

    def sub_roi(self, x0: float, y0: float, x1: float, y1: float) -> "ROI":
        """Create a child ROI using normalized (0.0-1.0) coordinates inside this ROI."""
        left = self.left + int(round(self.width * x0))
        top = self.top + int(round(self.height * y0))
        right = self.left + int(round(self.width * x1))
        bottom = self.top + int(round(self.height * y1))
        return ROI(
            left=left,
            top=top,
            width=max(1, right - left),
            height=max(1, bottom - top),
        )


@dataclass
class DetectorConfig:
    # Mode: "slots" (divides ROI into 5 equal columns) or "contours"
    mode: str = "slots"
    # HSV color bounds for FISHAO yellow/gold stars (OpenCV H: 0-179, S: 0-255, V: 0-255)
    hsv_lower: list[int] = field(default_factory=lambda: [14, 110, 140])
    hsv_upper: list[int] = field(default_factory=lambda: [42, 255, 255])
    # For "slots" mode: minimum/maximum ratio of gold pixels in a slot to count as a lit star
    slot_gold_threshold: float = 0.12
    slot_gold_max: float = 0.65
    # Require FISHAO's light cream popup background behind stars to prevent map false positives
    require_cream_bg: bool = True
    min_cream_bg_ratio: float = 0.25
    # Require lit stars to be contiguous from left (slot 1..N) to reduce false positives
    require_contiguous_left: bool = True
    # For "contours" mode: min area as fraction of total ROI area
    min_contour_area_ratio: float = 0.015
    # State machine timings (seconds)
    settle_seconds: float = 0.08
    min_presence_seconds: float = 0.025
    reset_seconds: float = 0.08
    # Background capture loop interval (ms) — 16ms ≈ 60 FPS (matches monitor refresh, ~1% CPU)
    poll_interval_ms: int = 16


@dataclass
class AppConfig:
    roi: Optional[ROI] = None
    popup_roi: Optional[ROI] = None
    energy_roi: Optional[ROI] = None
    # Game client rect (screen px) when each area group was selected.
    # popup group = popup_roi (+ derived star/name/exp/guard) and legacy star-only roi
    popup_anchor: Optional[ROI] = None
    energy_anchor: Optional[ROI] = None
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    language: str = "tr"
    selected_rod_id: int = 1
    selected_bait_id: int = 1
    selected_energy_id: str = "free"
    overlay_alpha: float = 0.92
    overlay_x: int = 40
    overlay_y: int = 40
    sessions_dir: str = "sessions"

    def set_popup_roi(self, popup: ROI) -> None:
        """Set full FISHAO catch popup ROI and auto-derive the 5-star sub-region."""
        self.popup_roi = popup
        self.roi = popup.sub_roi(0.67, 0.68, 0.98, 0.79)

    def get_name_roi(self) -> Optional[ROI]:
        if self.popup_roi is None:
            return None
        return self.popup_roi.sub_roi(0.08, 0.00, 0.92, 0.12)

    def get_exp_roi(self) -> Optional[ROI]:
        if self.popup_roi is None:
            return None
        return self.popup_roi.sub_roi(0.65, 0.80, 0.99, 0.99)

    def get_popup_guard_roi(self) -> Optional[ROI]:
        """Green 'VIEW IN FISHDEX' button region used to confirm the catch popup is actually open."""
        if self.popup_roi is None:
            return None
        return self.popup_roi.sub_roi(0.38, 0.84, 0.66, 0.96)

    def save(self, path: Path = DEFAULT_CONFIG_PATH) -> None:
        data = asdict(self)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = DEFAULT_CONFIG_PATH) -> "AppConfig":
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()

        roi_data = raw.get("roi")
        roi = ROI(**roi_data) if isinstance(roi_data, dict) else None

        popup_data = raw.get("popup_roi")
        popup_roi = ROI(**popup_data) if isinstance(popup_data, dict) else None

        # Old configs stored the bait counter area as "bait_roi"; the tracker reads energy now, so it is ignored.
        energy_data = raw.get("energy_roi")
        energy_roi = ROI(**energy_data) if isinstance(energy_data, dict) else None

        def _anchor(key: str) -> Optional[ROI]:
            data = raw.get(key)
            if not isinstance(data, dict):
                # legacy single "game_anchor" applies to both groups
                data = raw.get("game_anchor")
            return ROI(**data) if isinstance(data, dict) else None

        popup_anchor = _anchor("popup_anchor") if (roi or popup_roi) else None
        energy_anchor = _anchor("energy_anchor") if energy_roi else None

        det_data = raw.get("detector")
        if isinstance(det_data, dict):
            valid_fields = DetectorConfig.__dataclass_fields__.keys()
            filtered = {k: v for k, v in det_data.items() if k in valid_fields}
            detector = DetectorConfig(**filtered)
        else:
            detector = DetectorConfig()

        return cls(
            roi=roi,
            popup_roi=popup_roi,
            energy_roi=energy_roi,
            popup_anchor=popup_anchor,
            energy_anchor=energy_anchor,
            detector=detector,
            language=str(raw.get("language", "tr")),
            selected_rod_id=int(raw.get("selected_rod_id", 1)),
            selected_bait_id=int(raw.get("selected_bait_id", 1)),
            selected_energy_id=str(raw.get("selected_energy_id", "free")),
            overlay_alpha=float(raw.get("overlay_alpha", 0.92)),
            overlay_x=int(raw.get("overlay_x", 40)),
            overlay_y=int(raw.get("overlay_y", 40)),
            sessions_dir=str(raw.get("sessions_dir", "sessions")),
        )
