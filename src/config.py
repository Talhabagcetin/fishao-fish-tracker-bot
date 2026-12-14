from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

DEFAULT_CONFIG_PATH = Path("config.json")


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


@dataclass
class DetectorConfig:
    # Mode: "slots" (divides ROI into 5 equal columns) or "contours"
    mode: str = "slots"
    # HSV color bounds for FISHAO yellow/gold stars (OpenCV H: 0-179, S: 0-255, V: 0-255)
    hsv_lower: list[int] = field(default_factory=lambda: [14, 110, 140])
    hsv_upper: list[int] = field(default_factory=lambda: [42, 255, 255])
    # For "slots" mode: minimum ratio of gold pixels in a slot to count as a lit star (0.0 - 1.0)
    slot_gold_threshold: float = 0.12
    # Require lit stars to be contiguous from left (slot 1..N) to reduce false positives
    require_contiguous_left: bool = True
    # For "contours" mode: min area as fraction of total ROI area
    min_contour_area_ratio: float = 0.015
    # State machine timings (seconds)
    settle_seconds: float = 0.08
    min_presence_seconds: float = 0.025
    reset_seconds: float = 0.08
    # Background capture loop interval (ms) — 8ms ≈ 125 checks/sec
    poll_interval_ms: int = 8


@dataclass
class AppConfig:
    roi: Optional[ROI] = None
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    overlay_alpha: float = 0.92
    overlay_x: int = 40
    overlay_y: int = 40
    sessions_dir: str = "sessions"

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

        det_data = raw.get("detector")
        detector = DetectorConfig(**det_data) if isinstance(det_data, dict) else DetectorConfig()

        return cls(
            roi=roi,
            detector=detector,
            overlay_alpha=float(raw.get("overlay_alpha", 0.92)),
            overlay_x=int(raw.get("overlay_x", 40)),
            overlay_y=int(raw.get("overlay_y", 40)),
            sessions_dir=str(raw.get("sessions_dir", "sessions")),
        )
