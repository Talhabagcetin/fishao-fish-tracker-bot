from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional


@dataclass
class CatchEvent:
    timestamp: str
    stars: int
    source: str = "auto"  # "auto" or "manual"


class SessionTracker:
    """Tracks 1-5 star fish counts and catch history for a single session."""

    def __init__(self, sessions_dir: str = "sessions") -> None:
        self.sessions_dir = Path(sessions_dir)
        self.reset()

    def reset(self) -> None:
        self.started_at: datetime = datetime.now()
        self.counts: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        self.history: list[CatchEvent] = []

    def record_catch(self, stars: int, source: str = "auto") -> None:
        if stars not in self.counts:
            raise ValueError(f"Invalid star count: {stars}")
        self.counts[stars] += 1
        self.history.append(
            CatchEvent(
                timestamp=datetime.now().isoformat(timespec="seconds"),
                stars=stars,
                source=source,
            )
        )

    def adjust_count(self, stars: int, delta: int) -> None:
        if stars not in self.counts:
            raise ValueError(f"Invalid star count: {stars}")
        if delta > 0:
            for _ in range(delta):
                self.record_catch(stars, source="manual")
        elif delta < 0 and self.counts[stars] > 0:
            self.counts[stars] = max(0, self.counts[stars] + delta)
            # Remove the most recent matching event from history if present
            for idx in range(len(self.history) - 1, -1, -1):
                if self.history[idx].stars == stars:
                    self.history.pop(idx)
                    break

    def undo_last(self) -> Optional[CatchEvent]:
        if not self.history:
            return None
        last = self.history.pop()
        if self.counts[last.stars] > 0:
            self.counts[last.stars] -= 1
        return last

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    @property
    def average_stars(self) -> float:
        total = self.total
        if total == 0:
            return 0.0
        weighted = sum(star * count for star, count in self.counts.items())
        return weighted / total

    def elapsed_formatted(self) -> str:
        delta = datetime.now() - self.started_at
        total_seconds = int(delta.total_seconds())
        hours, rem = divmod(total_seconds, 3600)
        minutes, seconds = divmod(rem, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def export_session(self) -> tuple[Path, Path]:
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        stamp = self.started_at.strftime("%Y-%m-%d_%H-%M-%S")
        json_path = self.sessions_dir / f"session_{stamp}.json"
        csv_path = self.sessions_dir / f"session_{stamp}.csv"

        payload = {
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "total": self.total,
            "average_stars": round(self.average_stars, 3),
            "counts": {str(k): v for k, v in self.counts.items()},
            "history": [
                {"timestamp": e.timestamp, "stars": e.stars, "source": e.source}
                for e in self.history
            ],
        }
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["timestamp", "stars", "source"])
            for event in self.history:
                writer.writerow([event.timestamp, event.stars, event.source])

        return json_path, csv_path
