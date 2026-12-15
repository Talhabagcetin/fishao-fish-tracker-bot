from __future__ import annotations

import csv
import difflib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional


@dataclass
class CatchEvent:
    event_id: int
    timestamp: str
    stars: int
    source: str = "auto"  # "auto" or "manual"
    fish_name: str = ""
    exp: int = 0


class SessionTracker:
    """Tracks 1-5 star fish counts, fish names, EXP, and catch history for a single session."""

    def __init__(self, sessions_dir: str = "sessions") -> None:
        self.sessions_dir = Path(sessions_dir)
        self._next_id = 1
        self.reset()

    def reset(self) -> None:
        self.started_at: datetime = datetime.now()
        self.counts: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        self.history: list[CatchEvent] = []

    def record_catch(
        self,
        stars: int,
        source: str = "auto",
        fish_name: str = "",
        exp: int = 0,
    ) -> CatchEvent:
        if stars not in self.counts:
            raise ValueError(f"Invalid star count: {stars}")
        canonical_name = self._normalize_fish_name(fish_name) if fish_name else ""
        self.counts[stars] += 1
        event = CatchEvent(
            event_id=self._next_id,
            timestamp=datetime.now().isoformat(timespec="seconds"),
            stars=stars,
            source=source,
            fish_name=canonical_name,
            exp=max(0, int(exp)),
        )
        self._next_id += 1
        self.history.append(event)
        return event

    def update_event_ocr(self, event_id: int, fish_name: str, exp: int) -> bool:
        """Attach asynchronously read fish name and EXP to a recorded catch event."""
        canonical_name = self._normalize_fish_name(fish_name) if fish_name else ""
        for event in reversed(self.history):
            if event.event_id == event_id:
                if canonical_name:
                    event.fish_name = canonical_name
                if exp > 0:
                    event.exp = int(exp)
                return True
        return False

    def _normalize_fish_name(self, name: str) -> str:
        """Merge minor 1-2 char OCR typos with an already seen fish name in this session."""
        cleaned = name.strip()
        if not cleaned:
            return ""
        existing = {e.fish_name for e in self.history if e.fish_name}
        best_match = ""
        best_ratio = 0.0
        for candidate in existing:
            ratio = difflib.SequenceMatcher(None, cleaned.lower(), candidate.lower()).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_match = candidate
        if best_ratio >= 0.86 and best_match:
            # Keep whichever spelling is longer (less likely to have a dropped letter)
            if len(cleaned) > len(best_match):
                for e in self.history:
                    if e.fish_name == best_match:
                        e.fish_name = cleaned
                return cleaned
            return best_match
        return cleaned

    def adjust_count(self, stars: int, delta: int) -> None:
        if stars not in self.counts:
            raise ValueError(f"Invalid star count: {stars}")
        if delta > 0:
            for _ in range(delta):
                self.record_catch(stars, source="manual")
        elif delta < 0 and self.counts[stars] > 0:
            self.counts[stars] = max(0, self.counts[stars] + delta)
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
    def total_exp(self) -> int:
        return sum(e.exp for e in self.history)

    @property
    def exp_per_hour(self) -> float:
        elapsed_s = (datetime.now() - self.started_at).total_seconds()
        if elapsed_s < 5.0 or self.total_exp == 0:
            return 0.0
        return self.total_exp / (elapsed_s / 3600.0)

    @property
    def average_stars(self) -> float:
        total = self.total
        if total == 0:
            return 0.0
        weighted = sum(star * count for star, count in self.counts.items())
        return weighted / total

    @property
    def last_event(self) -> Optional[CatchEvent]:
        return self.history[-1] if self.history else None

    def fish_summary(self) -> list[tuple[str, int, int]]:
        """Return [(fish_name, count, total_exp), ...] sorted by count desc, then name."""
        agg: dict[str, list[int]] = {}
        for event in self.history:
            name = event.fish_name.strip()
            if not name:
                continue
            if name not in agg:
                agg[name] = [0, 0]
            agg[name][0] += 1
            agg[name][1] += event.exp
        items = [(name, vals[0], vals[1]) for name, vals in agg.items()]
        items.sort(key=lambda item: (-item[1], item[0].lower()))
        return items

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
            "total_exp": self.total_exp,
            "average_stars": round(self.average_stars, 3),
            "counts": {str(k): v for k, v in self.counts.items()},
            "fish_summary": [
                {"fish_name": name, "count": cnt, "exp": exp}
                for name, cnt, exp in self.fish_summary()
            ],
            "history": [
                {
                    "timestamp": e.timestamp,
                    "stars": e.stars,
                    "fish_name": e.fish_name,
                    "exp": e.exp,
                    "source": e.source,
                }
                for e in self.history
            ],
        }
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["timestamp", "stars", "fish_name", "exp", "source"])
            for event in self.history:
                writer.writerow([event.timestamp, event.stars, event.fish_name, event.exp, event.source])

        return json_path, csv_path
