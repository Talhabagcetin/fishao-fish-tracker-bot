from __future__ import annotations

import csv
import difflib
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from .paths import app_runtime_dir


@dataclass
class CatchEvent:
    event_id: int
    timestamp: str
    stars: int
    source: str = "auto"  # "auto" or "manual"
    fish_name: str = ""
    exp: int = 0
    is_shiny: bool = False


class EnergyTracker:
    """Counts spent energy from the game's energy counter (each cast costs 1 energy).

    - A confirmed DROP of 1..`max_cast_drop` (9) adds that many to `energy_used`. A 1-drop needs
      `confirm_reads` identical reads (and respects the cast cooldown); a 2..9 drop must stay stable for
      `sustained_drop_reads` reads, so a one-off misread (e.g. 88 -> 83) never creates fake casts.
    - A bigger drop (>= `max_cast_drop` + 1) only re-baselines after `rebaseline_reads` stable reads.
    - An INCREASE (drink / refill / regeneration) never touches `energy_used`; after `rebaseline_reads`
      stable reads the baseline simply moves up so later decreases are counted from the new value.
    - Unreadable frames (None) are ignored and break the confirmation streak.
    """

    def __init__(
        self,
        confirm_reads: int = 2,
        max_cast_drop: int = 9,
        rebaseline_reads: int = 3,
        min_cast_interval_s: float = 1.2,
        sustained_drop_reads: int = 4,
    ) -> None:
        self.confirm_reads = max(1, confirm_reads)
        self.max_cast_drop = max(1, max_cast_drop)
        self.rebaseline_reads = max(self.confirm_reads, rebaseline_reads)
        self.min_cast_interval_s = max(0.0, min_cast_interval_s)
        self.sustained_drop_reads = max(self.rebaseline_reads, sustained_drop_reads)
        self.reset()

    def reset(self) -> None:
        self.current_energy: Optional[int] = None
        self.energy_used: int = 0
        self._pending_val: Optional[int] = None
        self._pending_count: int = 0
        self._last_cast_ts: float = 0.0

    def reset_baseline(self) -> None:
        """Forget the energy baseline (e.g. when re-selecting the ROI) while keeping energy_used."""
        self.current_energy = None
        self._pending_val = None
        self._pending_count = 0

    def update(self, reading: Optional[int], now: Optional[float] = None, counting: bool = True) -> int:
        """Feed the latest OCR energy value. Returns the newly counted energy spent (0 if none).

        `counting=False` (paused / not started) only follows the value: any confirmed change just moves
        the baseline, so energy spent while paused is never added to `energy_used`.
        """
        if reading is None or reading < 0:
            self._pending_val = None
            self._pending_count = 0
            return 0

        if reading == self._pending_val:
            self._pending_count += 1
        else:
            self._pending_val = reading
            self._pending_count = 1

        if self.current_energy is None:
            # first value after (re)selecting the area: show it right away (1 read); it is only a baseline,
            # later changes still need the normal confirmation before they are counted
            self.current_energy = reading
            return 0
        if self._pending_count < self.confirm_reads:
            return 0
        if reading == self.current_energy:
            return 0
        if not counting:
            self.current_energy = reading
            return 0

        ts = time.monotonic() if now is None else now

        if reading < self.current_energy:
            drop = self.current_energy - reading
            if drop == 1:
                if (ts - self._last_cast_ts) < self.min_cast_interval_s:
                    return 0  # baseline stays; counted on a later confirmed read after the cooldown
                self.energy_used += 1
                self.current_energy = reading
                self._last_cast_ts = ts
                return 1
            if drop <= self.max_cast_drop:
                if self._pending_count >= self.sustained_drop_reads:
                    self.energy_used += drop
                    self.current_energy = reading
                    self._last_cast_ts = ts
                    return drop
                return 0
            if self._pending_count >= self.rebaseline_reads:
                self.current_energy = reading  # big jump (e.g. other account/screen): no casts counted
            return 0

        # Energy increased (drink / refill / regen): never counted, just follow the new value
        if self._pending_count >= self.rebaseline_reads:
            self.current_energy = reading
        return 0


class SessionTracker:
    """Tracks 1-5 star fish counts, fish names, EXP, and catch history for a single session."""

    def __init__(self, sessions_dir: str = "sessions") -> None:
        p = Path(sessions_dir)
        self.sessions_dir = p if p.is_absolute() else (app_runtime_dir() / p)
        self._next_id = 1
        self.energy_tracker = EnergyTracker()
        self.reset()

    def reset(self) -> None:
        self.started_at: datetime = datetime.now()
        self.counts: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        self.history: list[CatchEvent] = []
        self.energy_tracker.reset()

    @property
    def energy_used(self) -> int:
        return self.energy_tracker.energy_used

    @property
    def current_energy(self) -> Optional[int]:
        return self.energy_tracker.current_energy

    def record_catch(
        self,
        stars: int,
        source: str = "auto",
        fish_name: str = "",
        exp: int = 0,
        is_shiny: bool = False,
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
            is_shiny=bool(is_shiny),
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
        """Merge minor 1-2 char OCR typos of NON-FishDex names with an already seen session name.

        Official FishDex names are never merged or rewritten: similar species such as
        'Green Arowana' / 'Green Red Arowana' are genuinely different fish.
        """
        cleaned = name.strip()
        if not cleaned:
            return ""
        try:
            from .ocr_reader import _FISHDEX_BY_LOWER, is_fishdex_name

            if is_fishdex_name(cleaned):
                return _FISHDEX_BY_LOWER[cleaned.lower()]
            known = lambda n: is_fishdex_name(n)  # noqa: E731
        except Exception:
            known = lambda n: False  # noqa: E731
        existing = {e.fish_name for e in self.history if e.fish_name}
        best_match = ""
        best_ratio = 0.0
        for candidate in existing:
            ratio = difflib.SequenceMatcher(None, cleaned.lower(), candidate.lower()).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_match = candidate
        if best_ratio >= 0.86 and best_match:
            # Keep whichever spelling is longer (less likely to have a dropped letter),
            # but never rewrite history away from an official FishDex name.
            if len(cleaned) > len(best_match) and not known(best_match):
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
    def exp_per_cast(self) -> float:
        """Average EXP per cast (uses max(energy_used, total) so empty casts always count)."""
        casts = max(self.energy_used, self.total)
        if casts <= 0 or self.total_exp == 0:
            return 0.0
        return self.total_exp / casts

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

    def fish_summary(self) -> list[tuple[str, int, int, int, bool]]:
        """Return [(fish_name, stars, count, total_exp, is_shiny), ...] sorted by stars desc, shiny first, count desc, name."""
        agg: dict[tuple[str, int, bool], list[int]] = {}
        for event in self.history:
            name = event.fish_name.strip()
            if not name:
                continue
            key = (name, event.stars, event.is_shiny)
            if key not in agg:
                agg[key] = [0, 0]
            agg[key][0] += 1
            agg[key][1] += event.exp
        items = [
            (name, stars, vals[0], vals[1], is_shiny)
            for (name, stars, is_shiny), vals in agg.items()
        ]
        items.sort(key=lambda item: (-item[1], not item[4], -item[2], item[0].lower()))
        return items

    def elapsed_formatted(self) -> str:
        delta = datetime.now() - self.started_at
        total_seconds = int(delta.total_seconds())
        hours, rem = divmod(total_seconds, 3600)
        minutes, seconds = divmod(rem, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def compute_value_totals(self, price_service) -> tuple[int, int, int]:
        """Return (total_current_fb, total_min_fb, total_max_fb) across all caught fish (Shiny = 3x)."""
        total_cur = 0
        total_min = 0
        total_max = 0
        if price_service is None:
            return 0, 0, 0
        for event in self.history:
            if not event.fish_name:
                continue
            info = price_service.get_price(event.fish_name)
            if info is not None:
                mult = 3 if event.is_shiny else 1
                total_cur += info.current * mult
                total_min += info.price_min * mult
                total_max += info.price_max * mult
        return total_cur, total_min, total_max

    def export_session(self, price_service=None) -> tuple[Path, Path]:
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        stamp = self.started_at.strftime("%Y-%m-%d_%H-%M-%S")
        json_path = self.sessions_dir / f"session_{stamp}.json"
        csv_path = self.sessions_dir / f"session_{stamp}.csv"

        val_cur, val_min, val_max = self.compute_value_totals(price_service)

        payload = {
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "total": self.total,
            "total_exp": self.total_exp,
            "energy_used": self.energy_used,
            "value_current_fb": val_cur,
            "value_min_fb": val_min,
            "value_max_fb": val_max,
            "average_stars": round(self.average_stars, 3),
            "counts": {str(k): v for k, v in self.counts.items()},
            "fish_summary": [
                {
                    "fish_name": name,
                    "stars": stars,
                    "is_shiny": is_shiny,
                    "count": cnt,
                    "exp": exp,
                }
                for name, stars, cnt, exp, is_shiny in self.fish_summary()
            ],
            "history": [
                {
                    "timestamp": e.timestamp,
                    "stars": e.stars,
                    "fish_name": e.fish_name,
                    "is_shiny": e.is_shiny,
                    "exp": e.exp,
                    "source": e.source,
                }
                for e in self.history
            ],
        }
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["timestamp", "stars", "fish_name", "is_shiny", "exp", "source"])
            for event in self.history:
                writer.writerow(
                    [
                        event.timestamp,
                        event.stars,
                        event.fish_name,
                        event.is_shiny,
                        event.exp,
                        event.source,
                    ]
                )

        return json_path, csv_path
