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


class BaitEnergyTracker:
    """Tracks energy spent from a bait stack counter (-1 bait = +1 energy used).

    Anti-overcount & anti-glitch rules tailored to FISHAO mechanics:
    - Real casts drop bait by 1 (or 2 if one poll was briefly occluded), confirmed by
      `confirm_reads` consecutive identical reads.
    - Tiny upward flickers (+1..+4, e.g. OCR reading 83 as 84 then back to 83) are ignored
      because FISHAO bait packs are always bought in >=5 packs; prevents fake +1 energy!
    - Mid-size drops (-2..-9, e.g. OCR reading 88 as 83) are ignored as glitches, unless the same
      reading stays stable for `sustained_drop_reads` reads: then a cast was really missed (icon
      covered/unreadable), so the baseline resyncs and exactly +1 energy is added (never more).
    - A 1-drop rejected by the cast cooldown is not lost: the baseline stays put, so the next
      confirmed read after the cooldown counts it.
    - Real bait purchases (increase >= 5) or stack switches (drop >= 10) require 3 stable reads
      to update the baseline with +0 energy.
    """

    def __init__(
        self,
        confirm_reads: int = 2,
        max_cast_drop: int = 1,
        min_buy_increase: int = 5,
        min_switch_drop: int = 10,
        switch_confirm_reads: int = 3,
        min_cast_interval_s: float = 1.2,
        sustained_drop_reads: int = 6,
    ) -> None:
        self.confirm_reads = max(1, confirm_reads)
        self.max_cast_drop = max(1, max_cast_drop)
        self.min_buy_increase = max(2, min_buy_increase)
        self.min_switch_drop = max(max_cast_drop + 1, min_switch_drop)
        self.switch_confirm_reads = max(self.confirm_reads, switch_confirm_reads)
        self.min_cast_interval_s = max(0.0, min_cast_interval_s)
        self.sustained_drop_reads = max(self.switch_confirm_reads, sustained_drop_reads)
        self.reset()

    def reset(self) -> None:
        self.current_bait: Optional[int] = None
        self.energy_used: int = 0
        self._pending_val: Optional[int] = None
        self._pending_count: int = 0
        self._last_cast_ts: float = 0.0

    def reset_baseline(self) -> None:
        """Reset only the bait baseline (e.g. when re-selecting ROI) while keeping energy_used."""
        self.current_bait = None
        self._pending_val = None
        self._pending_count = 0

    def update(self, reading: Optional[int], now: Optional[float] = None) -> int:
        """Feed latest OCR bait count. Returns newly added energy delta (0 or 1)."""
        if reading is None or reading < 0:
            self._pending_val = None
            self._pending_count = 0
            return 0

        if reading == self._pending_val:
            self._pending_count += 1
        else:
            self._pending_val = reading
            self._pending_count = 1

        if self._pending_count < self.confirm_reads:
            return 0

        # Establish initial baseline
        if self.current_bait is None:
            self.current_bait = reading
            return 0

        if reading == self.current_bait:
            return 0

        ts = time.monotonic() if now is None else now

        # Case 1: Bait decreased
        if reading < self.current_bait:
            drop = self.current_bait - reading
            if drop <= self.max_cast_drop:
                if (ts - self._last_cast_ts) < self.min_cast_interval_s:
                    return 0
                self.energy_used += drop
                self.current_bait = reading
                self._last_cast_ts = ts
                return drop
            if drop >= self.min_switch_drop and self._pending_count >= self.switch_confirm_reads:
                # Switched to a smaller bait stack -> update baseline without adding energy
                self.current_bait = reading
                return 0
            if drop < self.min_switch_drop and self._pending_count >= self.sustained_drop_reads:
                # Stable 2..9 drop: a cast was missed -> resync, strictly +1 energy
                self.energy_used += 1
                self.current_bait = reading
                self._last_cast_ts = ts
                return 1
            # Short-lived drops of 2..9 (e.g. 88 -> 83 OCR misread) are ignored
            return 0

        # Case 2: Bait increased
        increase = reading - self.current_bait
        if increase >= self.min_buy_increase and self._pending_count >= self.switch_confirm_reads:
            # Real bait pack purchase or switch to a larger stack -> update baseline (+0 energy)
            self.current_bait = reading
        # Tiny increases (+1..+4 like 83 -> 84) are OCR glitches -> ignore so returning to 83 won't add +1!
        return 0


class SessionTracker:
    """Tracks 1-5 star fish counts, fish names, EXP, and catch history for a single session."""

    def __init__(self, sessions_dir: str = "sessions") -> None:
        p = Path(sessions_dir)
        self.sessions_dir = p if p.is_absolute() else (app_runtime_dir() / p)
        self._next_id = 1
        self.bait_tracker = BaitEnergyTracker()
        self.reset()

    def reset(self) -> None:
        self.started_at: datetime = datetime.now()
        self.counts: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        self.history: list[CatchEvent] = []
        self.bait_tracker.reset()

    @property
    def energy_used(self) -> int:
        return self.bait_tracker.energy_used

    @property
    def current_bait(self) -> Optional[int]:
        return self.bait_tracker.current_bait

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
