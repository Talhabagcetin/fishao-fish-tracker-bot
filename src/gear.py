from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .paths import bundle_data_dir

_GEAR_PATH = bundle_data_dir() / "gear_catalog.json"


@dataclass
class GearItem:
    item_id: str | int
    name: str
    name_tr: str
    price_fb: int
    uses: int
    cost_per_cast: float

    def display_name(self, lang: str) -> str:
        label = self.name_tr if lang == "tr" and self.name_tr else self.name
        if self.cost_per_cast > 0:
            return f"{label} ({self.cost_per_cast:.2f} FB)"
        return f"{label} (0 FB)"


@dataclass
class CostBreakdown:
    rod_cost: float
    bait_cost: float
    energy_cost: float

    @property
    def per_cast(self) -> float:
        return self.rod_cost + self.bait_cost + self.energy_cost


@dataclass
class ProfitSummary:
    casts: int
    cost_per_cast: float
    total_cost_fb: float
    total_value_fb: int
    net_profit_fb: float
    profit_per_cast_fb: float


class GearCatalog:
    """Loads FISHAO rods, baits, and energy pack prices to calculate cost per cast and net profit."""

    def __init__(self, path: Path = _GEAR_PATH) -> None:
        self.rods: list[GearItem] = []
        self.baits: list[GearItem] = []
        self.energy_packs: list[GearItem] = []
        self._rods_by_id: dict[int, GearItem] = {}
        self._baits_by_id: dict[int, GearItem] = {}
        self._energy_by_id: dict[str, GearItem] = {}
        self._load(path)

    def _load(self, path: Path) -> None:
        if not path.exists():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return

        for r in raw.get("rods", []):
            fb = int(r.get("price_fb") or 0)
            rid = int(r["id"])
            # Keep only FB-purchasable rods (+ free Bamboo rod id=1)
            if fb <= 0 and rid != 1:
                continue
            item = GearItem(
                item_id=rid,
                name=str(r.get("name", "")),
                name_tr=str(r.get("name_tr", "")),
                price_fb=fb,
                uses=int(r.get("uses") or 0),
                cost_per_cast=float(r.get("cost_per_cast") or 0.0),
            )
            self.rods.append(item)
            self._rods_by_id[rid] = item

        for b in raw.get("baits", []):
            fb = int(b.get("price_fb") or 0)
            bid = int(b["id"])
            # Keep only FB-purchasable baits (+ free Hook id=1)
            if fb <= 0 and bid != 1:
                continue
            item = GearItem(
                item_id=bid,
                name=str(b.get("name", "")),
                name_tr=str(b.get("name_tr", "")),
                price_fb=fb,
                uses=int(b.get("casts") or 0),
                cost_per_cast=float(b.get("cost_per_cast") or 0.0),
            )
            self.baits.append(item)
            self._baits_by_id[bid] = item

        for e in raw.get("energy_packs", []):
            item = GearItem(
                item_id=str(e["id"]),
                name=str(e.get("name", "")),
                name_tr=str(e.get("name_tr", "")),
                price_fb=int(e.get("price_fb") or 0),
                uses=int(e.get("energy") or 0),
                cost_per_cast=float(e.get("cost_per_cast") or 0.0),
            )
            self.energy_packs.append(item)
            self._energy_by_id[str(item.item_id)] = item

    def get_rod(self, rod_id: int) -> Optional[GearItem]:
        return self._rods_by_id.get(int(rod_id))

    def get_bait(self, bait_id: int) -> Optional[GearItem]:
        return self._baits_by_id.get(int(bait_id))

    def get_energy(self, energy_id: str) -> Optional[GearItem]:
        return self._energy_by_id.get(str(energy_id))

    def cost_breakdown(self, rod_id: int, bait_id: int, energy_id: str) -> CostBreakdown:
        rod = self.get_rod(rod_id)
        bait = self.get_bait(bait_id)
        energy = self.get_energy(energy_id)
        return CostBreakdown(
            rod_cost=rod.cost_per_cast if rod else 0.0,
            bait_cost=bait.cost_per_cast if bait else 0.0,
            energy_cost=energy.cost_per_cast if energy else 0.0,
        )

    def session_profit(
        self,
        total_value_fb: int,
        casts: int,
        rod_id: int,
        bait_id: int,
        energy_id: str,
    ) -> ProfitSummary:
        bd = self.cost_breakdown(rod_id, bait_id, energy_id)
        safe_casts = max(0, int(casts))
        total_cost = safe_casts * bd.per_cast
        net = float(total_value_fb) - total_cost
        per_cast_profit = (net / safe_casts) if safe_casts > 0 else 0.0
        return ProfitSummary(
            casts=safe_casts,
            cost_per_cast=bd.per_cast,
            total_cost_fb=total_cost,
            total_value_fb=int(total_value_fb),
            net_profit_fb=net,
            profit_per_cast_fb=per_cast_profit,
        )
