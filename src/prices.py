from __future__ import annotations

import json
import os
import tempfile
import threading
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional

from .paths import app_runtime_dir, bundle_data_dir

_CATALOG_PATH = bundle_data_dir() / "fishdex_catalog.json"
_CACHE_PATH = app_runtime_dir() / "prices_cache.json"
_MARKET_DATA_URL = "https://www.fishao.net/wiki/market/__data.json"
_BOUNDS_FILE_NAME = "bounds_cache.json"
_BOUNDS_CACHE_PATH = app_runtime_dir() / _BOUNDS_FILE_NAME
_BOUNDS_DATA_URL = "https://fishao-wiki-website.vercel.app/data/fish-data.js"
_BOUNDS_MARKER = "FISHAO_FISH_DATABASE = "
_BOUNDS_MIN_FISH = 500  # fewer valid fish than this means the source is broken
_MARKET_RESET_OFFSET = timedelta(hours=0, minutes=5)  # 00:05 UTC (03:05 TR) safety buffer


def current_market_cycle_key(now_utc: Optional[datetime] = None) -> str:
    """Return the active FISHAO daily market cycle key (resets at 00:05 UTC / 03:05 TR).

    Examples:
      - 2026-12-15 00:04 UTC (03:04 TR) -> '2026-12-14@00:05Z'
      - 2026-12-15 00:05 UTC (03:05 TR) -> '2026-12-15@00:05Z'
    """
    dt = datetime.now(timezone.utc) if now_utc is None else now_utc.astimezone(timezone.utc)
    shifted = dt - _MARKET_RESET_OFFSET
    return f"{shifted.date().isoformat()}@00:05Z"


def needs_refresh(last_cycle: Optional[str], now_utc: Optional[datetime] = None) -> bool:
    """True when the cached prices belong to an older market cycle than the current one."""
    return (not last_cycle) or last_cycle != current_market_cycle_key(now_utc)


@dataclass
class FishPriceInfo:
    fish_id: int
    current: int
    price_min: int
    price_max: int
    change_pct: int = 0
    is_live: bool = False


def _decode_sveltekit_market(payload: dict) -> dict[int, dict[str, int]]:
    """Decode fishao.net SvelteKit __data.json market response into {fish_id: {price, shiny, change}}."""
    nodes = payload.get("nodes")
    if not isinstance(nodes, list) or len(nodes) < 3 or not isinstance(nodes[2], dict):
        return {}
    arr = nodes[2].get("data")
    if not isinstance(arr, list) or not arr or not isinstance(arr[0], dict):
        return {}
    prices_idx = arr[0].get("prices")
    if not isinstance(prices_idx, int) or prices_idx >= len(arr):
        return {}
    prices_map = arr[prices_idx]
    if not isinstance(prices_map, dict):
        return {}

    def _resolve(idx):
        val = arr[idx]
        if isinstance(val, dict):
            return {k: _resolve(v) for k, v in val.items()}
        if isinstance(val, list):
            return [_resolve(x) for x in val]
        return val

    result: dict[int, dict[str, int]] = {}
    for raw_id, entry_idx in prices_map.items():
        try:
            fid = int(raw_id)
            obj = _resolve(entry_idx)
            if isinstance(obj, dict) and "price" in obj:
                result[fid] = {
                    "price": int(obj.get("price") or 0),
                    "shiny": int(obj.get("shiny") or 0),
                    "change": int(obj.get("change") or 0),
                }
        except (ValueError, TypeError, IndexError):
            continue
    return result


def _valid_bounds(lo, hi) -> bool:
    # type() rather than isinstance(): bool is a subclass of int
    return type(lo) is int and type(hi) is int and 0 < lo <= hi


def _parse_wiki_bounds(text: str) -> dict[int, tuple[int, int]]:
    """Read {fish_id: (min, max)} out of the wiki's fish-data.js. The array is JSON; nothing is executed."""
    marker = text.find(_BOUNDS_MARKER)
    start = text.find("[", marker + len(_BOUNDS_MARKER)) if marker >= 0 else -1
    if start < 0:
        return {}
    try:
        items, _end = json.JSONDecoder().raw_decode(text, start)
    except (ValueError, RecursionError):
        return {}
    if not isinstance(items, list):
        return {}
    result: dict[int, tuple[int, int]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        fid, lo, hi = item.get("id"), item.get("priceMin"), item.get("priceMax")
        if type(fid) is int and _valid_bounds(lo, hi):
            result[fid] = (lo, hi)
    return result


class FishPriceService:
    """Combines min/max prices with live daily prices from fishao.net.

    Min/max come from fishdex_catalog.json until the user updates them from the wiki.
    """

    def __init__(
        self,
        catalog_path: Path = _CATALOG_PATH,
        cache_path: Path = _CACHE_PATH,
        bounds_cache_path: Optional[Path] = None,
    ) -> None:
        if bounds_cache_path is None:
            # A custom price cache (tests) keeps the bounds cache beside it, away from the real one.
            bounds_cache_path = (
                _BOUNDS_CACHE_PATH
                if cache_path == _CACHE_PATH
                else cache_path.parent / _BOUNDS_FILE_NAME
            )
        self._bounds_cache_path = bounds_cache_path
        self._wiki_bounds: dict[int, tuple[int, int]] = {}
        self.bounds_updated_at: Optional[datetime] = None  # UTC time of the last wiki min/max update
        self.bounds_changed_count: int = 0  # catalog fish whose min/max changed in that update
        self._catalog_path = catalog_path
        self._cache_path = cache_path
        self._lock = threading.Lock()
        self._by_name_lower: dict[str, dict] = {}
        self._live_by_id: dict[int, dict[str, int]] = {}
        self.last_cycle_key: Optional[str] = None
        self.is_live_loaded: bool = False
        self.fetched_at: Optional[datetime] = None  # UTC time of the last successful fetch/cache

        self._load_catalog()
        self._load_cache()
        self._load_bounds_cache()

    def _load_catalog(self) -> None:
        if not self._catalog_path.exists():
            return
        try:
            items = json.loads(self._catalog_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(items, list):
            return
        for item in items:
            if not isinstance(item, dict) or "id" not in item:
                continue
            for key in ("name", "name_tr"):
                val = str(item.get(key, "")).strip()
                if val:
                    self._by_name_lower[val.lower()] = item

    def _load_cache(self) -> None:
        if not self._cache_path.exists():
            return
        try:
            cached = json.loads(self._cache_path.read_text(encoding="utf-8"))
            raw_prices = cached.get("prices", {})
            if isinstance(raw_prices, dict) and raw_prices:
                self._live_by_id = {int(k): v for k, v in raw_prices.items()}
                self.last_cycle_key = str(cached.get("cycle", ""))
                self.is_live_loaded = True
                try:
                    fa = datetime.fromisoformat(str(cached.get("fetched_at_utc", "")))
                    self.fetched_at = fa if fa.tzinfo else fa.replace(tzinfo=timezone.utc)
                except ValueError:
                    self.fetched_at = None
        except (OSError, json.JSONDecodeError, ValueError, AttributeError):
            pass

    def _save_cache(self, cycle_key: str, prices: dict[int, dict[str, int]]) -> None:
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "cycle": cycle_key,
                "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source": _MARKET_DATA_URL,
                "prices": {str(k): v for k, v in prices.items()},
            }
            self._cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def _load_bounds_cache(self) -> None:
        try:
            cached = json.loads(self._bounds_cache_path.read_text(encoding="utf-8"))
            bounds = {
                int(k): (v[0], v[1])
                for k, v in cached["bounds"].items()
                if isinstance(v, list) and len(v) == 2 and _valid_bounds(v[0], v[1])
            }
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
            return
        if len(bounds) < _BOUNDS_MIN_FISH:
            return
        self._wiki_bounds = bounds
        try:
            ts = datetime.fromisoformat(str(cached.get("updated_at_utc", "")))
            self.bounds_updated_at = ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
        except ValueError:
            self.bounds_updated_at = None

    def _save_bounds_cache(self, bounds: dict[int, tuple[int, int]], updated_at: datetime) -> None:
        tmp_name = None
        try:
            self._bounds_cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "updated_at_utc": updated_at.isoformat(timespec="seconds"),
                "source": _BOUNDS_DATA_URL,
                "bounds": {str(k): list(v) for k, v in bounds.items()},
            }
            fd, tmp_name = tempfile.mkstemp(
                dir=self._bounds_cache_path.parent, prefix="bounds_", suffix=".tmp"
            )
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            os.replace(tmp_name, self._bounds_cache_path)
        except OSError:
            if tmp_name is not None:
                try:
                    os.remove(tmp_name)
                except OSError:
                    pass

    def _effective_bounds(self, entry: dict) -> tuple[int, int]:
        """Min/max for a catalog entry, before any widening by the live price."""
        wiki = self._wiki_bounds.get(int(entry["id"]))
        if wiki is not None:
            return wiki
        return int(entry.get("price_min") or 0), int(entry.get("price_max") or 0)

    def refresh_bounds(self) -> bool:
        """Fetch min/max prices from the wiki. On any failure the current values are kept."""
        try:
            req = urllib.request.Request(
                _BOUNDS_DATA_URL,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                text = resp.read().decode("utf-8")
            parsed = _parse_wiki_bounds(text)
        except Exception:
            return False
        if len(parsed) < _BOUNDS_MIN_FISH:
            return False
        entries = {int(e["id"]): e for e in self._by_name_lower.values()}.values()
        now = datetime.now(timezone.utc)
        with self._lock:
            before = [self._effective_bounds(e) for e in entries]
            self._wiki_bounds = parsed
            self.bounds_updated_at = now
            self.bounds_changed_count = sum(
                old != self._effective_bounds(e) for old, e in zip(before, entries)
            )
        self._save_bounds_cache(parsed, now)
        return True

    def refresh_bounds_async(self, on_done: Optional[Callable[[bool], None]] = None) -> None:
        def _worker() -> None:
            ok = self.refresh_bounds()
            if on_done is not None:
                on_done(ok)

        threading.Thread(target=_worker, name="bounds-fetch-worker", daemon=True).start()

    def refresh_live_prices(self, force: bool = False) -> bool:
        """Fetch live fish prices from fishao.net if the current 03:00 UTC cycle isn't cached yet."""
        cycle_key = current_market_cycle_key()
        if not force and self.is_live_loaded and self.last_cycle_key == cycle_key:
            return True
        try:
            req = urllib.request.Request(
                _MARKET_DATA_URL,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            raw = urllib.request.urlopen(req, timeout=12).read().decode("utf-8", "ignore")
            parsed = _decode_sveltekit_market(json.loads(raw))
            if not parsed:
                return False
            with self._lock:
                self._live_by_id = parsed
                self.last_cycle_key = cycle_key
                self.is_live_loaded = True
                self.fetched_at = datetime.now(timezone.utc)
            self._save_cache(cycle_key, parsed)
            return True
        except Exception:
            return False

    def refresh_async(
        self,
        force: bool = False,
        on_done: Optional[Callable[[bool], None]] = None,
    ) -> None:
        """Fetch live daily prices in a daemon thread so UI startup stays instant."""

        def _worker() -> None:
            ok = self.refresh_live_prices(force=force)
            if on_done is not None:
                on_done(ok)

        threading.Thread(target=_worker, name="price-fetch-worker", daemon=True).start()

    def get_price(self, fish_name: str) -> Optional[FishPriceInfo]:
        """Look up live current price + min/max price for an EN or TR fish name."""
        if not fish_name:
            return None
        entry = self._by_name_lower.get(fish_name.strip().lower())
        if entry is None:
            return None
        fid = int(entry["id"])
        fallback = int(entry.get("fallback_price") or 0)

        with self._lock:
            live = self._live_by_id.get(fid)
            p_min, p_max = self._effective_bounds(entry)
            from_wiki = fid in self._wiki_bounds

        if from_wiki and live is not None:
            # Same as the wiki page: today's price can fall outside the listed range.
            today = int(live.get("price") or 0)
            if today > 0:
                p_min, p_max = min(p_min, today), max(p_max, today)

        if live is not None:
            return FishPriceInfo(
                fish_id=fid,
                current=int(live.get("price", fallback)),
                price_min=p_min,
                price_max=p_max,
                change_pct=int(live.get("change", 0)),
                is_live=True,
            )
        return FishPriceInfo(
            fish_id=fid,
            current=fallback,
            price_min=p_min,
            price_max=p_max,
            change_pct=0,
            is_live=False,
        )
