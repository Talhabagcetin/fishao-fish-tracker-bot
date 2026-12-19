import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from src import prices
from src.gear import GearCatalog
from src.prices import FishPriceService, needs_refresh


class NeedsRefreshTests(unittest.TestCase):
    def test_cycle_change_triggers_refresh(self):
        now = datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)
        self.assertTrue(needs_refresh("2026-12-18@00:05Z", now))
        self.assertFalse(needs_refresh("2026-12-19@00:05Z", now))
        self.assertTrue(needs_refresh(None, now))

    def test_before_reset_still_previous_cycle(self):
        now = datetime(2026, 12, 19, 0, 4, tzinfo=timezone.utc)
        self.assertFalse(needs_refresh("2026-12-18@00:05Z", now))
        now = datetime(2026, 12, 19, 0, 5, tzinfo=timezone.utc)
        self.assertTrue(needs_refresh("2026-12-18@00:05Z", now))


class StreamerCostTests(unittest.TestCase):
    def test_streamer_is_7_per_cast(self):
        bait = GearCatalog().get_bait(22)
        self.assertEqual(bait.price_fb, 175)
        self.assertAlmostEqual(bait.cost_per_cast, 7.0)


class RefreshFailureTests(unittest.TestCase):
    def test_failure_keeps_old_prices(self):
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d) / "prices_cache.json"
            cache.write_text(
                json.dumps(
                    {
                        "cycle": "2026-12-18@00:05Z",
                        "fetched_at_utc": "2026-12-18T12:00:00+00:00",
                        "prices": {"1": {"price": 42, "shiny": 0, "change": 0}},
                    }
                ),
                encoding="utf-8",
            )
            svc = FishPriceService(cache_path=cache)
            self.assertIsNotNone(svc.fetched_at)
            with mock.patch.object(prices.urllib.request, "urlopen", side_effect=OSError("down")):
                self.assertFalse(svc.refresh_live_prices(force=True))
            self.assertEqual(svc._live_by_id[1]["price"], 42)
            self.assertEqual(svc.last_cycle_key, "2026-12-18@00:05Z")
            self.assertTrue(svc.is_live_loaded)


if __name__ == "__main__":
    unittest.main()
