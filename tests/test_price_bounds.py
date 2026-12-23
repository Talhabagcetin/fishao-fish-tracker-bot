import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from src import prices
from src.prices import FishPriceService, _parse_wiki_bounds

PIRANHA = 14  # catalog: 86-140


def wiki_js(overrides=None, count=600):
    """A small stand-in for the wiki's fish-data.js (ids 1..count)."""
    overrides = overrides or {}
    items = [
        {"id": i, "priceMin": overrides.get(i, (10, 20))[0], "priceMax": overrides.get(i, (10, 20))[1]}
        for i in range(1, count + 1)
    ]
    return (
        "// comment with [brackets]\nconst OTHER = [1];\n"
        f"const FISHAO_FISH_DATABASE = {json.dumps(items)};\nfunction f() {{ return []; }}\n"
    )


def serve(text):
    resp = mock.MagicMock()
    resp.__enter__.return_value.read.return_value = text.encode("utf-8")
    return mock.patch.object(prices.urllib.request, "urlopen", return_value=resp)


class ParserTests(unittest.TestCase):
    def test_keeps_only_valid_entries(self):
        items = [
            {"id": 1, "priceMin": 5, "priceMax": 9},
            {"id": 2, "priceMin": 7, "priceMax": 7},
            {"id": 3, "priceMin": 0, "priceMax": 9},
            {"id": 4, "priceMin": 9, "priceMax": 5},
            {"id": 5, "priceMin": True, "priceMax": 9},
            {"id": 6, "priceMin": 1.5, "priceMax": 9},
            {"id": 7, "priceMin": "5", "priceMax": 9},
            {"id": 8, "priceMax": 9},
            {"id": "9", "priceMin": 5, "priceMax": 9},
            {"id": True, "priceMin": 5, "priceMax": 9},
            "junk",
            None,
        ]
        text = f"x\nconst FISHAO_FISH_DATABASE = {json.dumps(items)};\nalert(1)"
        self.assertEqual(_parse_wiki_bounds(text), {1: (5, 9), 2: (7, 7)})

    def test_junk_documents(self):
        for text in (
            "",
            "<html>404</html>",
            "const FISHAO_FISH_DATABASE = null;",
            "const FISHAO_FISH_DATABASE = [ {id: 1} ];",
            "const FISHAO_FISH_DATABASE = [",
        ):
            with self.subTest(text=text):
                self.assertEqual(_parse_wiki_bounds(text), {})


class BoundsServiceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.cache = self.dir / "bounds_cache.json"

    def service(self, live=None):
        price_cache = self.dir / "prices_cache.json"
        if live is not None:
            price_cache.write_text(
                json.dumps({"cycle": "c", "prices": {str(PIRANHA): {"price": live}}}), encoding="utf-8"
            )
        return FishPriceService(cache_path=price_cache)

    def bounds(self, svc, name="Piranha"):
        info = svc.get_price(name)
        return info.price_min, info.price_max

    def test_catalog_used_before_any_update(self):
        self.assertEqual(self.bounds(self.service()), (86, 140))

    def test_success_replaces_bounds_counts_changes_and_persists(self):
        svc = self.service()
        with serve(wiki_js({PIRANHA: (100, 200)})) as urlopen:
            self.assertTrue(svc.refresh_bounds())
        req = urlopen.call_args.args[0]
        self.assertEqual(req.get_header("User-agent"), "Mozilla/5.0")
        self.assertIsNone(req.data)
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 20)
        self.assertEqual(self.bounds(svc), (100, 200))
        self.assertGreater(svc.bounds_changed_count, 0)
        self.assertIsNotNone(svc.bounds_updated_at)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["bounds_cache.json"])

        again = self.service()
        self.assertEqual(self.bounds(again), (100, 200))
        self.assertEqual(again.bounds_updated_at, svc.bounds_updated_at.replace(microsecond=0))
        with serve(wiki_js({PIRANHA: (100, 200)})):
            self.assertTrue(again.refresh_bounds())
        self.assertEqual(again.bounds_changed_count, 0)
        with serve(wiki_js({PIRANHA: (101, 200)})):
            self.assertTrue(again.refresh_bounds())
        self.assertEqual(again.bounds_changed_count, 1)

    def test_fish_missing_from_wiki_keeps_catalog_values(self):
        svc = self.service(live=500)
        with serve(wiki_js(count=600)):
            self.assertTrue(svc.refresh_bounds())
        del svc._wiki_bounds[PIRANHA]
        self.assertEqual(self.bounds(svc), (86, 140))

    def test_failures_keep_old_values(self):
        svc = self.service()
        with serve(wiki_js({PIRANHA: (100, 200)})):
            self.assertTrue(svc.refresh_bounds())
        saved = self.cache.read_bytes()
        stamp = svc.bounds_updated_at
        for bad in (serve(wiki_js(count=499)), serve("garbage"),
                    mock.patch.object(prices.urllib.request, "urlopen", side_effect=OSError("down"))):
            with bad:
                self.assertFalse(svc.refresh_bounds())
            self.assertEqual(self.bounds(svc), (100, 200))
            self.assertEqual(svc.bounds_updated_at, stamp)
            self.assertEqual(self.cache.read_bytes(), saved)

    def test_save_failure_keeps_values_in_memory(self):
        svc = self.service()
        with serve(wiki_js({PIRANHA: (100, 200)})), mock.patch.object(
            prices.os, "replace", side_effect=OSError("locked")
        ):
            self.assertTrue(svc.refresh_bounds())
        self.assertEqual(self.bounds(svc), (100, 200))
        self.assertEqual(list(self.dir.iterdir()), [])  # no temp file left behind

    def test_corrupt_or_invalid_cache_falls_back_to_catalog(self):
        for content in (
            b"{not json",
            b"\xff\xfe\x00",
            b"[]",
            b'{"bounds": []}',
            b'{"bounds": {"x": [1, 2]}}',
            b'{"bounds": {"14": [1, 2]}}',  # far too few fish
        ):
            with self.subTest(content=content):
                self.cache.write_bytes(content)
                self.assertEqual(self.bounds(self.service()), (86, 140))

    def test_range_widens_to_todays_price_after_update_only(self):
        for live, expected in ((500, (100, 500)), (50, (50, 200)), (150, (100, 200)), (0, (100, 200))):
            with self.subTest(live=live):
                self.cache.unlink(missing_ok=True)
                svc = self.service(live=live)
                self.assertEqual(self.bounds(svc), (86, 140))  # no widening before an update
                with serve(wiki_js({PIRANHA: (100, 200)})):
                    self.assertTrue(svc.refresh_bounds())
                self.assertEqual(self.bounds(svc), expected)

    def test_async_reports_result(self):
        svc = self.service()
        done = threading.Event()
        results = []
        with serve(wiki_js()):
            svc.refresh_bounds_async(on_done=lambda ok: (results.append(ok), done.set()))
            self.assertTrue(done.wait(5))
        self.assertEqual(results, [True])

    def test_default_cache_locations(self):
        self.assertEqual(self.service()._bounds_cache_path, self.cache)
        with mock.patch.object(FishPriceService, "_load_cache"), mock.patch.object(
            FishPriceService, "_load_bounds_cache"
        ):
            real = FishPriceService()._bounds_cache_path
        self.assertEqual(real, prices.app_runtime_dir() / "bounds_cache.json")


if __name__ == "__main__":
    unittest.main()
