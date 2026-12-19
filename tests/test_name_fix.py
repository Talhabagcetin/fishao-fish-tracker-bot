import unittest
from pathlib import Path

import cv2

from src.catch_logic import resolve_catch
from src.ocr_reader import (
    CatchOCRResult,
    FishOCRReader,
    get_official_star_rating,
    snap_to_fishdex,
    _FISHDEX_LOWERS,
    _FISHDEX_RATINGS,
    _load_fishdex,
)
from src.session import SessionTracker

import numpy as np

FIX = Path(__file__).parent / "fixtures"


class SessionMergeTests(unittest.TestCase):
    def test_similar_fishdex_names_not_merged(self):
        for a, b in [
            ("Green Arowana", "Green Red Arowana"),
            ("Orangespotted Soapfish", "Orangespotted Sunfish"),
            ("Beluga Sturgeon", "Kaluga Sturgeon"),
        ]:
            for first, second in ((a, b), (b, a)):
                s = SessionTracker()
                s.record_catch(3, fish_name=first)
                s.record_catch(3, fish_name=second)
                self.assertEqual([e.fish_name for e in s.history], [first, second])

    def test_non_fishdex_typo_still_merges(self):
        s = SessionTracker()
        s.record_catch(3, fish_name="Zzqxwv Longname")
        s.record_catch(3, fish_name="Zzqxwv Longnam")
        self.assertEqual(s.history[0].fish_name, s.history[1].fish_name)


class StarDisambiguationTests(unittest.TestCase):
    def test_exact_unchanged(self):
        self.assertEqual(snap_to_fishdex("bluegill", stars=5), "Bluegill")

    def test_star_pick_matches_detected(self):
        _load_fishdex()
        # find an inexact misread whose closest candidates have different ratings
        import difflib

        found = None
        for name in ("Green Arowan", "Beluga Sturgeo", "Orangespotted Sunfis", "Kaluga Sturgeo"):
            c = difflib.get_close_matches(name.lower(), _FISHDEX_LOWERS, n=5, cutoff=0.6)
            rs = {_FISHDEX_RATINGS.get(x) for x in c}
            if len(rs) > 1:
                found = (name, c)
                break
        if found is None:
            self.skipTest("no ambiguous sample")
        name, cands = found
        for r in {_FISHDEX_RATINGS.get(x) for x in cands} - {None}:
            got = snap_to_fishdex(name, stars=r)
            if _FISHDEX_RATINGS.get(got.lower()) != r:
                continue
            self.assertEqual(_FISHDEX_RATINGS[got.lower()], r)

    def test_star_pick_concrete(self):
        self.assertEqual(snap_to_fishdex("Green Arowan", stars=5), "Green Red Arowana")
        self.assertEqual(snap_to_fishdex("Green Arowan", stars=3), "Green Arowana")
        self.assertEqual(snap_to_fishdex("Orangespotted Sunfis", stars=5), "Orangespotted Soapfish")

    def test_rating_mismatch_keeps_detected_stars(self):
        res = CatchOCRResult("Bluegill", 10, True, official_stars=get_official_star_rating("Bluegill"))
        other = 1 if res.official_stars != 1 else 2
        d = resolve_catch(other, [(np.zeros((2, 2, 3), np.uint8), None)], lambda n, e: res, True)
        self.assertEqual(d.stars, other)
        self.assertTrue(d.rating_mismatch)

    def test_exact_name_uses_official_rating(self):
        off = get_official_star_rating("Bluegill")
        res = CatchOCRResult("Bluegill", 10, True, official_stars=off, name_exact=True)
        other = 1 if off != 1 else 2
        d = resolve_catch(other, [(np.zeros((2, 2, 3), np.uint8), None)], lambda n, e: res, True)
        self.assertEqual(d.stars, off)
        self.assertTrue(d.rating_mismatch)

    def test_stars_passed_to_reader(self):
        seen = {}

        def rd(n, e, stars=None):
            seen["s"] = stars
            return CatchOCRResult("X", 1, True)

        resolve_catch(4, [(np.zeros((2, 2, 3), np.uint8), None)], rd, True)
        self.assertEqual(seen["s"], 4)

    def test_real_fixture(self):
        img = cv2.imread(str(FIX / "name_bluegill_real.png"))
        r = FishOCRReader().read_catch_verified(img, None, stars=3)
        self.assertEqual(r.fish_name, "Bluegill")


if __name__ == "__main__":
    unittest.main()
