import unittest
from unittest import mock

import cv2
import numpy as np

from pathlib import Path

from src.ocr_reader import FishOCRReader, _has_gold_text, parse_exp

FIX = Path(__file__).parent / "fixtures"


def _gold(text, w, h, scale):
    img = np.full((h, w, 3), (90, 60, 40), np.uint8)
    for col, th in (((0, 0, 0), 6), ((60, 200, 255), 2)):
        cv2.putText(img, text, (10, int(h * 0.72)), cv2.FONT_HERSHEY_DUPLEX, scale, col, th, cv2.LINE_AA)
    return img


class CatchOCRTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = FishOCRReader()
        cls.reader.warmup()
        cls.name = _gold("Brown Trout CAUGHT!", 558, 55, 1.0)
        cls.exp = _gold("+12 exp", 226, 87, 1.4)
        cls.blank = np.full((87, 226, 3), (90, 60, 40), np.uint8)

    def test_name_and_exp_read(self):
        res = self.reader.read_catch_verified(self.name, self.exp)
        self.assertEqual(res.fish_name, "Brown Trout")
        self.assertEqual(res.exp, 12)
        self.assertTrue(res.is_catch_popup)

    def test_blank_exp_skips_det_fallback(self):
        with mock.patch.object(self.reader, "_detect_small", wraps=self.reader._detect_small) as spy:
            res = self.reader.read_catch_verified(self.name, self.blank)
        spy.assert_not_called()
        self.assertEqual(res.exp, 0)
        self.assertEqual(res.fish_name, "Brown Trout")

    def test_has_gold_text(self):
        self.assertFalse(_has_gold_text(self.blank))
        self.assertTrue(_has_gold_text(self.exp))

    def test_parse_exp_tolerates_trailing_junk(self):
        for text, want in [("12 expd", 12), ("21 expd", 21), ("+12 exp", 12), ("12exp", 12),
                           ("You've gained 12 exp", 12), ("12exp.", 12), ("12 exp!", 12)]:
            self.assertEqual(parse_exp([text]), want, text)
        self.assertEqual(parse_exp(["35 cm"]), 0)
        self.assertEqual(parse_exp(["12 apples"]), 0)
        self.assertEqual(parse_exp(["5 extra"]), 0)

    def test_real_fixtures_fast_path(self):
        for fname, want in (("exp_12_real.png", 12), ("exp_21_real.png", 21),
                            ("exp_21_tailspot_a.png", 21), ("exp_21_tailspot_b.png", 21),
                            ("exp_21_tailspot_c.png", 21)):
            img = cv2.imread(str(FIX / fname))
            self.assertIsNotNone(img)
            with mock.patch.object(self.reader, "_detect_small", wraps=self.reader._detect_small) as spy:
                res = self.reader.read_catch_verified(self.name, img)
            spy.assert_not_called()
            self.assertEqual(res.exp, want, fname)
        name = cv2.imread(str(FIX / "name_bluegill_real.png"))
        self.assertEqual(self.reader.read_catch_verified(name, None).fish_name, "Bluegill")

    def test_exp_robust_to_crop_shift(self):
        for fname, want in (("exp_12_real.png", 12), ("exp_21_real.png", 21), ("exp_21_tailspot_a.png", 21)):
            img = cv2.imread(str(FIX / fname))
            h, w = img.shape[:2]
            big = cv2.copyMakeBorder(img, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
            for dy in range(-6, 7, 2):
                for dx in range(-6, 7, 2):
                    crop = big[8 + dy : 8 + dy + h, 8 + dx : 8 + dx + w]
                    self.assertEqual(self.reader.read_catch_verified(None, crop).exp, want, (fname, dx, dy))

    def test_parse_exp_turkish_variants(self):
        for text, want in [("27 tecrübe", 27), ("27 tecrube", 27), ("27tecrube", 27), ("27 tecrub", 27),
                           ("27 tecrüb", 27), ("27 tecr", 27), ("27 tecru", 27), ("27 tecrubed", 27),
                           ("+27 tecrube", 27), ("27 TECRÜBE", 27), ("27 tecube", 27),
                           ("Kazandığın 27 tecrube", 27), ("Kazand1gin 5 27 tecrube", 27),
                           ("1,250 tecrube", 1250)]:
            self.assertEqual(parse_exp([text]), want, text)
        self.assertEqual(parse_exp(["37 cm"]), 0)
        self.assertEqual(parse_exp(["Kazandığın"]), 0)
        self.assertEqual(parse_exp(["37 cm", "27 tecrube"]), 27)

    def test_turkish_popup_fast_path(self):
        from src.config import DetectorConfig
        from src.detector import StarDetector, is_fishdex_button_visible
        img = cv2.imread(str(FIX / "popup_tr_27_tecrube.png"))
        self.assertIsNotNone(img)
        H, W = img.shape[:2]

        def sub(f):
            return img[int(f[1] * H):int(f[3] * H), int(f[0] * W):int(f[2] * W)]

        name, exp = sub((0.08, 0.0, 0.92, 0.12)), sub((0.65, 0.80, 0.99, 0.99))
        with mock.patch.object(self.reader, "_detect_small", wraps=self.reader._detect_small) as spy:
            res = self.reader.read_catch_verified(name, exp)
        spy.assert_not_called()
        self.assertEqual(res.exp, 27)
        self.assertEqual(res.fish_name, "Tembel Morina Balığı")
        self.assertEqual(res.official_stars, 2)
        self.assertTrue(is_fishdex_button_visible(sub((0.38, 0.84, 0.66, 0.96))))
        self.assertEqual(StarDetector(DetectorConfig()).detect(sub((0.67, 0.68, 0.98, 0.79))).stars, 2)
        # crop-shift sweep
        h, w = exp.shape[:2]
        big = cv2.copyMakeBorder(exp, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
        for dy in range(-6, 7, 2):
            for dx in range(-6, 7, 2):
                crop = big[8 + dy:8 + dy + h, 8 + dx:8 + dx + w]
                self.assertEqual(self.reader.read_catch_verified(None, crop).exp, 27, (dx, dy))


if __name__ == "__main__":
    unittest.main()
