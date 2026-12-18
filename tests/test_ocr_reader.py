import unittest
from unittest import mock

import cv2
import numpy as np

from src.ocr_reader import FishOCRReader, _has_gold_text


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


if __name__ == "__main__":
    unittest.main()
