import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.catch_logic import save_failed_crops
from src.diagnostics import log_catch
from src.imageio import imread_unicode, imwrite_unicode


class UnicodePathTests(unittest.TestCase):
    def test_imwrite_and_imread_in_unicode_dir(self):
        with tempfile.TemporaryDirectory(suffix="Masaüstü_ığüşöç") as d:
            img = np.full((8, 12, 3), 77, dtype=np.uint8)
            p = Path(d) / "debug_failed" / "x.png"
            p.parent.mkdir()
            self.assertTrue(imwrite_unicode(p, img))
            self.assertTrue(p.exists())
            back = imread_unicode(p)
            self.assertIsNotNone(back)
            self.assertEqual(back.shape, img.shape)

    def test_save_failed_crops_unicode_dir(self):
        with tempfile.TemporaryDirectory(suffix="Masaüstü_ığüşöç") as d:
            out = Path(d) / "debug_failed"
            img = np.full((8, 12, 3), 50, dtype=np.uint8)
            save_failed_crops(out, [(img, img)], prefix="noexp_")
            files = list(out.glob("noexp_*.png"))
            self.assertEqual(len(files), 2)
            self.assertIsNotNone(imread_unicode(files[0]))

    def test_log_catch_includes_raw_exp(self):
        with tempfile.TemporaryDirectory(suffix="Masaüstü_ığüşöç") as d:
            out = Path(d)
            self.assertTrue(log_catch(out, 3, "raw", "Fish", 3, 0, raw_exp="You gained | 1O exp"))
            self.assertIn("raw_exp='You gained | 1O exp'", (out / "catches.log").read_text(encoding="utf-8"))

    def test_failures_never_raise(self):
        self.assertFalse(imwrite_unicode(Path("Z:/nonexistent_dir_xyz/a.png"), np.zeros((2, 2, 3), np.uint8)))
        self.assertIsNone(imread_unicode("Z:/nonexistent_dir_xyz/a.png"))


if __name__ == "__main__":
    unittest.main()
