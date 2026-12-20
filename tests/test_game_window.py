from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.config import AppConfig, ROI
from src.game_window import (
    anchor_to_rect,
    decide_status,
    is_game_title,
    migrate_anchors,
    set_group_anchor,
    shift_roi,
    to_absolute,
    to_relative,
)


def _cfg() -> AppConfig:
    cfg = AppConfig()
    cfg.set_popup_roi(ROI(500, 300, 400, 300))
    cfg.energy_roi = ROI(120, 90, 60, 20)
    return cfg


class GameWindowHelperTests(unittest.TestCase):
    def test_relative_absolute_round_trip(self):
        origin = (100, 50, 1280, 720)
        roi = ROI(500, 300, 40, 30)
        rel = to_relative(roi, origin)
        self.assertEqual((rel.left, rel.top), (400, 250))
        self.assertEqual(to_absolute(rel, origin), roi)
        self.assertEqual(to_absolute(rel, (0, 0, 1, 1)), ROI(400, 250, 40, 30))

    def test_shift_roi(self):
        self.assertIsNone(shift_roi(None, 5, 5))
        self.assertEqual(shift_roi(ROI(1, 2, 3, 4), 10, -2), ROI(11, 0, 3, 4))

    def test_status_decisions(self):
        a = (100, 100, 1280, 720)
        self.assertEqual(decide_status(a, (100, 100, 1280, 720)), ("ok", 0, 0))
        self.assertEqual(decide_status(a, (150, 80, 1280, 720)), ("moved", 50, -20))
        self.assertEqual(decide_status(a, (150, 80, 1282, 718))[0], "moved")  # within 2px
        self.assertEqual(decide_status(a, (100, 100, 1283, 720))[0], "resized")
        self.assertEqual(decide_status(a, (100, 100, 1280, 717))[0], "resized")
        self.assertEqual(decide_status(a, None, minimized=True)[0], "minimized")
        self.assertEqual(decide_status(a, (0, 0, 0, 0))[0], "minimized")
        self.assertEqual(decide_status(a, None)[0], "not_found")
        self.assertEqual(decide_status(None, (5, 5, 10, 10)), ("ok", 0, 0))

    def test_set_group_anchor_only_touches_that_group(self):
        cfg = _cfg()
        cfg.popup_anchor = ROI(100, 100, 1280, 720)
        cfg.energy_anchor = ROI(100, 100, 1280, 720)
        # window was resized; user reselects only energy
        set_group_anchor(cfg, "energy", (100, 100, 1600, 900))
        self.assertEqual(cfg.energy_anchor, ROI(100, 100, 1600, 900))
        self.assertEqual(cfg.popup_anchor, ROI(100, 100, 1280, 720))
        cur = (100, 100, 1600, 900)
        self.assertEqual(decide_status(anchor_to_rect(cfg.popup_anchor), cur)[0], "resized")
        self.assertEqual(decide_status(anchor_to_rect(cfg.energy_anchor), cur)[0], "ok")

    def test_popup_resized_energy_ok(self):
        cfg = _cfg()
        cfg.popup_anchor = ROI(0, 0, 1000, 800)
        cfg.energy_anchor = ROI(0, 0, 1280, 720)
        cur = (50, 0, 1280, 720)
        self.assertEqual(decide_status(anchor_to_rect(cfg.popup_anchor), cur)[0], "resized")
        self.assertEqual(decide_status(anchor_to_rect(cfg.energy_anchor), cur), ("moved", 50, 0))

    def test_set_group_anchor_game_missing_clears(self):
        cfg = _cfg()
        cfg.energy_anchor = ROI(1, 1, 10, 10)
        set_group_anchor(cfg, "energy", None)
        self.assertIsNone(cfg.energy_anchor)

    def test_migration_adopts_current_rect_per_group(self):
        cfg = _cfg()
        self.assertFalse(migrate_anchors(cfg, None))
        self.assertTrue(migrate_anchors(cfg, (10, 20, 800, 600)))
        self.assertEqual(cfg.popup_anchor, ROI(10, 20, 800, 600))
        self.assertEqual(cfg.energy_anchor, ROI(10, 20, 800, 600))
        cfg2 = AppConfig()
        cfg2.energy_roi = ROI(1, 1, 5, 5)
        migrate_anchors(cfg2, (0, 0, 9, 9))
        self.assertIsNone(cfg2.popup_anchor)
        self.assertIsNotNone(cfg2.energy_anchor)

    def test_config_round_trip_with_anchor(self):
        cfg = _cfg()
        cfg.popup_anchor = ROI(1, 2, 3, 4)
        cfg.energy_anchor = ROI(5, 6, 7, 8)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            cfg.save(p)
            loaded = AppConfig.load(p)
            self.assertEqual(loaded.popup_anchor, ROI(1, 2, 3, 4))
            self.assertEqual(loaded.energy_anchor, ROI(5, 6, 7, 8))
            cfg.popup_anchor = None
            cfg.save(p)
            self.assertIsNone(AppConfig.load(p).popup_anchor)

    def test_legacy_game_anchor_used_for_both(self):
        import json

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            cfg = _cfg()
            cfg.save(p)
            raw = json.loads(p.read_text(encoding="utf-8"))
            raw.pop("popup_anchor", None)
            raw.pop("energy_anchor", None)
            raw["game_anchor"] = {"left": 1, "top": 2, "width": 3, "height": 4}
            p.write_text(json.dumps(raw), encoding="utf-8")
            loaded = AppConfig.load(p)
            self.assertEqual(loaded.popup_anchor, ROI(1, 2, 3, 4))
            self.assertEqual(loaded.energy_anchor, ROI(1, 2, 3, 4))

    def test_old_config_with_bait_roi_still_loads(self):
        import json

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(
                json.dumps(
                    {
                        "popup_roi": {"left": 1, "top": 2, "width": 30, "height": 40},
                        "bait_roi": {"left": 5, "top": 6, "width": 7, "height": 8},
                        "bait_anchor": {"left": 1, "top": 2, "width": 3, "height": 4},
                        "selected_bait_id": 3,
                    }
                ),
                encoding="utf-8",
            )
            loaded = AppConfig.load(p)
            self.assertEqual(loaded.popup_roi, ROI(1, 2, 30, 40))
            self.assertIsNone(loaded.energy_roi)
            self.assertIsNone(loaded.energy_anchor)
            self.assertEqual(loaded.selected_bait_id, 3)


class TitleFilterTests(unittest.TestCase):
    def test_own_window_excluded(self):
        from src.version import display_version
        self.assertFalse(is_game_title("FISHAO Star Tracker"))
        self.assertFalse(is_game_title(f"FISHAO Star Tracker {display_version()}"))
        self.assertFalse(is_game_title("FISHAO - FISHAO Star Tracker v1.0.0 Beta"))

    def test_game_titles_match(self):
        self.assertTrue(is_game_title("FISHAO - Reborn"))
        self.assertTrue(is_game_title("FISHAO - Something"))
        self.assertFalse(is_game_title("Notepad"))


if __name__ == "__main__":
    unittest.main()
