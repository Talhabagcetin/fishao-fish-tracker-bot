from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.catch_logic import resolve_catch, save_failed_crops
from src.config import DetectorConfig
from src.detector import CatchStateMachine, StarDetector, TrackerState, is_fishdex_button_visible
from src.gear import GearCatalog
from src.ocr_reader import CatchOCRResult
from src.ocr_reader import (
    FishOCRReader,
    _locate_bait_digits,
    get_official_star_rating,
    parse_bait_count,
    parse_exp,
    parse_fish_name,
    parse_fish_name_and_shiny,
)
from src.prices import FishPriceService, current_market_cycle_key
from src.session import BaitEnergyTracker, SessionTracker


def make_synthetic_stars(lit_count: int, width: int = 250, height: int = 50) -> np.ndarray:
    """Create a synthetic BGR image with `lit_count` gold stars on FISHAO's cream popup bg."""
    img = np.full((height, width, 3), (200, 235, 246), dtype=np.uint8)  # FISHAO cream BGR
    slot_w = width // 5
    gold_bgr = (30, 210, 250)   # Bright yellow/gold in BGR
    empty_bgr = (120, 140, 160)  # Muted brown-gray unlit star

    for i in range(5):
        cx = i * slot_w + slot_w // 2
        cy = height // 2
        color = gold_bgr if i < lit_count else empty_bgr
        cv2.circle(img, (cx, cy), min(slot_w, height) // 3, color, -1)
    return img


class TestStarDetector(unittest.TestCase):
    def setUp(self) -> None:
        self.detector = StarDetector(DetectorConfig())

    def test_detects_zero_to_five_stars_slots_mode(self) -> None:
        for expected in range(6):
            frame = make_synthetic_stars(expected)
            res = self.detector.detect(frame)
            self.assertEqual(res.stars, expected, f"Expected {expected}, got {res.stars}")

    def test_rejects_non_contiguous_noise(self) -> None:
        # Only slot 3 (index 2) has gold, slot 0 is dark -> should return 0
        img = np.full((50, 250, 3), (200, 235, 246), dtype=np.uint8)
        cv2.circle(img, (125, 25), 14, (30, 210, 250), -1)
        res = self.detector.detect(img)
        self.assertEqual(res.stars, 0)

    def test_rejects_solid_yellow_sand_or_map(self) -> None:
        # Solid yellow background (like beach/sand/map) must NOT trigger a fake 5-star catch
        sand = np.full((50, 250, 3), (40, 200, 240), dtype=np.uint8)
        self.assertEqual(self.detector.detect(sand).stars, 0)

    def test_fishdex_button_guard(self) -> None:
        green_btn = np.full((30, 120, 3), (40, 190, 80), dtype=np.uint8)
        water_bg = np.full((30, 120, 3), (200, 120, 20), dtype=np.uint8)
        self.assertTrue(is_fishdex_button_visible(green_btn))
        self.assertFalse(is_fishdex_button_visible(water_bg))

    def test_contours_mode(self) -> None:
        cfg = DetectorConfig(mode="contours")
        detector = StarDetector(cfg)
        for expected in range(6):
            frame = make_synthetic_stars(expected)
            res = detector.detect(frame)
            self.assertEqual(res.stars, expected)


class TestCatchStateMachine(unittest.TestCase):
    def test_sequential_animation_counted_once(self) -> None:
        sm = CatchStateMachine(settle_seconds=0.40, reset_seconds=0.50)

        # Idle frames
        self.assertIsNone(sm.update(0, now=0.0))
        # Star animation popping in: 1 -> 2 -> 3 -> 4
        self.assertIsNone(sm.update(1, now=1.0))
        self.assertIsNone(sm.update(2, now=1.1))
        self.assertIsNone(sm.update(3, now=1.2))
        self.assertIsNone(sm.update(4, now=1.3))
        # Not yet settled (only 0.2s elapsed since 1.3)
        self.assertIsNone(sm.update(4, now=1.5))
        # Settled at 1.75 (0.45s >= 0.40s) -> confirmed 4 stars!
        self.assertEqual(sm.update(4, now=1.75), 4)
        self.assertEqual(sm.state, TrackerState.RECORDED)

        # Popup stays open for 10 seconds -> must NOT double-count
        for t in (2.0, 3.0, 5.0, 10.0):
            self.assertIsNone(sm.update(4, now=t))

        # Popup disappears briefly (0.2s) then reappears -> still RECORDED
        self.assertIsNone(sm.update(0, now=10.5))
        self.assertIsNone(sm.update(4, now=10.7))
        self.assertEqual(sm.state, TrackerState.RECORDED)

        # Popup disappears continuously for >= 0.50s -> back to IDLE
        self.assertIsNone(sm.update(0, now=11.0))
        self.assertIsNone(sm.update(0, now=11.55))
        self.assertEqual(sm.state, TrackerState.IDLE)

        # Next catch (5 stars) is recorded cleanly
        self.assertIsNone(sm.update(5, now=12.0))
        self.assertEqual(sm.update(5, now=12.45), 5)

    def test_reset_with_popup_open_records_exactly_once(self) -> None:
        sm = CatchStateMachine(settle_seconds=0.40, reset_seconds=0.50)
        # Popup seen before ROI re-selection -> RECORDED (stale)
        sm.update(3, now=0.0)
        self.assertEqual(sm.update(3, now=0.5), 3)
        self.assertEqual(sm.state, TrackerState.RECORDED)
        # User re-selects the box: reset while the same popup is still open
        sm.reset()
        results = [sm.update(3, now=1.0 + 0.1 * i) for i in range(10)]
        self.assertEqual([r for r in results if r is not None], [3])

    def test_ultra_fast_popup_close_still_records_catch(self) -> None:
        sm = CatchStateMachine(
            settle_seconds=0.08,
            reset_seconds=0.08,
            min_presence_seconds=0.025,
        )
        # Popup appears for only 40ms (faster than settle_seconds=80ms) and closes
        self.assertIsNone(sm.update(3, now=1.000))
        self.assertIsNone(sm.update(3, now=1.020))
        self.assertIsNone(sm.update(3, now=1.035))
        # User closes popup at 1.040 -> confirmed immediately as 3 stars!
        self.assertEqual(sm.update(0, now=1.040), 3)
        self.assertEqual(sm.state, TrackerState.IDLE)

    def test_single_frame_glitch_is_ignored(self) -> None:
        sm = CatchStateMachine(
            settle_seconds=0.08,
            reset_seconds=0.08,
            min_presence_seconds=0.025,
        )
        self.assertIsNone(sm.update(2, now=1.000))
        # Disappears after 10ms (< 25ms) -> treated as flicker, ignored
        self.assertIsNone(sm.update(0, now=1.010))
        self.assertEqual(sm.state, TrackerState.IDLE)

    def test_ignore_current_calibration_popup(self) -> None:
        sm = CatchStateMachine(settle_seconds=0.08, reset_seconds=0.08, min_presence_seconds=0.025)
        sm.ignore_current_popup()
        # Calibration popup stays open -> MUST NOT be counted
        for t in (0.0, 0.1, 0.5, 2.0):
            self.assertIsNone(sm.update(3, now=t))
        # User closes calibration popup -> transitions to IDLE
        self.assertIsNone(sm.update(0, now=2.1))
        self.assertIsNone(sm.update(0, now=2.2))
        self.assertEqual(sm.state, TrackerState.IDLE)
        # Next real catch IS counted
        self.assertIsNone(sm.update(4, now=3.0))
        self.assertEqual(sm.update(4, now=3.1), 4)


class TestSeparateDiagnosticCaps(unittest.TestCase):
    def test_prefix_kinds_do_not_evict_each_other(self) -> None:
        img = np.full((4, 4, 3), 200, np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            save_failed_crops(out, [(img, img)], keep=20)
            for _ in range(15):
                save_failed_crops(out, [(img, img)], keep=20, prefix="noexp_")
            self.assertEqual(len(list(out.glob("noexp_*.png"))), 20)
            self.assertEqual(len([p for p in out.glob("*.png") if p.name[0].isdigit()]), 2)


class TestFirstPopupCounted(unittest.TestCase):
    def test_fresh_machine_counts_popup_already_on_screen(self) -> None:
        sm = CatchStateMachine(settle_seconds=0.08, reset_seconds=0.08, min_presence_seconds=0.025)
        self.assertIsNone(sm.update(3, now=0.0))
        self.assertEqual(sm.update(3, now=0.1), 3)
        self.assertIsNone(sm.update(3, now=0.5))


class TestConfirmPathFlag(unittest.TestCase):
    def test_settle_path_sets_flag_true(self) -> None:
        sm = CatchStateMachine(settle_seconds=0.1, reset_seconds=0.1, min_presence_seconds=0.025)
        sm.update(3, now=0.0)
        self.assertEqual(sm.update(3, now=0.2), 3)
        self.assertTrue(sm.last_confirm_settled)

    def test_fast_close_sets_flag_false(self) -> None:
        sm = CatchStateMachine(settle_seconds=0.5, reset_seconds=0.1, min_presence_seconds=0.025)
        sm.update(2, now=0.0)
        self.assertEqual(sm.update(0, now=0.05), 2)
        self.assertFalse(sm.last_confirm_settled)

    def test_flag_updates_between_catches(self) -> None:
        sm = CatchStateMachine(settle_seconds=0.1, reset_seconds=0.1, min_presence_seconds=0.025)
        sm.update(1, now=0.0)
        sm.update(1, now=0.2)
        self.assertTrue(sm.last_confirm_settled)
        sm.update(0, now=1.0)
        sm.update(0, now=1.2)
        sm.update(4, now=2.0)
        self.assertEqual(sm.update(0, now=2.05), 4)
        self.assertFalse(sm.last_confirm_settled)


class TestResolveCatch(unittest.TestCase):
    @staticmethod
    def _reader(verified_ids):
        def read(name, exp):
            ok = name is not None and id(name) in verified_ids
            return CatchOCRResult(
                fish_name="Goby" if ok else "", exp=10 if ok else 0, is_catch_popup=ok,
                official_stars=None,
            )
        return read

    def test_latest_preferred(self) -> None:
        a, b = np.zeros((2, 2, 3), np.uint8), np.ones((2, 2, 3), np.uint8)
        d = resolve_catch(3, [(a, a), (b, b)], self._reader({id(a), id(b)}), strong=False)
        self.assertTrue(d.record)
        self.assertEqual((d.fish_name, d.exp, d.stars), ("Goby", 10, 3))

    def test_falls_back_to_early(self) -> None:
        a, b = np.zeros((2, 2, 3), np.uint8), np.ones((2, 2, 3), np.uint8)
        d = resolve_catch(2, [(a, a), (b, b)], self._reader({id(b)}), strong=False)
        self.assertTrue(d.record)
        self.assertFalse(d.stars_only)

    def test_strong_failure_records_stars_only(self) -> None:
        a = np.zeros((2, 2, 3), np.uint8)
        d = resolve_catch(4, [(a, a), (a, a)], self._reader(set()), strong=True)
        self.assertTrue(d.record)
        self.assertTrue(d.stars_only)
        self.assertTrue(d.verification_failed)
        self.assertEqual((d.stars, d.fish_name, d.exp), (4, "", 0))

    def test_weak_failure_dropped(self) -> None:
        a = np.zeros((2, 2, 3), np.uint8)
        d = resolve_catch(4, [(a, a), (None, None)], self._reader(set()), strong=False)
        self.assertFalse(d.record)
        self.assertTrue(d.verification_failed)

    def test_save_failed_crops_keeps_newest_20(self) -> None:
        img = np.full((4, 4, 3), 200, np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "debug_failed"
            for _ in range(15):
                save_failed_crops(out, [(img, img), (img, img)], keep=20)
            self.assertLessEqual(len(list(out.glob("*.png"))), 20)
            self.assertGreater(len(list(out.glob("*.png"))), 0)


class TestSessionTracker(unittest.TestCase):
    def test_record_undo_adjust_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tracker = SessionTracker(sessions_dir=tmp)
            tracker.record_catch(3)
            tracker.record_catch(5)
            tracker.record_catch(5)
            self.assertEqual(tracker.total, 3)
            self.assertEqual(tracker.counts[5], 2)
            self.assertAlmostEqual(tracker.average_stars, 13 / 3)

            undone = tracker.undo_last()
            self.assertIsNotNone(undone)
            self.assertEqual(tracker.counts[5], 1)
            self.assertEqual(tracker.total, 2)

            tracker.adjust_count(1, 2)
            self.assertEqual(tracker.counts[1], 2)
            tracker.adjust_count(1, -1)
            self.assertEqual(tracker.counts[1], 1)

            json_path, csv_path = tracker.export_session()
            self.assertTrue(Path(json_path).exists())
            self.assertTrue(Path(csv_path).exists())

    def test_fish_name_and_exp_tracking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tracker = SessionTracker(sessions_dir=tmp)
            e1 = tracker.record_catch(1)
            tracker.update_event_ocr(e1.event_id, "Lemonpeel Angelfish", 10)
            e2 = tracker.record_catch(4)
            tracker.update_event_ocr(e2.event_id, "Lemonpeel Angelfish", 45)
            e3 = tracker.record_catch(2)
            tracker.update_event_ocr(e3.event_id, "Carp", 15)

            self.assertEqual(tracker.total_exp, 70)
            # Without bait/energy data, exp_per_cast falls back to total catches (70 / 3)
            self.assertAlmostEqual(tracker.exp_per_cast, 70 / 3)
            # With bait/energy spent (e.g. 5 casts), exp_per_cast = 70 / 5 = 14.0
            tracker.bait_tracker.energy_used = 5
            self.assertAlmostEqual(tracker.exp_per_cast, 14.0)

            summary = tracker.fish_summary()
            # Sorted by stars desc: 4★ first, then 2★, then 1★
            self.assertEqual(
                summary,
                [
                    ("Lemonpeel Angelfish", 4, 1, 45, False),
                    ("Carp", 2, 1, 15, False),
                    ("Lemonpeel Angelfish", 1, 1, 10, False),
                ],
            )


class TestBaitEnergyTracker(unittest.TestCase):
    def test_decrements_count_energy_and_increases_ignored(self) -> None:
        bt = BaitEnergyTracker(confirm_reads=2, min_cast_interval_s=1.2)
        # Initial baseline: 50 baits (requires 2 reads)
        self.assertEqual(bt.update(50, now=1.0), 0)
        self.assertEqual(bt.update(50, now=1.5), 0)
        self.assertEqual(bt.current_bait, 50)
        self.assertEqual(bt.energy_used, 0)

        # Single-frame OCR glitch (48) followed by 50 -> ignored!
        self.assertEqual(bt.update(48, now=2.0), 0)
        self.assertEqual(bt.update(50, now=2.5), 0)
        self.assertEqual(bt.energy_used, 0)

        # Anti-overcount: 2-frame upward OCR glitch (50 -> 51 -> 50) MUST NOT add fake +1 energy!
        self.assertEqual(bt.update(51, now=3.0), 0)
        self.assertEqual(bt.update(51, now=3.5), 0)
        self.assertEqual(bt.current_bait, 50)
        self.assertEqual(bt.update(50, now=4.0), 0)
        self.assertEqual(bt.update(50, now=4.5), 0)
        self.assertEqual(bt.energy_used, 0)

        # Anti-overcount: 2-frame mid-drop OCR glitch (50 -> 45, e.g. 8->3 misread) MUST NOT add +5!
        self.assertEqual(bt.update(45, now=5.0), 0)
        self.assertEqual(bt.update(45, now=5.5), 0)
        self.assertEqual(bt.current_bait, 50)
        self.assertEqual(bt.energy_used, 0)

        # Cast 1: 50 -> 49 (confirmed on 2nd read) => +1 energy
        self.assertEqual(bt.update(49, now=6.0), 0)
        self.assertEqual(bt.update(49, now=6.5), 1)
        self.assertEqual(bt.energy_used, 1)

        # Bought 100 more bait: 49 -> 149 (3 stable reads) => IGNORED (energy stays 1, baseline becomes 149)
        self.assertEqual(bt.update(149, now=7.0), 0)
        self.assertEqual(bt.update(149, now=7.5), 0)
        self.assertEqual(bt.update(149, now=8.0), 0)
        self.assertEqual(bt.current_bait, 149)
        self.assertEqual(bt.energy_used, 1)

        # Cast 2 after buying bait: 149 -> 148 => +1 energy (total 2)
        self.assertEqual(bt.update(148, now=9.0), 0)
        self.assertEqual(bt.update(148, now=9.5), 1)
        self.assertEqual(bt.energy_used, 2)

        # Switched to a smaller bait stack: 148 -> 20 (3 stable reads) => IGNORED!
        self.assertEqual(bt.update(20, now=10.0), 0)
        self.assertEqual(bt.update(20, now=10.5), 0)
        self.assertEqual(bt.update(20, now=11.0), 0)
        self.assertEqual(bt.current_bait, 20)
        self.assertEqual(bt.energy_used, 2)

    def _confirmed(self, bt: BaitEnergyTracker, val: int, t: float, n: int, dt: float = 0.3) -> int:
        """Feed `n` identical reads spaced `dt` apart; return total energy added."""
        return sum(bt.update(val, now=t + i * dt) for i in range(n))

    def test_sustained_2_to_9_drop_resyncs_with_single_energy(self) -> None:
        bt = BaitEnergyTracker()
        self._confirmed(bt, 50, 1.0, 3)
        # One cast was missed (icon covered): real count is 48 and stays 48
        added = self._confirmed(bt, 48, 10.0, 12)
        self.assertEqual(added, 1)  # strictly +1, never +2
        self.assertEqual(bt.current_bait, 48)
        self.assertEqual(bt.energy_used, 1)
        # Deadlock fix: the next cast (47) now counts
        self.assertEqual(self._confirmed(bt, 47, 20.0, 3), 1)
        self.assertEqual(bt.energy_used, 2)

    def test_short_glitches_and_flickers_still_ignored(self) -> None:
        # 83 <-> 84 flicker (upward +1) never adds energy
        bt = BaitEnergyTracker()
        self._confirmed(bt, 83, 1.0, 3)
        for i, v in enumerate([84, 84, 83, 83, 84, 84, 83, 83]):
            self.assertEqual(bt.update(v, now=5.0 + i * 0.3), 0)
        # Glitch 88 -> 83 for only 2..5 reads
        bt = BaitEnergyTracker()
        self._confirmed(bt, 88, 1.0, 3)
        self.assertEqual(self._confirmed(bt, 83, 5.0, 5), 0)
        self.assertEqual(self._confirmed(bt, 88, 7.0, 3), 0)
        self.assertEqual((bt.current_bait, bt.energy_used), (88, 0))
        # A None read breaks the sustained run
        bt = BaitEnergyTracker()
        self._confirmed(bt, 50, 1.0, 3)
        self._confirmed(bt, 48, 5.0, 5)
        bt.update(None, now=7.0)
        self.assertEqual(self._confirmed(bt, 48, 8.0, 5), 0)

    def test_purchase_and_switch_still_zero_energy(self) -> None:
        bt = BaitEnergyTracker()
        self._confirmed(bt, 50, 1.0, 3)
        self.assertEqual(self._confirmed(bt, 150, 5.0, 10), 0)
        self.assertEqual(bt.current_bait, 150)
        self.assertEqual(self._confirmed(bt, 20, 20.0, 10), 0)
        self.assertEqual((bt.current_bait, bt.energy_used), (20, 0))

    def test_cooldown_rejected_drop_is_counted_after_cooldown(self) -> None:
        bt = BaitEnergyTracker(min_cast_interval_s=1.2)
        self._confirmed(bt, 50, 1.0, 3)
        self.assertEqual(self._confirmed(bt, 49, 5.0, 2), 1)  # counted at t=5.3
        # Next cast 0.6s later: rejected by cooldown, baseline kept
        self.assertEqual(bt.update(48, now=5.6), 0)
        self.assertEqual(bt.update(48, now=5.9), 0)
        self.assertEqual(bt.current_bait, 49)
        # Cached/confirm reads keep coming; counted once the cooldown is over
        self.assertEqual(bt.update(48, now=6.2), 0)
        self.assertEqual(bt.update(48, now=6.6), 1)
        self.assertEqual((bt.current_bait, bt.energy_used), (48, 2))

    def test_parse_bait_count(self) -> None:
        self.assertEqual(parse_bait_count(["86"]), 86)
        self.assertEqual(parse_bait_count(["x42"]), 42)
        self.assertEqual(parse_bait_count(["1,250"]), 1250)
        self.assertEqual(parse_bait_count(["1O"]), 10)
        self.assertIsNone(parse_bait_count(["O"]))
        self.assertIsNone(parse_bait_count(["no digits"]))


def make_bait_icon(text: str, scale: float = 0.8) -> np.ndarray:
    """91x102 mid-gray bait icon with white digits and a black outline (FISHAO counter style)."""
    img = np.full((102, 91, 3), 60, np.uint8)
    cv2.putText(img, text, (30, 95), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5)
    cv2.putText(img, text, (30, 95), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)
    return img


def make_badge_icon(text: str, scale: float = 0.8) -> np.ndarray:
    """91x102 icon with white digits (no outline) on an orange-red rounded badge."""
    img = np.full((102, 91, 3), 60, np.uint8)
    cv2.rectangle(img, (20, 62), (84, 100), (40, 70, 225), -1)
    cv2.rectangle(img, (20, 62), (84, 100), (30, 50, 170), 1)
    cv2.putText(img, text, (28, 91), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)
    return img


class TestBaitCountReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = FishOCRReader()
        cls.reader.warmup()

    def test_reads_1_2_3_digit_counts_from_icon(self) -> None:
        for text in ["8", "47", "100", "10", "99", "999"]:
            with self.subTest(text=text):
                self.assertEqual(self.reader.read_bait_count(make_bait_icon(text)), int(text))

    def test_reads_white_digits_on_red_badge(self) -> None:
        for text in ["8", "77", "477", "100"]:
            with self.subTest(text=text):
                img = make_badge_icon(text)
                self.assertIsNotNone(_locate_bait_digits(img))
                self.assertEqual(self.reader.read_bait_count(img), int(text))

    def test_real_fixture_477(self) -> None:
        path = Path(__file__).parent / "fixtures" / "bait_477_real.png"
        img = cv2.imread(str(path))
        self.assertIsNotNone(img)
        self.assertIsNotNone(_locate_bait_digits(img))
        self.assertEqual(self.reader.read_bait_count(img), 477)

    def test_det_limits_restored_after_read(self) -> None:
        op = self.reader._engine.text_detector.preprocess_op[0]
        before = (op.limit_type, op.limit_side_len)
        # Non-white digits skip the locator and force the small-limit DBNet fallback
        img = np.full((102, 91, 3), 60, np.uint8)
        cv2.putText(img, "47", (30, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(img, "47", (30, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 2)
        self.assertEqual(self.reader.read_bait_count(img), 47)
        self.assertEqual((op.limit_type, op.limit_side_len), before)

    def test_empty_icon_returns_none(self) -> None:
        self.assertIsNone(self.reader.read_bait_count(np.full((102, 91, 3), 60, np.uint8)))


class TestOCRParsers(unittest.TestCase):
    def test_parse_fish_name(self) -> None:
        self.assertEqual(
            parse_fish_name([" Lemonpeel Angelfish CAUGHT!"]),
            "Lemonpeel Angelfish",
        )
        self.assertEqual(parse_fish_name(["Red", "Snapper CAUGHT"]), "Red Snapper")
        # Leading OCR noise from popup border/sparkle artifacts (+ FishDex typo snap!)
        self.assertEqual(parse_fish_name(["+Red-stiped Goby CAUGHT!"]), "Red-striped Goby")
        self.assertEqual(
            parse_fish_name(["1sLemonpeel Angelfish CAUGHT!"]),
            "Lemonpeel Angelfish",
        )
        self.assertEqual(
            parse_fish_name(["t* Blue-Green Chromis CAUGHT!"]),
            "Blue-Green Chromis",
        )
        self.assertEqual(parse_fish_name(["t*Red-stiped Goby CAUGHT!"]), "Red-striped Goby")
        # Glued CAUGHT, trailing junk after CAUGHT, missing word space, or OCR typos in CAUGHT
        self.assertEqual(parse_fish_name(["CarpCAUGHT!"]), "Carp")
        self.assertEqual(parse_fish_name(["Red-striped Goby CAUGHT! x"]), "Red-striped Goby")
        self.assertEqual(parse_fish_name(["Red-stripedGoby CAUGHT!"]), "Red-striped Goby")
        self.assertEqual(parse_fish_name(["Blue-Green Chromis CAUGHI!"]), "Blue-Green Chromis")
        self.assertEqual(parse_fish_name(["Lemonpeel Angelfish CAUGNT"]), "Lemonpeel Angelfish")
        # Turkish suffix + tiny 2-char noise rejection
        self.assertEqual(parse_fish_name(["Sazan YAKALANDI!"]), "Sazan")
        self.assertEqual(parse_fish_name(["ML"]), "")
        # Official FISHAO FishDex dictionary snap fixes 1-2 letter OCR typos (EN & TR)
        self.assertEqual(parse_fish_name(["Chinese Fdlse Gudgeon CAUGHT!"]), "Chinese False Gudgeon")
        self.assertEqual(parse_fish_name(["Achlles Tang CAUGHT!"]), "Achilles Tang")
        self.assertEqual(parse_fish_name(["Lemonpeel Anglfish CAUGHT!"]), "Lemonpeel Angelfish")
        self.assertEqual(parse_fish_name(["Red-stripedCoby CAUGHT!"]), "Red-striped Goby")
        self.assertEqual(
            parse_fish_name(["Limon Kabuklu Melek Baligi YAKALANDI!"]),
            "Limon Kabuklu Melek Balığı",
        )
        # Official FishDex star ratings (fixes animated star miscounts like 4★ -> 3★)
        self.assertEqual(get_official_star_rating("Longhorn Cowfish"), 4)
        self.assertEqual(get_official_star_rating("Humpback Batfish"), 4)
        self.assertEqual(get_official_star_rating("Lemonpeel Angelfish"), 1)
        self.assertEqual(get_official_star_rating("Limon Kabuklu Melek Balığı"), 1)

    def test_shiny_fish_detection_and_3x_value(self) -> None:
        self.assertEqual(
            parse_fish_name_and_shiny(["SHINY bluegill CAUGHT!"]),
            ("Bluegill", True),
        )
        self.assertEqual(
            parse_fish_name_and_shiny(["SHINYBluegill CAUGHT!"]),
            ("Bluegill", True),
        )
        self.assertEqual(
            parse_fish_name_and_shiny(["Shiny Lemonpeel Angelfish CAUGHT!"]),
            ("Lemonpeel Angelfish", True),
        )
        self.assertEqual(
            parse_fish_name_and_shiny(["Parlak Pirana Balığı YAKALANDI!"]),
            ("Pirana Balığı", True),
        )
        self.assertEqual(
            parse_fish_name_and_shiny(["Parlak Hani Balığı YAKALANDI!"]),
            ("Parlak Hani Balığı", False),
        )
        self.assertEqual(
            parse_fish_name_and_shiny(["Piranha CAUGHT!"]),
            ("Piranha", False),
        )

        with tempfile.TemporaryDirectory() as tmp:
            svc = FishPriceService(cache_path=Path(tmp) / "prices_cache.json")
            base_p = svc.get_price("Piranha")
            self.assertIsNotNone(base_p)
            tracker = SessionTracker(sessions_dir=tmp)
            tracker.record_catch(4, fish_name="Piranha", exp=150, is_shiny=True)
            cur, mn, mx = tracker.compute_value_totals(svc)
            self.assertEqual(cur, base_p.current * 3)
            self.assertEqual(mn, base_p.price_min * 3)
            self.assertEqual(mx, base_p.price_max * 3)

    def test_parse_exp_ignores_cm(self) -> None:
        self.assertEqual(parse_exp(["You've gained", "10exp"]), 10)
        self.assertEqual(parse_exp(["9 cm", "You've gained", "25 exp"]), 25)
        self.assertEqual(parse_exp(["9 cm"]), 0)
        self.assertEqual(parse_exp(["1,250 EXP"]), 1250)
        # Standalone number in isolated EXP crop & OCR typos in "exp"
        self.assertEqual(parse_exp(["42"]), 42)
        self.assertEqual(parse_exp(["18 eyp"]), 18)


class TestGearCatalog(unittest.TestCase):
    def test_cost_per_cast_and_net_profit(self) -> None:
        catalog = GearCatalog()
        # Only FB-purchasable rods/baits + free starter (Bamboo rod / Hook)
        self.assertTrue(all(r.price_fb > 0 or r.item_id == 1 for r in catalog.rods))
        self.assertTrue(all(b.price_fb > 0 or b.item_id == 1 for b in catalog.baits))
        self.assertEqual(len(catalog.energy_packs), 6)

        # Simple rod (99/100 = 0.99) + Cherry (79/40 = 1.975) + 100 Energy (525/100 = 5.25) = 8.215 FB/cast
        bd = catalog.cost_breakdown(rod_id=2, bait_id=2, energy_id="e100")
        self.assertAlmostEqual(bd.per_cast, 0.99 + 1.975 + 5.25, places=3)

        profit = catalog.session_profit(
            total_value_fb=200, casts=10, rod_id=2, bait_id=2, energy_id="e100"
        )
        self.assertAlmostEqual(profit.total_cost_fb, 82.15, places=2)
        self.assertAlmostEqual(profit.net_profit_fb, 117.85, places=2)


class TestFishPriceService(unittest.TestCase):
    def test_catalog_lookup_en_and_tr_and_totals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = FishPriceService(cache_path=Path(tmp) / "prices_cache.json")
            p_en = svc.get_price("Piranha")
            p_tr = svc.get_price("Pirana Balığı")
            self.assertIsNotNone(p_en)
            self.assertIsNotNone(p_tr)
            self.assertEqual(p_en.fish_id, 14)
            self.assertEqual(p_tr.fish_id, 14)
            self.assertEqual(p_en.price_min, 86)
            self.assertEqual(p_en.price_max, 140)

            tracker = SessionTracker(sessions_dir=tmp)
            tracker.record_catch(4, fish_name="Piranha", exp=100)
            tracker.record_catch(4, fish_name="Piranha", exp=100)
            cur, mn, mx = tracker.compute_value_totals(svc)
            self.assertGreater(cur, 0)
            self.assertEqual(mn, 172)
            self.assertEqual(mx, 280)

    def test_market_cycle_resets_at_00_05_utc(self) -> None:
        from datetime import datetime, timezone

        before_reset = datetime(2026, 12, 15, 0, 4, tzinfo=timezone.utc)   # 03:04 TR
        at_reset = datetime(2026, 12, 15, 0, 5, tzinfo=timezone.utc)       # 03:05 TR
        after_reset = datetime(2026, 12, 15, 14, 0, tzinfo=timezone.utc)

        self.assertEqual(current_market_cycle_key(before_reset), "2026-12-14@00:05Z")
        self.assertEqual(current_market_cycle_key(at_reset), "2026-12-15@00:05Z")
        self.assertEqual(current_market_cycle_key(after_reset), "2026-12-15@00:05Z")


if __name__ == "__main__":
    unittest.main()
