import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest import mock

from src.config import AppConfig
from src.gear import GearCatalog
from src.overlay import PricesWindow, StarTrackerOverlay
from src.prices import FishPriceService


class PricesWindowComboTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.root = tk.Tk()
        except tk.TclError as exc:
            raise unittest.SkipTest(f"no display: {exc}")
        cls.root.withdraw()

    @classmethod
    def tearDownClass(cls):
        cls.root.destroy()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.config = AppConfig()
        # Never touch the real user config file.
        patcher = mock.patch.object(AppConfig, "save", lambda self_, *a, **k: None)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._tmp.cleanup)
        self.gear = GearCatalog()
        self.prices = FishPriceService(cache_path=tmp / "prices_cache.json")
        self.changes = 0
        self.bounds_requests = 0
        self.pw = PricesWindow(
            self.root,
            self.config,
            self.gear,
            on_refresh=lambda: None,
            on_gear_change=self._on_gear_change,
            on_refresh_bounds=self._on_refresh_bounds,
        )
        self.addCleanup(self.pw.win.destroy)

    def _on_gear_change(self):
        self.changes += 1

    def _on_refresh_bounds(self):
        self.bounds_requests += 1

    def _update(self):
        self.pw.update_view([], self.prices, 0, 0, 0, 10)

    def _cost(self):
        return self.gear.cost_breakdown(
            self.config.selected_rod_id, self.config.selected_bait_id, self.config.selected_energy_id
        ).per_cast

    def test_all_combos_filled_in_both_languages(self):
        for lang in ("tr", "en"):
            with self.subTest(lang=lang):
                self.config.language = lang
                self._update()
                for name, cb in (("rod", self.pw.cb_rod), ("bait", self.pw.cb_bait), ("energy", self.pw.cb_energy)):
                    self.assertTrue(cb.cget("values"), f"{name} combo has no values ({lang})")
                    self.assertTrue(cb.get(), f"{name} combo has no selection ({lang})")

    def test_choosing_energy_pack_changes_config_and_cost(self):
        self.config.language = "en"
        self._update()
        base_cost = self._cost()
        self.assertEqual(self.config.selected_energy_id, "free")
        pack = self.gear.get_energy("e5")
        label = next(k for k, v in self.pw._energy_label_to_id.items() if v == "e5")
        self.pw.cb_energy.set(label)
        self.pw._on_combo_selected()
        self.assertEqual(self.config.selected_energy_id, "e5")
        self.assertAlmostEqual(self._cost(), base_cost + pack.cost_per_cast)
        self.assertGreater(self._cost(), base_cost)
        self.assertEqual(self.changes, 1)
        self._update()
        self.assertIn(f"{self._cost():.2f}", self.pw.lbl_cost_per_cast.cget("text"))

    def _text(self):
        return str(self.pw.btn_bounds.cget("text"))

    def test_bounds_button_works_and_ignores_clicks_while_busy(self):
        self.config.language = "tr"
        self._update()
        self.assertEqual(self._text(), "↻ Min/Max Güncelle")
        self.pw.btn_bounds.invoke()
        self.pw._on_bounds_clicked()
        self.assertEqual(self.bounds_requests, 1)
        self.assertEqual(self._text(), "Güncelleniyor…")
        self._update()  # a live UI refresh must not reset the busy state
        self.assertEqual(self._text(), "Güncelleniyor…")
        # independent of the daily price button
        self.assertEqual(str(self.pw.btn_refresh.cget("state")), "normal")

    def test_bounds_result_texts(self):
        cases = {
            "tr": ("✓ 16 balık değişti", "✓ Min/Max güncel", "✗ Bağlantı hatası"),
            "en": ("✓ 16 fish changed", "✓ Min/Max up to date", "✗ Connection error"),
        }
        for lang, (changed, same, fail) in cases.items():
            self.config.language = lang
            for args, expected in (((True, 16), changed), ((True, 0), same), ((False, 16), fail)):
                with self.subTest(lang=lang, args=args):
                    self.pw.show_bounds_result(*args)
                    self.assertEqual(self._text(), expected)
                    self.pw._reset_bounds_button()
                    self.assertEqual(str(self.pw.btn_bounds.cget("state")), "normal")

    def test_bounds_button_hidden_in_mini_mode_and_restored(self):
        def order():
            return self.pw.btn_mini.master.pack_slaves()

        before = order()
        self.pw._toggle_mini_mode()
        self.assertNotIn(self.pw.btn_bounds, order())
        self.pw.show_bounds_result(True, 1)  # a result arriving in mini mode is harmless
        self.assertNotIn(self.pw.btn_bounds, order())
        self.pw._toggle_mini_mode()
        self.assertEqual(order(), before)

    def test_bounds_result_after_close_does_not_raise(self):
        self.pw.on_refresh_bounds()
        pw = PricesWindow(self.root, self.config, self.gear, lambda: None, lambda: None)
        pw._on_bounds_clicked()  # no callback given: ignored
        self.assertEqual(pw._bounds_state, "idle")
        pw.show_bounds_result(True, 1)
        pw.win.destroy()
        pw.show_bounds_result(True, 1)
        pw._reset_bounds_button()


class OverlayBoundsHandOverTests(unittest.TestCase):
    """The worker callback only queues work for the Tk thread."""

    def test_hand_over(self):
        app = mock.Mock()
        app.price_service.bounds_changed_count = 3
        StarTrackerOverlay._manual_refresh_bounds(app)
        done = app.price_service.refresh_bounds_async.call_args.kwargs["on_done"]
        done(True)
        app._on_manual_bounds_done.assert_not_called()
        app.root.after.call_args.args[1]()
        app._on_manual_bounds_done.assert_called_once_with(True)

        app._prices_win.is_open.return_value = True
        StarTrackerOverlay._on_manual_bounds_done(app, True)
        app._prices_win.show_bounds_result.assert_called_once_with(True, 3)
        app._ui_dirty.set.assert_called()


if __name__ == "__main__":
    unittest.main()
