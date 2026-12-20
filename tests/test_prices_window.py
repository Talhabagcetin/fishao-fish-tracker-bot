import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest import mock

from src.config import AppConfig
from src.gear import GearCatalog
from src.overlay import PricesWindow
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
        self.pw = PricesWindow(
            self.root,
            self.config,
            self.gear,
            on_refresh=lambda: None,
            on_gear_change=self._on_gear_change,
        )
        self.addCleanup(self.pw.win.destroy)

    def _on_gear_change(self):
        self.changes += 1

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


if __name__ == "__main__":
    unittest.main()
