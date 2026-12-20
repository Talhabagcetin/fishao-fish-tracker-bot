import unittest

from src.energy_counting import should_count_energy


class EnergyCountingTests(unittest.TestCase):
    def test_energy_selected_without_catch_box_counts(self):
        self.assertTrue(should_count_energy(True, False, False))

    def test_user_paused_does_not_count(self):
        self.assertFalse(should_count_energy(True, True, False))

    def test_selector_open_does_not_count(self):
        self.assertFalse(should_count_energy(True, False, True))

    def test_no_energy_area_does_not_count(self):
        self.assertFalse(should_count_energy(False, False, False))


if __name__ == "__main__":
    unittest.main()
