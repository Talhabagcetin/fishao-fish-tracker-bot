"""Decision helper: should spent energy be counted right now?"""
from __future__ import annotations


def should_count_energy(
    energy_selected: bool,
    user_paused: bool,
    selector_open: bool,
) -> bool:
    """Energy counting only needs an energy area; the catch box is irrelevant.

    Stops only on an explicit user Pause or while a selector/calibration overlay is open.
    """
    return bool(energy_selected) and not user_paused and not selector_open
