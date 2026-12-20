from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

CropPair = tuple[Optional[np.ndarray], Optional[np.ndarray]]


@dataclass
class CatchDecision:
    """Outcome of verifying a confirmed catch against its name/EXP crops."""

    record: bool
    stars: int = 0
    fish_name: str = ""
    exp: int = 0
    is_shiny: bool = False
    stars_only: bool = False
    verification_failed: bool = False
    raw_name: str = ""
    raw_exp: str = ""
    official_stars: Optional[int] = None
    name_changed: bool = False
    rating_mismatch: bool = False


def _call_read(read_fn, name_frame, exp_frame, stars):
    """Pass the detected stars to readers that accept them (backward compatible with 2-arg fns)."""
    try:
        import inspect

        if "stars" in inspect.signature(read_fn).parameters:
            return read_fn(name_frame, exp_frame, stars=stars)
    except (TypeError, ValueError):
        pass
    return read_fn(name_frame, exp_frame)


def resolve_catch(
    stars: int,
    crop_pairs: Sequence[CropPair],
    read_fn: Callable[[Optional[np.ndarray], Optional[np.ndarray]], object],
    strong: bool,
) -> CatchDecision:
    """Try each (name, exp) crop pair in order (latest first, then early).

    The first pair that OCR-verifies as a catch popup wins. If none verifies, the catch is
    recorded stars-only when `strong` (settled + guard passed), otherwise dropped.
    """
    for name_frame, exp_frame in crop_pairs:
        if name_frame is None and exp_frame is None:
            continue
        res = _call_read(read_fn, name_frame, exp_frame, stars)
        if getattr(res, "is_catch_popup", False):
            official = getattr(res, "official_stars", None)
            # An exact FishDex name is trusted: its official rating corrects star-color misdetections.
            # A fuzzy-snapped name may be wrong, so the detected stars (popup pixels) are kept.
            valid = stars in (1, 2, 3, 4, 5)
            exact = bool(getattr(res, "name_exact", False))
            use_official = official is not None and (exact or not valid)
            return CatchDecision(
                record=True,
                stars=official if use_official else stars,
                raw_name=getattr(res, "raw_name", "") or "",
                raw_exp=str(getattr(res, "raw_exp", "") or ""),
                official_stars=official,
                name_changed=bool(getattr(res, "name_changed", False)),
                rating_mismatch=bool(valid and official is not None and official != stars),
                fish_name=res.fish_name,
                exp=res.exp,
                is_shiny=res.is_shiny,
            )
    if strong:
        return CatchDecision(record=True, stars=stars, stars_only=True, verification_failed=True)
    return CatchDecision(record=False, verification_failed=True)


def _kind_files(out_dir: Path, prefix: str) -> list:
    """PNG files of one kind: `prefix`-named ones, or (prefix '') the timestamp-named legacy ones."""
    if prefix:
        return list(out_dir.glob(f"{prefix}*.png"))
    return [p for p in out_dir.glob("*.png") if p.name[:1].isdigit()]


def save_failed_crops(
    out_dir: Path,
    crop_pairs: Sequence[CropPair],
    keep: int = 20,
    now: Optional[float] = None,
    prefix: str = "",
) -> None:
    """Save failing OCR crops as PNGs for tuning, keeping only the newest `keep` files. Never raises."""
    try:
        from .imageio import imwrite_unicode

        out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"_{int((time.time() % 1) * 1000):03d}"
        for idx, (name_frame, exp_frame) in enumerate(crop_pairs):
            for label, img in (("name", name_frame), ("exp", exp_frame)):
                if img is not None and getattr(img, "size", 0) > 0:
                    imwrite_unicode(out_dir / f"{prefix}{ts}_{idx}_{label}.png", img)
        files = sorted(_kind_files(out_dir, prefix), key=lambda p: (p.stat().st_mtime, p.name))
        for old in files[: max(0, len(files) - keep)]:
            try:
                old.unlink()
            except OSError:
                pass
    except Exception:
        pass
