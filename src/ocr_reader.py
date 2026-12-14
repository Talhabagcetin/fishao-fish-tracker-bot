from __future__ import annotations

import re
from typing import Optional

import numpy as np

# Matches e.g. "10 exp", "10exp", "1,250 XP", "+25 exp"
_EXP_PATTERN = re.compile(r"\+?\s*(\d[\d,\.]*)\s*(?:exp|xp)\b", re.IGNORECASE)
_CM_PATTERN = re.compile(r"\bcm\b", re.IGNORECASE)
# Matches "CAUGHT!", "CAUGHT", glued "GobyCAUGHT!", trailing junk "CAUGHT! x",
# and common OCR typos like "CAUGHI", "CAUGNT", "CAUCHT", "GAUGHT"
_CAUGHT_SUFFIX_PATTERN = re.compile(
    r"\s*(?:[cg]au(?:gh|gn|gm|ch|g)[ti1l]?|caught).*$",
    re.IGNORECASE,
)
_LEADING_NON_ALPHA_PATTERN = re.compile(r"^[^A-Za-z]+")
# Strips short lowercase/digit/symbol OCR artifacts right before a Capitalized fish name
# e.g. "1sLemonpeel Angelfish", "t* Blue-Green Chromis", "t*Red-stiped Goby"
_LEADING_ARTIFACT_PATTERN = re.compile(r"^[a-z0-9\W]{1,6}(?=[A-Z][a-z])")
_DIGITS_ONLY_PATTERN = re.compile(r"^\+?\s*(\d[\d,\.]*)\s*$")


def parse_fish_name(texts: list[str]) -> str:
    """Extract clean fish name from FISHAO title OCR lines (e.g. 'Lemonpeel Angelfish CAUGHT!')."""
    if not texts:
        return ""
    joined = " ".join(t.strip() for t in texts if t and t.strip())
    joined = re.sub(r"\s+", " ", joined).strip()
    cleaned = _CAUGHT_SUFFIX_PATTERN.sub("", joined).strip(" -:!|+*")
    cleaned = _LEADING_ARTIFACT_PATTERN.sub("", cleaned)
    cleaned = _LEADING_NON_ALPHA_PATTERN.sub("", cleaned)
    return cleaned.strip(" -:!|+*")


def parse_exp(texts: list[str]) -> int:
    """Extract integer EXP from FISHAO EXP OCR lines, strictly ignoring 'cm' measurements."""
    if not texts:
        return 0

    filtered = [t.strip() for t in texts if t and t.strip() and not _CM_PATTERN.search(t)]
    if not filtered:
        return 0

    # 1. Prefer explicit "<number> exp" match
    for line in filtered:
        m = _EXP_PATTERN.search(line)
        if m:
            return _to_int(m.group(1))

    joined = " ".join(filtered)
    m = _EXP_PATTERN.search(joined)
    if m:
        return _to_int(m.group(1))

    # 2. Fallback: if "gained" is present and another line is a standalone number (no "cm")
    if any("gain" in line.lower() for line in filtered):
        for line in filtered:
            dm = _DIGITS_ONLY_PATTERN.match(line)
            if dm:
                return _to_int(dm.group(1))

    return 0


def _to_int(raw_num: str) -> int:
    digits = re.sub(r"[^\d]", "", raw_num)
    return int(digits) if digits else 0


class FishOCRReader:
    """Lazy-initialized offline OCR reader using rapidocr-onnxruntime."""

    def __init__(self) -> None:
        self._engine = None

    def _ensure_engine(self) -> None:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()

    def _ocr_lines(self, bgr: Optional[np.ndarray]) -> list[str]:
        if bgr is None or bgr.size == 0:
            return []
        self._ensure_engine()
        result, _ = self._engine(bgr)
        if not result:
            return []
        return [str(item[1]) for item in result if len(item) >= 2 and item[1]]

    def read_catch_info(
        self,
        name_bgr: Optional[np.ndarray],
        exp_bgr: Optional[np.ndarray],
    ) -> tuple[str, int]:
        """Read (fish_name, exp) from cropped name and EXP images."""
        name_lines = self._ocr_lines(name_bgr)
        exp_lines = self._ocr_lines(exp_bgr)
        return parse_fish_name(name_lines), parse_exp(exp_lines)
