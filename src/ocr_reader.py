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
    """Ultra-fast offline OCR reader using batched rapidocr-onnxruntime recognition (~17ms)."""

    def __init__(self) -> None:
        self._engine = None

    def warmup(self) -> None:
        """Preload ONNX model on background thread so even the first catch takes ~17ms."""
        self._ensure_engine()
        dummy = np.zeros((32, 128, 3), dtype=np.uint8)
        self._engine.text_recognizer([dummy])

    def _ensure_engine(self) -> None:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR(use_angle_cls=False, use_text_det=False)

    def read_catch_info(
        self,
        name_bgr: Optional[np.ndarray],
        exp_bgr: Optional[np.ndarray],
    ) -> tuple[str, int]:
        """Read (fish_name, exp) in a single batched recognition call (~17ms)."""
        batch: list[np.ndarray] = []
        name_idx: Optional[int] = None
        exp_idx: Optional[int] = None

        if name_bgr is not None and name_bgr.size > 0:
            name_idx = len(batch)
            batch.append(name_bgr)
        if exp_bgr is not None and exp_bgr.size > 0:
            exp_idx = len(batch)
            batch.append(exp_bgr)

        if not batch:
            return "", 0

        self._ensure_engine()
        rec_res, _ = self._engine.text_recognizer(batch)

        name_lines: list[str] = []
        exp_lines: list[str] = []
        if rec_res:
            if name_idx is not None and name_idx < len(rec_res):
                name_lines.append(str(rec_res[name_idx][0]))
            if exp_idx is not None and exp_idx < len(rec_res):
                exp_lines.append(str(rec_res[exp_idx][0]))

        return parse_fish_name(name_lines), parse_exp(exp_lines)
