from __future__ import annotations

import difflib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_FISHDEX_PATHS = [_DATA_DIR / "fishdex.json", _DATA_DIR / "fishdex_tr.json"]
_FISHDEX_RATINGS_PATH = _DATA_DIR / "fishdex_ratings.json"
_FISHDEX_NAMES: list[str] = []
_FISHDEX_BY_LOWER: dict[str, str] = {}
_FISHDEX_LOWERS: list[str] = []
_FISHDEX_RATINGS: dict[str, int] = {}


def _load_fishdex() -> None:
    if _FISHDEX_NAMES:
        return
    for path in _FISHDEX_PATHS:
        if not path.exists():
            continue
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                for entry in loaded:
                    if isinstance(entry, str) and entry.strip():
                        clean = entry.strip()
                        low = clean.lower()
                        if low not in _FISHDEX_BY_LOWER:
                            _FISHDEX_NAMES.append(clean)
                            _FISHDEX_BY_LOWER[low] = clean
        except (OSError, json.JSONDecodeError):
            pass
    _FISHDEX_LOWERS.extend(_FISHDEX_BY_LOWER.keys())

    if _FISHDEX_RATINGS_PATH.exists():
        try:
            raw_ratings = json.loads(_FISHDEX_RATINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(raw_ratings, dict):
                for name, rating in raw_ratings.items():
                    if isinstance(name, str) and isinstance(rating, int) and 1 <= rating <= 5:
                        _FISHDEX_RATINGS[name.strip().lower()] = rating
        except (OSError, json.JSONDecodeError):
            pass


def get_official_star_rating(fish_name: str) -> Optional[int]:
    """Return the exact official FISHAO 1-5 star rating for a known fish name, or None."""
    if not fish_name:
        return None
    _load_fishdex()
    return _FISHDEX_RATINGS.get(fish_name.strip().lower())


def snap_to_fishdex(name: str, cutoff: float = 0.78) -> str:
    """Snap a cleaned OCR fish name to the exact official FISHAO FishDex spelling."""
    if not name:
        return ""
    _load_fishdex()
    if not _FISHDEX_LOWERS:
        return name
    lower = name.lower()
    if lower in _FISHDEX_BY_LOWER:
        return _FISHDEX_BY_LOWER[lower]
    matches = difflib.get_close_matches(lower, _FISHDEX_LOWERS, n=1, cutoff=cutoff)
    if matches:
        return _FISHDEX_BY_LOWER[matches[0]]
    return name

# Matches e.g. "10 exp", "10exp", "1,250 XP", "+25 exp", and minor OCR typos ("10 eyp", "10 ep", "10 ex")
_EXP_PATTERN = re.compile(r"\+?\s*(\d[\d,\.]*)\s*(?:exp|xp|eyp|ekp|ep|ex)\b", re.IGNORECASE)
_CM_PATTERN = re.compile(r"\bcm\b", re.IGNORECASE)
# Matches English "CAUGHT!" / OCR typos and Turkish "YAKALANDI!" / "AKALANDI" + trailing junk
_CAUGHT_SUFFIX_PATTERN = re.compile(
    r"\s*(?:[cg]au(?:gh|gn|gm|ch|g)[ti1l]?|caught|y?akaland[iı1l]?).*$",
    re.IGNORECASE,
)
_CAUGHT_KEYWORD_PATTERN = re.compile(
    r"(?:[cg]au(?:gh|gn|gm|ch|g)[ti1l]?|caught|y?akaland[iı1l]?)",
    re.IGNORECASE,
)


@dataclass
class CatchOCRResult:
    fish_name: str
    exp: int
    is_catch_popup: bool
    official_stars: Optional[int] = None
    is_shiny: bool = False


_LEADING_NON_ALPHA_PATTERN = re.compile(r"^[^A-Za-zÇĞİÖŞÜçğıöşü]+")
# Strips short lowercase/digit/symbol OCR artifacts right before a Capitalized fish name
# e.g. "1sLemonpeel Angelfish", "t* Blue-Green Chromis", "t*Red-stiped Goby"
_LEADING_ARTIFACT_PATTERN = re.compile(r"^[a-z0-9\W]{1,6}(?=[A-ZÇĞİÖŞÜ][a-zçğıöşü])")
_SHINY_PREFIX_PATTERN = re.compile(
    r"^(?:sh[i1l]n+[yv]|parlak)(?:[\s\-:!]+|(?=[A-ZÇĞİÖŞÜa-zçğıöşü]))",
    re.IGNORECASE,
)
_MISSING_SPACE_PATTERN = re.compile(r"([a-zçğıöşü])([A-ZÇĞİÖŞÜ])")
_DIGITS_ONLY_PATTERN = re.compile(r"^\+?\s*(\d[\d,\.]*)\s*$")


def parse_fish_name_and_shiny(texts: list[str]) -> tuple[str, bool]:
    """Extract (clean_base_fish_name, is_shiny) from FISHAO title OCR lines."""
    if not texts:
        return "", False
    joined = " ".join(t.strip() for t in texts if t and t.strip())
    joined = re.sub(r"\s+", " ", joined).strip()
    cleaned = _CAUGHT_SUFFIX_PATTERN.sub("", joined).strip(" -:!|+*")
    cleaned = _LEADING_ARTIFACT_PATTERN.sub("", cleaned)
    cleaned = _LEADING_NON_ALPHA_PATTERN.sub("", cleaned)
    cleaned = _MISSING_SPACE_PATTERN.sub(r"\1 \2", cleaned)
    cleaned = cleaned.strip(" -:!|+*")

    _load_fishdex()
    is_shiny = False
    # Don't strip 'Parlak' if the full name is itself an exact regular TR fish (e.g. 'Parlak Hani Balığı')
    if cleaned.lower() not in _FISHDEX_BY_LOWER and _SHINY_PREFIX_PATTERN.match(cleaned):
        is_shiny = True
        cleaned = _SHINY_PREFIX_PATTERN.sub("", cleaned).strip(" -:!|+*")

    # Reject 1-2 char OCR noise like "ML"
    if len(cleaned) < 3:
        return "", False
    return snap_to_fishdex(cleaned), is_shiny


def parse_fish_name(texts: list[str]) -> str:
    """Extract clean fish name from FISHAO title OCR lines (e.g. 'Lemonpeel Angelfish CAUGHT!')."""
    name, _is_shiny = parse_fish_name_and_shiny(texts)
    return name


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

    # 2. Fallback: standalone integer in the isolated bottom-right EXP crop (no "cm")
    for line in filtered:
        dm = _DIGITS_ONLY_PATTERN.match(line)
        if dm:
            val = _to_int(dm.group(1))
            if 0 < val <= 50000:
                return val

    return 0


def parse_bait_count(texts: list[str]) -> Optional[int]:
    """Extract an integer bait count (e.g. '86', 'x42', '1,200') from bait counter OCR."""
    if not texts:
        return None
    joined = " ".join(t.strip() for t in texts if t and t.strip()).strip()
    # Optional leading 'x'/'X' multiplier (e.g. "x42")
    cleaned = re.sub(r"^[xX×]\s*", "", joined)
    # Only accept pure numeric-like tokens with at least one actual digit (reject standalone "O"/"l")
    if not re.fullmatch(r"[0-9OolI,\.\s]+", cleaned) or not re.search(r"\d", cleaned):
        return None
    normalized = cleaned.replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
    val = _to_int(normalized)
    if val < 0 or val > 999999:
        return None
    return val


def _to_int(raw_num: str) -> int:
    digits = re.sub(r"[^\d]", "", raw_num)
    return int(digits) if digits else 0


_GOLD_TEXT_LOWER = np.array([14, 100, 140], dtype=np.uint8)
_GOLD_TEXT_UPPER = np.array([42, 255, 255], dtype=np.uint8)


def _preprocess_gold_text(bgr: np.ndarray, pad: int = 10, stretch_x: float = 1.0) -> np.ndarray:
    """Tightly crop around FISHAO's yellow/gold outlined text and optionally widen it.

    Horizontal stretching (e.g. 1.25x) separates cramped condensed letters ('i', 'l', 'e')
    and word spaces so the CTC recognizer doesn't drop thin characters or merge words.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, _GOLD_TEXT_LOWER, _GOLD_TEXT_UPPER)
    ys, xs = np.where(mask > 0)
    if xs.size >= 10:
        h, w = bgr.shape[:2]
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(w, int(xs.max()) + pad + 1)
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(h, int(ys.max()) + pad + 1)
        cropped = bgr[y0:y1, x0:x1]
    else:
        cropped = bgr

    if stretch_x != 1.0 and cropped.size > 0:
        return cv2.resize(cropped, None, fx=stretch_x, fy=1.0, interpolation=cv2.INTER_CUBIC)
    return cropped


_ORT_PATCHED = False


def _enforce_single_thread_onnx() -> None:
    """Force ONNXRuntime to use 1 thread so RapidOCR never spikes all CPU cores."""
    global _ORT_PATCHED
    if _ORT_PATCHED:
        return
    try:
        import onnxruntime as ort

        orig_opts = ort.SessionOptions

        def _single_thread_opts():
            opts = orig_opts()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            return opts

        ort.SessionOptions = _single_thread_opts
        _ORT_PATCHED = True
    except Exception:
        pass


class FishOCRReader:
    """Ultra-fast offline OCR reader sharing ONE single-threaded RapidOCR engine (~50% less RAM)."""

    def __init__(self) -> None:
        self._engine = None
        # Cached (x0, y0, x1, y1) of the bait number inside a full bait icon -> 45x faster (3ms vs 140ms)
        self._bait_num_box: Optional[tuple[int, int, int, int]] = None
        self._bait_src_shape: Optional[tuple[int, int]] = None
        self._last_bait_det_ts: float = 0.0

    def reset_bait_box_cache(self) -> None:
        self._bait_num_box = None
        self._bait_src_shape = None
        self._last_bait_det_ts = 0.0

    def warmup(self) -> None:
        """Preload ONNX model on background thread so even the first catch is fast."""
        self._ensure_engine()
        dummy = np.zeros((32, 128, 3), dtype=np.uint8)
        self._engine.text_recognizer([dummy])

    def _ensure_engine(self) -> None:
        if self._engine is None:
            _enforce_single_thread_onnx()
            from rapidocr_onnxruntime import RapidOCR

            # Single shared instance: use .text_recognizer() for fast 3ms single-line OCR,
            # and __call__() when full text detection is needed (e.g. square bait icons).
            self._engine = RapidOCR(use_angle_cls=False, use_text_det=True)

    def read_catch_info(
        self,
        name_bgr: Optional[np.ndarray],
        exp_bgr: Optional[np.ndarray],
    ) -> tuple[str, int]:
        """Read (fish_name, exp) in a single batched recognition call (~20ms)."""
        res = self.read_catch_verified(name_bgr, exp_bgr)
        return res.fish_name, res.exp

    def read_catch_verified(
        self,
        name_bgr: Optional[np.ndarray],
        exp_bgr: Optional[np.ndarray],
    ) -> CatchOCRResult:
        """Read fish name & EXP and verify the frame actually came from a FISHAO catch popup."""
        batch: list[np.ndarray] = []
        name_idx: Optional[int] = None
        exp_idx: Optional[int] = None

        if name_bgr is not None and name_bgr.size > 0:
            name_idx = len(batch)
            batch.append(_preprocess_gold_text(name_bgr, pad=12, stretch_x=1.25))
        if exp_bgr is not None and exp_bgr.size > 0:
            exp_idx = len(batch)
            batch.append(_preprocess_gold_text(exp_bgr, pad=10, stretch_x=1.15))

        if not batch:
            return CatchOCRResult(fish_name="", exp=0, is_catch_popup=False)

        self._ensure_engine()
        rec_res, _ = self._engine.text_recognizer(batch)

        name_lines: list[str] = []
        exp_lines: list[str] = []
        if rec_res:
            if name_idx is not None and name_idx < len(rec_res):
                name_lines.append(str(rec_res[name_idx][0]))
            if exp_idx is not None and exp_idx < len(rec_res):
                exp_lines.append(str(rec_res[exp_idx][0]))

        fish_name, is_shiny = parse_fish_name_and_shiny(name_lines)
        exp = parse_exp(exp_lines)

        # Fallback: if fast recognition missed EXP (e.g. 2-line "You've gained\n10 exp" or offset ROI),
        # run text detection on the tiny EXP crop so EXP is never dropped.
        if exp == 0 and exp_bgr is not None and exp_bgr.size > 0:
            det_res, _ = self._engine(exp_bgr)
            if det_res:
                det_lines = [str(item[1]) for item in det_res if len(item) >= 2 and item[1]]
                exp = parse_exp(det_lines)

        has_caught_kw = any(_CAUGHT_KEYWORD_PATTERN.search(line) for line in name_lines)
        is_popup = (exp > 0) or has_caught_kw
        official_stars = get_official_star_rating(fish_name)
        return CatchOCRResult(
            fish_name=fish_name,
            exp=exp,
            is_catch_popup=is_popup,
            official_stars=official_stars,
            is_shiny=is_shiny,
        )

    def read_bait_count(self, bait_bgr: Optional[np.ndarray]) -> Optional[int]:
        """Read the current bait stack count (~3ms using cached number sub-box, auto-detects on first read)."""
        if bait_bgr is None or bait_bgr.size == 0:
            return None
        h, w = bait_bgr.shape[:2]
        if self._bait_src_shape != (h, w):
            self._bait_num_box = None
            self._bait_src_shape = (h, w)

        # Ultra-fast path (~3ms): if we already located the number box inside this bait icon,
        # crop directly to it and run recognition-only (skipping 140ms DBNet detector!).
        if self._bait_num_box is not None:
            x0, y0, x1, y1 = self._bait_num_box
            sub = bait_bgr[y0:y1, x0:x1]
            if sub.size > 0:
                if sub.shape[0] < 36 or sub.shape[1] < 48:
                    sub = cv2.resize(sub, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                self._ensure_engine()
                rec_res, _ = self._engine.text_recognizer([sub])
                if rec_res:
                    val = parse_bait_count([str(rec_res[0][0])])
                    if val is not None:
                        return val

        img = bait_bgr
        scale = 1.0
        if h < 48 or w < 64:
            img = cv2.resize(bait_bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            scale = 2.0

        is_full_icon = h >= 42 and (h / max(1, w)) > 0.60
        if not is_full_icon:
            self._ensure_engine()
            rec_res, _ = self._engine.text_recognizer([img])
            if rec_res:
                val = parse_bait_count([str(rec_res[0][0])])
                if val is not None:
                    return val

        # Throttle DBNet fallback to once per 2s when the bait icon is temporarily covered (e.g. Alt-Tab)
        now = time.monotonic()
        if self._bait_num_box is not None and (now - self._last_bait_det_ts) < 2.0:
            return None
        self._last_bait_det_ts = now

        # Locate the bait number box with DBNet once, then cache its bounding box for ~4ms future reads
        self._ensure_engine()
        det_res, _ = self._engine(img)
        if not det_res:
            return None
        for item in det_res:
            if len(item) >= 2 and item[1]:
                val = parse_bait_count([str(item[1])])
                if val is not None:
                    try:
                        pts = np.asarray(item[0], dtype=np.float32) / scale
                        pad = 8
                        bx0 = max(0, int(np.floor(pts[:, 0].min())) - pad)
                        by0 = max(0, int(np.floor(pts[:, 1].min())) - pad)
                        bx1 = min(w, int(np.ceil(pts[:, 0].max())) + pad)
                        by1 = min(h, int(np.ceil(pts[:, 1].max())) + pad)
                        if (bx1 - bx0) >= 8 and (by1 - by0) >= 8:
                            self._bait_num_box = (bx0, by0, bx1, by1)
                    except Exception:
                        pass
                    return val
        return None
