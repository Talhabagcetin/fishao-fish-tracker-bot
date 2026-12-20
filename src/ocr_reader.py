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

from .paths import bundle_data_dir

_DATA_DIR = bundle_data_dir()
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


def is_fishdex_name(name: str) -> bool:
    """True when `name` is an exact (case-insensitive) official FishDex name."""
    if not name:
        return False
    _load_fishdex()
    return name.strip().lower() in _FISHDEX_BY_LOWER


_STAR_CANDIDATE_CUTOFF = 0.6
_STAR_CANDIDATE_MARGIN = 0.15


def snap_to_fishdex(name: str, cutoff: float = 0.78, stars: Optional[int] = None) -> str:
    """Snap a cleaned OCR fish name to the exact official FISHAO FishDex spelling.

    Exact names are returned as-is. For an inexact name, when the detected `stars` are known the
    best-scoring close candidate whose official rating equals them wins (as long as it scores within
    a small margin of the overall closest); otherwise the plain closest match at `cutoff` is used.
    """
    if not name:
        return ""
    _load_fishdex()
    if not _FISHDEX_LOWERS:
        return name
    lower = name.lower()
    if lower in _FISHDEX_BY_LOWER:
        return _FISHDEX_BY_LOWER[lower]
    if stars in (1, 2, 3, 4, 5):
        cands = difflib.get_close_matches(lower, _FISHDEX_LOWERS, n=5, cutoff=_STAR_CANDIDATE_CUTOFF)
        if cands:
            scores = {
                c: difflib.SequenceMatcher(None, lower, c).ratio() for c in cands
            }
            top = max(scores.values())
            for c in sorted(cands, key=lambda x: -scores[x]):
                if _FISHDEX_RATINGS.get(c) == stars and scores[c] >= top - _STAR_CANDIDATE_MARGIN:
                    return _FISHDEX_BY_LOWER[c]
    matches = difflib.get_close_matches(lower, _FISHDEX_LOWERS, n=1, cutoff=cutoff)
    if matches:
        return _FISHDEX_BY_LOWER[matches[0]]
    return name

# Matches e.g. "10 exp", "10exp", "1,250 XP", "+25 exp", and minor OCR typos ("10 eyp", "10 ep", "10 ex")
# Trailing letters/junk after exp/xp are tolerated ("12 expd", "12exp.", "12 exp!"); the short typos still need a word end.
# Turkish client: "27 tecrübe" and OCR variants ("tecrube", "tecrub", "tecrüb", "tecru", "tecr", "tecube").
_EXP_PATTERN = re.compile(
    r"\+?\s*(\d[\d,\.]*)\s*(?:exp|xp|eyp|ekp|(?:ep|ex)\b|tec(?:r[uüû]?b?|[uüû]b))",
    re.IGNORECASE,
)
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
    raw_name: str = ""
    raw_exp: str = ""
    name_exact: bool = False  # cleaned OCR name was already an exact FishDex name (no fuzzy snap)
    name_changed: bool = False  # star disambiguation picked a different name than the plain closest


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


def parse_fish_name_and_shiny(texts: list[str], stars: Optional[int] = None) -> tuple[str, bool]:
    """Extract (clean_base_fish_name, is_shiny) from FISHAO title OCR lines."""
    name, is_shiny, _raw = _parse_name_detail(texts, stars)
    return name, is_shiny


def _parse_name_detail(texts: list[str], stars: Optional[int] = None) -> tuple[str, bool, str]:
    """Like parse_fish_name_and_shiny but also returns the cleaned pre-snap name."""
    if not texts:
        return "", False, ""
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
        return "", False, ""
    return snap_to_fishdex(cleaned, stars=stars), is_shiny, cleaned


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


def parse_energy_count(texts: list[str]) -> Optional[int]:
    """Extract a 1-5 digit energy value from OCR text (letters commonly confused with digits are mapped)."""
    if not texts:
        return None
    joined = "".join(t.strip() for t in texts if t and t.strip())
    if not re.fullmatch(r"[0-9OolI,\.\s]+", joined) or not re.search(r"\d", joined):
        return None
    norm = joined.replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
    digits = re.sub(r"\D", "", norm)
    if not 1 <= len(digits) <= 5:
        return None
    return int(digits)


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


def _isolate_gold_line(bgr: np.ndarray, pad: int = 6, target_h: int = 44) -> Optional[np.ndarray]:
    """Crop the largest gold text row band (the big 'NN exp' line) and scale it to ~target_h px tall.

    Ignores the brown 'You've gained' line above it, which otherwise confuses the CTC recognizer.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, _GOLD_TEXT_LOWER, _GOLD_TEXT_UPPER)
    rows = (mask > 0).sum(axis=1) >= 2
    best = None  # (pixel_count, y0, y1)
    y = 0
    n = len(rows)
    while y < n:
        if not rows[y]:
            y += 1
            continue
        y0 = y
        gap = 0
        while y < n and gap <= 2:
            gap = 0 if rows[y] else gap + 1
            y += 1
        y1 = y - gap
        cnt = int(cv2.countNonZero(mask[y0:y1]))
        if best is None or cnt > best[0]:
            best = (cnt, y0, y1)
    if best is None or best[0] < 30:
        return None
    _, y0, y1 = best
    cols = np.where((mask[y0:y1] > 0).any(axis=0))[0]
    h, w = bgr.shape[:2]
    x0, x1 = max(0, int(cols.min()) - pad), min(w, int(cols.max()) + pad + 1)
    y0, y1 = max(0, y0 - pad), min(h, y1 + pad)
    crop = bgr[y0:y1, x0:x1]
    if crop.shape[0] < 8 or crop.shape[1] < 8:
        return None
    scale = target_h / float(max(1, crop.shape[0]))
    scale = min(max(scale, 0.5), 4.0)
    return cv2.resize(crop, None, fx=scale * 1.1, fy=scale, interpolation=cv2.INTER_CUBIC)


def _pick_exp(cands: list[tuple[int, float, bool]]) -> int:
    """cands: (exp, conf, pattern_matched). Prefer pattern matches; longer number wins when one is a prefix of the other."""
    valid = [c for c in cands if c[0] > 0]
    if not valid:
        return 0
    matched = [c for c in valid if c[2]] or valid
    best = max(matched, key=lambda c: c[1])
    for c in matched:
        a, b = str(c[0]), str(best[0])
        if len(a) > len(b) and a.startswith(b):
            best = c
    return best[0]


def _has_gold_text(bgr: np.ndarray, min_pixels: int = 10) -> bool:
    """Cheap check: does the crop contain any gold/bright popup-text pixels?"""
    if bgr is None or bgr.size == 0:
        return False
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return int(cv2.countNonZero(cv2.inRange(hsv, _GOLD_TEXT_LOWER, _GOLD_TEXT_UPPER))) >= min_pixels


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
            # No busy-wait spinning: idle ORT threads must not burn CPU on weak machines.
            for key in ("session.intra_op.allow_spinning", "session.inter_op.allow_spinning"):
                try:
                    opts.add_session_config_entry(key, "0")
                except Exception:
                    pass
            return opts

        ort.SessionOptions = _single_thread_opts
        _ORT_PATCHED = True
    except Exception:
        pass


# Small DBNet resize limits (limit_type, limit_side_len); the engine default 'min/736' costs 150-500ms
_ENERGY_DET_LIMIT = ("max", 256)
_EXP_DET_LIMIT = ("min", 200)
# Below this digit height (original pixels) similar digits blur together; refuse to read
_ENERGY_MIN_DIGIT_PX = 5.3


def _locate_energy_digits(bgr: np.ndarray) -> Optional[tuple[np.ndarray, int, float]]:
    """Find the dark-brown energy number on the cream pill.

    Returns (tight crop upscaled to ~40px height, upper bound of the digit count from the blobs found,
    digit height in the ORIGINAL pixels).
    Pure OpenCV: pill brightness is estimated from the low-saturation pixels (so dimmed screens work),
    digits are the clearly darker brown glyph-sized components; the blue bolt (cool hue) and the orange
    '+' button (saturated, bright) never qualify. Small pills (small game windows) are upscaled first and
    use a looser, pill-relative darkness threshold because anti-aliasing lightens thin glyphs.
    """
    h0, w0 = bgr.shape[:2]
    if h0 < 10 or w0 < 20:
        return None
    if h0 < 64:
        k = 64.0 / h0
        bgr = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    k_up = bgr.shape[0] / float(h0)
    h, w = bgr.shape[:2]
    b = bgr[..., 0].astype(np.int16)
    r = bgr[..., 2].astype(np.int16)
    mx = bgr.max(axis=2).astype(np.int16)
    mn = bgr.min(axis=2).astype(np.int16)
    cream = ((mx - mn) <= 50) & (mx >= 70)
    if int(cream.sum()) < 40:
        return None
    pill_v = float(np.percentile(mx[cream], 70))
    # (darkness factor, max glyph width / height): strict first, looser for blurred small pills
    small = h0 < 64
    best: Optional[tuple[int, np.ndarray, int, float]] = None  # (horizontal extent, crop, max digits)
    for factor, max_aspect in ((0.62, 1.0), (0.72, 2.4)):
        dark = (mx < factor * pill_v) & (r >= b + 8)  # brown, not blue
        n, _, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
        if n <= 1:
            continue
        min_area = max(8, int(0.0025 * h * h))
        glyphs: list[tuple[int, int, int, int, int]] = []
        for i in range(1, n):
            x, y, cw, ch, area = (int(v) for v in stats[i])
            if not (0.25 * h <= ch <= 0.8 * h and 2 <= cw <= max_aspect * ch + 2 and area >= min_area):
                continue
            if y <= 0 or y + ch >= h:
                continue  # frame pieces touch the crop edge
            glyphs.append((x, y, cw, ch, area))
        if not glyphs:
            continue
        seed = max(glyphs, key=lambda q: q[4])
        seed_cy = seed[1] + seed[3] / 2.0
        run = [q for q in glyphs if abs((q[1] + q[3] / 2.0) - seed_cy) <= 0.3 * seed[3] and q[3] >= 0.7 * seed[3]]
        run.sort(key=lambda q: q[0])
        si = run.index(seed)
        gap = 0.8 * seed[3]
        lo = hi = si
        while lo > 0 and run[lo][0] - (run[lo - 1][0] + run[lo - 1][2]) <= gap:
            lo -= 1
        while hi < len(run) - 1 and run[hi + 1][0] - (run[hi][0] + run[hi][2]) <= gap:
            hi += 1
        group = run[lo : hi + 1]
        # a digit is at least ~0.35 of the glyph height wide; merged blobs may hold several digits
        max_digits = sum(max(1, int(round(q[2] / (0.4 * q[3])))) for q in group)
        padx = max(3, int(0.25 * seed[3]))
        pady = max(2, int(0.12 * seed[3]))  # tight: do not pull in the pill's brown frame
        x0 = max(0, min(q[0] for q in group) - padx)
        y0 = max(0, min(q[1] for q in group) - pady)
        x1 = min(w, max(q[0] + q[2] for q in group) + padx)
        y1 = min(h, max(q[1] + q[3] for q in group) + pady)
        extent = max(q[0] + q[2] for q in group) - min(q[0] for q in group)
        crop = bgr[y0:y1, x0:x1]
        if small:
            # contrast-stretch: pill -> white, darkest glyph pixels -> dark, so blurred strokes read cleanly
            gray = crop.max(axis=2).astype(np.float32)
            lo_v = float(np.percentile(gray, 3))
            span = max(25.0, pill_v - lo_v)
            gray = np.clip((gray - lo_v) / span, 0.0, 1.0) * 215.0 + 20.0
            crop = cv2.cvtColor(gray.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        scale = 40.0 / max(1, crop.shape[0])
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        crop = cv2.copyMakeBorder(crop, 6, 6, 12, 12, cv2.BORDER_REPLICATE)
        if not small:
            return crop, max_digits, seed[3] / k_up
        if best is None or extent > best[0]:
            best = (extent, crop, max_digits, seed[3] / k_up)
    return None if best is None else (best[1], best[2], best[3])


class FishOCRReader:
    """Ultra-fast offline OCR reader sharing ONE single-threaded RapidOCR engine (~50% less RAM)."""

    def __init__(self) -> None:
        self._engine = None

    def reset_energy_cache(self) -> None:
        pass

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

    def _read_exp_fast(self, exp_bgr: np.ndarray) -> tuple[int, list[str]]:
        """Recognise EXP: isolated gold line first, then a second variant when unsure."""
        cands: list[tuple[int, float, bool]] = []
        lines: list[str] = []

        def run(img: np.ndarray) -> tuple[int, float, bool]:
            rec_res, _ = self._engine.text_recognizer([img])
            if not rec_res:
                return 0, 0.0, False
            text = str(rec_res[0][0])
            try:
                conf = float(rec_res[0][1])
            except (IndexError, TypeError, ValueError):
                conf = 0.0
            lines.append(text)
            return parse_exp([text]), conf, bool(_EXP_PATTERN.search(text))

        iso = _isolate_gold_line(exp_bgr)
        first = run(iso) if iso is not None else (0, 0.0, False)
        cands.append(first)
        if iso is None or first[0] == 0 or first[1] < 0.85 or not first[2]:
            cands.append(run(_preprocess_gold_text(exp_bgr, pad=10, stretch_x=1.15)))
            if first[0] and cands[-1][0] and first[0] != cands[-1][0] and iso is not None:
                # Disagreement: a third look with a different scale of the isolated line.
                alt = cv2.resize(iso, None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA)
                cands.append(run(alt))
        return _pick_exp(cands), lines

    def read_catch_verified(
        self,
        name_bgr: Optional[np.ndarray],
        exp_bgr: Optional[np.ndarray],
        stars: Optional[int] = None,
    ) -> CatchOCRResult:
        """Read fish name & EXP and verify the frame actually came from a FISHAO catch popup."""
        has_name = name_bgr is not None and name_bgr.size > 0
        has_exp = exp_bgr is not None and exp_bgr.size > 0
        if not has_name and not has_exp:
            return CatchOCRResult(fish_name="", exp=0, is_catch_popup=False)

        self._ensure_engine()
        # Separate calls: batching pads the short EXP crop to the wide name crop's width (~2x slower).
        name_lines: list[str] = []
        exp_lines: list[str] = []
        if has_name:
            rec_res, _ = self._engine.text_recognizer(
                [_preprocess_gold_text(name_bgr, pad=12, stretch_x=1.25)]
            )
            if rec_res:
                name_lines.append(str(rec_res[0][0]))
        exp = 0
        if has_exp:
            exp, exp_lines = self._read_exp_fast(exp_bgr)

        fish_name, is_shiny, raw_clean = _parse_name_detail(name_lines, stars)
        name_changed = bool(fish_name) and fish_name != snap_to_fishdex(raw_clean)

        # Fallback: if fast recognition missed EXP (e.g. 2-line "You've gained\n10 exp" or offset ROI),
        # run text detection on the tiny EXP crop so EXP is never dropped.
        if exp == 0 and has_exp and (any(re.search(r"\d", l) for l in exp_lines) or _has_gold_text(exp_bgr)):
            det_res = self._detect_small(exp_bgr, *_EXP_DET_LIMIT)
            if det_res:
                det_lines = [str(item[1]) for item in det_res if len(item) >= 2 and item[1]]
                exp = parse_exp(det_lines)
                exp_lines = list(exp_lines) + [f"det:{l}" for l in det_lines]

        has_caught_kw = any(_CAUGHT_KEYWORD_PATTERN.search(line) for line in name_lines)
        is_popup = (exp > 0) or has_caught_kw
        official_stars = get_official_star_rating(fish_name)
        return CatchOCRResult(
            fish_name=fish_name,
            exp=exp,
            is_catch_popup=is_popup,
            official_stars=official_stars,
            is_shiny=is_shiny,
            raw_name=" | ".join(name_lines),
            raw_exp=" | ".join(str(l) for l in exp_lines),
            name_changed=name_changed,
            name_exact=bool(fish_name) and is_fishdex_name(raw_clean),
        )

    def _detect_small(
        self, img: np.ndarray, limit_type: str, limit_side: int
    ) -> list:
        """Run full DBNet+rec with a small det resize limit (default 'min/736' upscales tiny crops ~8x).

        The limits are restored afterwards; safe because the OCR worker is single-threaded.
        """
        op = self._engine.text_detector.preprocess_op[0]
        saved = (op.limit_type, op.limit_side_len)
        op.limit_type, op.limit_side_len = limit_type, limit_side
        try:
            det_res, _ = self._engine(img)
        finally:
            op.limit_type, op.limit_side_len = saved
        return det_res or []

    def read_energy_count(self, energy_bgr: Optional[np.ndarray]) -> Optional[int]:
        """Read the energy counter (cream pill, dark digits, bolt left, '+' right). None if unreadable.

        Fast path: locate the digits by colour and run recognition only (~5ms). Fallback: small-limit DBNet.
        """
        if energy_bgr is None or energy_bgr.size == 0:
            return None
        self._ensure_engine()
        located = _locate_energy_digits(energy_bgr)
        crop = located[0] if located is not None else None
        if located is not None:
            if located[2] < _ENERGY_MIN_DIGIT_PX:
                return None  # glyphs too small to tell 6/5/0/8 apart: rather unread than wrong
            rec_res, _ = self._engine.text_recognizer([crop])
            if rec_res:
                txt = str(rec_res[0][0])
                val = parse_energy_count([txt])
                if val is not None:
                    if len(str(val)) > located[1]:
                        return None  # more digits than glyph blobs can hold: never report a fake digit
                    if energy_bgr.shape[0] < 30:
                        # small pill: demand a second, differently scaled crop to agree
                        cv_ = cv2.resize(crop, None, fx=1.4, fy=1.4, interpolation=cv2.INTER_CUBIC)
                        rec2, _ = self._engine.text_recognizer([cv_])
                        if not rec2 or parse_energy_count([str(rec2[0][0])]) != val:
                            return None
                    return val
            if energy_bgr.shape[0] < 30:
                return None  # small pill: no guessing via the slow fallback
        h, w = energy_bgr.shape[:2]
        if h < 8 or w < 12:
            return None
        if crop is None and w <= 2.6 * h:
            # Tight digits-only selection (no pill/bolt around it): recognise the crop directly.
            direct = cv2.resize(energy_bgr, None, fx=40.0 / h, fy=40.0 / h, interpolation=cv2.INTER_CUBIC)
            direct = cv2.copyMakeBorder(direct, 6, 6, 12, 12, cv2.BORDER_REPLICATE)
            rec_res, _ = self._engine.text_recognizer([direct])
            if rec_res:
                val = parse_energy_count([str(rec_res[0][0])])
                if val is not None:
                    return val
        det_img = (
            cv2.resize(energy_bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            if (h < 130 or w < 130)
            else energy_bgr
        )
        for item in self._detect_small(det_img, *_ENERGY_DET_LIMIT):
            if len(item) >= 2 and item[1]:
                val = parse_energy_count([str(item[1])])
                if val is not None:
                    return val
        return None
