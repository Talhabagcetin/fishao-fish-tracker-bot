"""Unicode-path-safe image read/write (cv2.imwrite/imread silently fail on non-ASCII Windows paths)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


def imwrite_unicode(path, img) -> bool:
    """Write `img` as PNG (or by the path's extension) to `path`. Returns success. Never raises."""
    try:
        import cv2

        p = Path(path)
        ext = p.suffix.lower() or ".png"
        ok, buf = cv2.imencode(ext, img)
        if not ok:
            return False
        p.write_bytes(buf.tobytes())
        return True
    except Exception:
        return False


def imread_unicode(path, flags: Optional[int] = None) -> Optional[np.ndarray]:
    """Read an image from `path`; returns None on any failure. Never raises."""
    try:
        import cv2

        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR if flags is None else flags)
    except Exception:
        return None
