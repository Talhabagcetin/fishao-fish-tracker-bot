"""Regenerate assets/icon.ico from assets/logo.png (multi-size, premultiplied-alpha LANCZOS)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
SIZES = [16, 20, 24, 32, 40, 48, 64, 96, 128, 256]


def _premul_resize(img: Image.Image, size: int) -> Image.Image:
    a = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
    a[..., :3] *= a[..., 3:4]
    ch = [Image.fromarray(a[..., i], "F").resize((size, size), Image.LANCZOS) for i in range(4)]
    out = np.stack([np.asarray(c) for c in ch], axis=-1)
    out[..., :3] = np.where(out[..., 3:4] > 1e-4, out[..., :3] / np.maximum(out[..., 3:4], 1e-4), 0)
    return Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA")


def _fit_square(img: Image.Image, pad_frac: float = 0.02) -> Image.Image:
    bbox = img.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
    if bbox:
        img = img.crop(bbox)
    side = max(img.size)
    side = int(round(side * (1 + 2 * pad_frac)))
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return canvas


def build(src: Path, dst: Path) -> dict[int, Image.Image]:
    base = _fit_square(Image.open(src).convert("RGBA"))
    frames: dict[int, Image.Image] = {}
    for s in SIZES:
        f = _premul_resize(base, s)
        if s <= 64:
            r, g, b, a = f.split()
            rgb = Image.merge("RGB", (r, g, b)).filter(ImageFilter.UnsharpMask(radius=0.8, percent=60, threshold=2))
            f = Image.merge("RGBA", (*rgb.split(), a))
        frames[s] = f
    frames[256].save(dst, format="ICO", sizes=[(s, s) for s in SIZES], append_images=[frames[s] for s in SIZES if s != 256])
    return frames


def preview(frames: dict[int, Image.Image], out: Path) -> None:
    small = [s for s in SIZES if s <= 64]
    cell = 64 * 4 + 16
    sheet = Image.new("RGB", (cell * len(small), cell * 2), "white")
    for row, bg in enumerate([(24, 28, 34), (240, 240, 240)]):
        for col, s in enumerate(small):
            tile = Image.new("RGBA", (cell, cell), bg + (255,))
            up = frames[s].resize((s * 4, s * 4), Image.NEAREST)
            tile.alpha_composite(up, ((cell - s * 4) // 2, (cell - s * 4) // 2))
            sheet.paste(tile.convert("RGB"), (col * cell, row * cell))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


if __name__ == "__main__":
    fr = build(ROOT / "assets" / "logo.png", ROOT / "assets" / "icon.ico")
    if len(sys.argv) > 1:
        preview(fr, Path(sys.argv[1]))
    print("icon.ico written")
