from __future__ import annotations

import tkinter as tk
from typing import Callable, Optional

import mss

from .config import ROI


class ROISelector:
    """Fullscreen translucent overlay allowing the user to drag-select the 5-star area."""

    def __init__(
        self,
        parent: tk.Misc,
        on_selected: Callable[[ROI], None],
        on_cancel: Optional[Callable[[], None]] = None,
        prompt: str = "5 yıldızın göründüğü alanı sürükleyip seçin  |  İptal için ESC",
    ) -> None:
        self.parent = parent
        self.on_selected = on_selected
        self.on_cancel = on_cancel

        # Span the entire virtual desktop (supports multi-monitor setups)
        with mss.mss() as sct:
            virtual = sct.monitors[0]
            self._offset_x = int(virtual["left"])
            self._offset_y = int(virtual["top"])
            width = int(virtual["width"])
            height = int(virtual["height"])

        self.win = tk.Toplevel(parent)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.attributes("-alpha", 0.30)
        self.win.configure(bg="#000000")
        self.win.geometry(f"{width}x{height}+{self._offset_x}+{self._offset_y}")
        self.win.focus_force()

        self.canvas = tk.Canvas(
            self.win,
            bg="#000000",
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Helper instruction banner near the top-center of primary area
        self.canvas.create_text(
            width // 2,
            60,
            text=prompt,
            fill="#FFD54F",
            font=("Segoe UI", 16, "bold"),
        )

        self._start_x: Optional[int] = None
        self._start_y: Optional[int] = None
        self._rect_id: Optional[int] = None

        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.win.bind("<Escape>", self._cancel)

    def _on_press(self, event: tk.Event) -> None:
        self._start_x = event.x
        self._start_y = event.y
        if self._rect_id is not None:
            self.canvas.delete(self._rect_id)
        self._rect_id = self.canvas.create_rectangle(
            event.x,
            event.y,
            event.x,
            event.y,
            outline="#FFD54F",
            width=2,
            fill="#FFD54F",
            stipple="gray25",
        )

    def _on_drag(self, event: tk.Event) -> None:
        if self._start_x is None or self._start_y is None or self._rect_id is None:
            return
        self.canvas.coords(self._rect_id, self._start_x, self._start_y, event.x, event.y)

    def _on_release(self, event: tk.Event) -> None:
        if self._start_x is None or self._start_y is None:
            self._cancel()
            return

        x0 = min(self._start_x, event.x)
        y0 = min(self._start_y, event.y)
        x1 = max(self._start_x, event.x)
        y1 = max(self._start_y, event.y)

        w = x1 - x0
        h = y1 - y0
        self.win.destroy()

        if w < 15 or h < 8:
            if self.on_cancel:
                self.on_cancel()
            return

        roi = ROI(
            left=self._offset_x + x0,
            top=self._offset_y + y0,
            width=w,
            height=h,
        )
        self.on_selected(roi)

    def _cancel(self, _event: Optional[tk.Event] = None) -> None:
        self.win.destroy()
        if self.on_cancel:
            self.on_cancel()
