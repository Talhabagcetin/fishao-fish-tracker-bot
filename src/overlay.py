from __future__ import annotations

import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
from datetime import datetime
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from .capture import ScreenCapturer
from .catch_logic import resolve_catch, save_failed_crops
from .config import AppConfig, ROI
from .diagnostics import log_catch, save_energy_frame, write_info_once
from .energy_counting import should_count_energy
from .detector import (
    CatchStateMachine,
    DetectionResult,
    StarDetector,
    TrackerState,
    is_fishdex_button_visible,
)
from .game_window import (
    STATUS_MINIMIZED,
    STATUS_MOVED,
    STATUS_NOT_FOUND,
    STATUS_OK,
    STATUS_RESIZED,
    GameWindowTracker,
    anchor_to_rect,
    decide_status,
    migrate_anchors,
    set_group_anchor,
    shift_roi,
)
from .gear import GearCatalog
from .i18n import tr
from .ocr_reader import FishOCRReader
from .paths import app_runtime_dir, bundle_assets_dir
from .prices import FishPriceService, needs_refresh
from .roi_selector import ROISelector
from .session import SessionTracker
from .version import APP_CHANNEL, APP_VERSION, display_version

# Modern Dark Gaming-HUD Palette (GitHub Dark / Slate inspired)
PRICE_AUTO_CHECK_MS = 10 * 60 * 1000  # check for a new market cycle every 10 minutes

BG_APP = "#0D1117"
BG_CARD = "#161B22"
BG_CARD_ALT = "#1C2128"
BG_BTN = "#21262D"
BG_BTN_HOVER = "#30363D"
BG_PRIMARY = "#1F6FEB"
BG_PRIMARY_HOVER = "#388BFD"
BORDER = "#30363D"
TEXT_MAIN = "#F0F6FC"
TEXT_MUTED = "#8B949E"
TEXT_DIM = "#6E7681"
GOLD = "#FACC15"
CYAN = "#38BDF8"
GREEN = "#3FB950"
ORANGE = "#FB923C"
AMBER = "#D29922"
RED = "#F85149"

STAR_TIER_COLORS: dict[int, str] = {
    5: "#FACC15",  # Legendary Gold
    4: "#C084FC",  # Epic Violet
    3: "#38BDF8",  # Rare Sky
    2: "#34D399",  # Uncommon Emerald
    1: "#94A3B8",  # Common Slate
}


def _bind_hover(widget: tk.Button, normal_bg: str, hover_bg: str) -> None:
    widget.bind("<Enter>", lambda _e: widget.configure(bg=hover_bg))
    widget.bind("<Leave>", lambda _e: widget.configure(bg=normal_bg))


def apply_app_icon(root: tk.Misc) -> None:
    """Set the window/taskbar icon for root and all future Toplevels. Never raises."""
    try:
        assets = bundle_assets_dir()
        ico = assets / "icon.ico"
        png = assets / "logo.png"
        done = False
        if sys.platform == "win32" and ico.exists():
            try:
                root.iconbitmap(default=str(ico))
                done = True
            except Exception:
                pass
        if not done and png.exists():
            try:
                photo = tk.PhotoImage(file=str(png))
                root._app_icon_photo = photo  # keep a reference
                root.iconphoto(True, photo)
            except Exception:
                pass
    except Exception:
        pass

class ModernScrollbar(tk.Canvas):
    """Slim, dark, pill-style vertical scrollbar replacing the legacy Windows 95 Tk scrollbar."""

    def __init__(
        self,
        parent: tk.Misc,
        command,
        width: int = 8,
        track_color: str = BG_APP,
        thumb_color: str = "#30363D",
        thumb_hover: str = "#58A6FF",
    ) -> None:
        super().__init__(
            parent,
            width=width,
            height=1,
            bg=track_color,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self._command = command
        self._thumb_color = thumb_color
        self._thumb_hover = thumb_hover
        self._hovered = False
        self._dragging = False
        self._drag_offset = 0.0
        self._first = 0.0
        self._last = 1.0

        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)

    def set(self, first: str | float, last: str | float) -> None:
        self._first = float(first)
        self._last = float(last)
        self._redraw()

    def _on_enter(self, _event: tk.Event) -> None:
        self._hovered = True
        self._redraw()

    def _on_leave(self, _event: tk.Event) -> None:
        self._hovered = False
        if not self._dragging:
            self._redraw()

    def _on_press(self, event: tk.Event) -> None:
        h = max(1, self.winfo_height())
        y0 = self._first * h
        y1 = self._last * h
        if y0 <= event.y <= y1:
            self._dragging = True
            self._drag_offset = event.y - y0
        else:
            # Jump directly to clicked track position
            span = self._last - self._first
            target = max(0.0, min(1.0 - span, (event.y / h) - (span / 2.0)))
            self._command("moveto", target)
            self._dragging = True
            self._drag_offset = (span * h) / 2.0
        self._redraw()

    def _on_drag(self, event: tk.Event) -> None:
        if not self._dragging:
            return
        h = max(1, self.winfo_height())
        span = self._last - self._first
        target = (event.y - self._drag_offset) / h
        target = max(0.0, min(1.0 - span, target))
        self._command("moveto", target)

    def _on_release(self, _event: tk.Event) -> None:
        self._dragging = False
        self._redraw()

    def _redraw(self) -> None:
        self.delete("all")
        if self._first <= 0.0 and self._last >= 1.0:
            return
        w = max(4, self.winfo_width())
        h = max(1, self.winfo_height())
        y0 = max(2, int(round(self._first * h)) + 2)
        y1 = min(h - 2, int(round(self._last * h)) - 2)
        if y1 - y0 < 16:
            y1 = min(h - 2, y0 + 16)
        color = self._thumb_hover if (self._hovered or self._dragging) else self._thumb_color
        pad_x = 1
        r = max(2, (w - 2 * pad_x) // 2)
        # Draw rounded pill thumb
        self.create_oval(pad_x, y0, w - pad_x, y0 + 2 * r, fill=color, outline="")
        self.create_oval(pad_x, y1 - 2 * r, w - pad_x, y1, fill=color, outline="")
        self.create_rectangle(pad_x, y0 + r, w - pad_x, y1 - r, fill=color, outline="")


class CalibrationWindow:
    """Live preview & tuning window showing the captured ROI, gold mask, and 5-slot ratios."""

    def __init__(self, parent: tk.Misc, config: AppConfig, on_change) -> None:
        self.config = config
        self.on_change = on_change
        lang = self.config.language
        self.win = tk.Toplevel(parent)
        self.win.title(tr(lang, "cal_title"))
        self.win.configure(bg=BG_APP)
        self.win.attributes("-topmost", True)
        self.win.resizable(False, False)

        self._photo_roi: Optional[ImageTk.PhotoImage] = None
        self._photo_mask: Optional[ImageTk.PhotoImage] = None

        tk.Label(
            self.win,
            text=tr(lang, "cal_heading"),
            bg=BG_APP,
            fg=GOLD,
            font=("Segoe UI", 10, "bold"),
        ).pack(padx=14, pady=(12, 4))

        self.lbl_roi = tk.Label(
            self.win, bg="#000000", width=340, height=74, highlightbackground=BORDER, highlightthickness=1
        )
        self.lbl_roi.pack(padx=14, pady=4)

        self.lbl_mask = tk.Label(
            self.win, bg="#000000", width=340, height=74, highlightbackground=BORDER, highlightthickness=1
        )
        self.lbl_mask.pack(padx=14, pady=4)

        self.lbl_info = tk.Label(
            self.win,
            text=tr(lang, "cal_slot_init"),
            bg=BG_APP,
            fg=TEXT_MAIN,
            font=("Consolas", 9),
        )
        self.lbl_info.pack(padx=14, pady=(4, 8))

        controls = tk.Frame(
            self.win,
            bg=BG_CARD,
            padx=12,
            pady=10,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        controls.pack(fill=tk.X, padx=14, pady=(0, 14))

        self.var_thresh = tk.DoubleVar(value=self.config.detector.slot_gold_threshold * 100.0)
        self._add_slider(controls, tr(lang, "cal_thresh"), self.var_thresh, 2, 60, self._apply_settings)

        self.var_h_min = tk.IntVar(value=self.config.detector.hsv_lower[0])
        self._add_slider(controls, "Hue Min", self.var_h_min, 0, 60, self._apply_settings)

        self.var_h_max = tk.IntVar(value=self.config.detector.hsv_upper[0])
        self._add_slider(controls, "Hue Max", self.var_h_max, 15, 90, self._apply_settings)

        self.var_s_min = tk.IntVar(value=self.config.detector.hsv_lower[1])
        self._add_slider(controls, "Sat Min", self.var_s_min, 0, 255, self._apply_settings)

        self.var_v_min = tk.IntVar(value=self.config.detector.hsv_lower[2])
        self._add_slider(controls, "Val Min", self.var_v_min, 0, 255, self._apply_settings)

        self.var_poll_ms = tk.IntVar(value=max(12, self.config.detector.poll_interval_ms))
        self._add_slider(controls, tr(lang, "cal_poll"), self.var_poll_ms, 12, 120, self._apply_settings)

        self.var_settle_ms = tk.IntVar(value=int(round(self.config.detector.settle_seconds * 1000)))
        self._add_slider(controls, tr(lang, "cal_settle"), self.var_settle_ms, 20, 400, self._apply_settings)

    def _add_slider(
        self,
        parent: tk.Frame,
        label: str,
        var: tk.Variable,
        from_: float,
        to: float,
        cmd,
    ) -> None:
        row = tk.Frame(parent, bg=BG_CARD)
        row.pack(fill=tk.X, pady=2)
        tk.Label(
            row,
            text=label,
            width=15,
            anchor="w",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT)
        scale = tk.Scale(
            row,
            variable=var,
            from_=from_,
            to=to,
            orient=tk.HORIZONTAL,
            length=190,
            bg=BG_CARD,
            fg=TEXT_MAIN,
            troughcolor=BG_APP,
            activebackground=CYAN,
            highlightthickness=0,
            command=lambda _v: cmd(),
        )
        scale.pack(side=tk.RIGHT)

    def _apply_settings(self) -> None:
        self.config.detector.slot_gold_threshold = round(self.var_thresh.get() / 100.0, 3)
        self.config.detector.hsv_lower = [
            int(self.var_h_min.get()),
            int(self.var_s_min.get()),
            int(self.var_v_min.get()),
        ]
        self.config.detector.hsv_upper = [
            int(self.var_h_max.get()),
            255,
            255,
        ]
        self.config.detector.poll_interval_ms = int(self.var_poll_ms.get())
        self.config.detector.settle_seconds = round(self.var_settle_ms.get() / 1000.0, 3)
        self.config.save()
        self.on_change()

    def is_open(self) -> bool:
        return bool(self.win.winfo_exists())

    def update_preview(self, bgr: np.ndarray, result: DetectionResult, state: TrackerState) -> None:
        if not self.is_open():
            return

        preview_w, preview_h = 340, 74
        vis = cv2.resize(bgr, (preview_w, preview_h), interpolation=cv2.INTER_NEAREST)
        mask_rgb = cv2.cvtColor(
            cv2.resize(result.mask, (preview_w, preview_h), interpolation=cv2.INTER_NEAREST),
            cv2.COLOR_GRAY2RGB,
        )

        for idx in range(1, 5):
            x = int(round(idx * preview_w / 5))
            cv2.line(vis, (x, 0), (x, preview_h), (80, 220, 255), 1)
            cv2.line(mask_rgb, (x, 0), (x, preview_h), (80, 220, 255), 1)

        vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        self._photo_roi = ImageTk.PhotoImage(Image.fromarray(vis_rgb))
        self._photo_mask = ImageTk.PhotoImage(Image.fromarray(mask_rgb))
        self.lbl_roi.configure(image=self._photo_roi)
        self.lbl_mask.configure(image=self._photo_mask)

        ratios_txt = "  ".join(f"S{i + 1}:{int(r * 100):2d}%" for i, r in enumerate(result.slot_ratios))
        det_txt = tr(self.config.language, "cal_detected", stars=result.stars, state=state.value)
        self.lbl_info.configure(text=f"{ratios_txt}\n{det_txt}")


class PricesWindow:
    """Separate pop-out window showing full untruncated fish names, live/min/max prices, and cost/net profit."""

    def __init__(
        self,
        parent: tk.Misc,
        config: AppConfig,
        gear_catalog: GearCatalog,
        on_refresh,
        on_gear_change,
        on_refresh_bounds=None,
    ) -> None:
        self.config = config
        self.gear = gear_catalog
        self.on_refresh = on_refresh
        self.on_gear_change = on_gear_change
        self._last_lang: Optional[str] = None
        self._mini_mode = False
        self._full_geometry = "540x540"
        self._rod_label_to_id: dict[str, int] = {}
        self._bait_label_to_id: dict[str, int] = {}
        self._energy_label_to_id: dict[str, str] = {}
        self._refresh_state = "idle"  # idle / busy / ok / fail
        self._refresh_msg_time = ""
        self.on_refresh_bounds = on_refresh_bounds
        self._bounds_state = "idle"  # idle / busy / ok / fail
        self._bounds_changed = 0

        self.win = tk.Toplevel(parent)
        self.win.configure(bg=BG_APP)
        self.win.attributes("-topmost", True)
        self.win.attributes("-alpha", self.config.overlay_alpha)
        self.win.minsize(520, 470)

        # Dark Combobox styling
        style = ttk.Style(self.win)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Dark.TCombobox",
            fieldbackground=BG_APP,
            background=BG_BTN,
            foreground=TEXT_MAIN,
            arrowcolor=TEXT_MAIN,
            bordercolor=BORDER,
            lightcolor=BORDER,
            darkcolor=BORDER,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", BG_APP)],
            foreground=[("readonly", TEXT_MAIN)],
            selectbackground=[("readonly", BG_BTN_HOVER)],
            selectforeground=[("readonly", TEXT_MAIN)],
        )

        # Position neatly beside the main overlay
        try:
            px = parent.winfo_x() + parent.winfo_width() + 10
            py = parent.winfo_y()
            self.win.geometry(f"540x540+{px}+{py}")
        except Exception:
            self.win.geometry("540x540+380+80")

        # Compact top bar with Mini Mode toggle (▾ / ▸)
        top_bar = tk.Frame(
            self.win,
            bg=BG_CARD,
            padx=10,
            pady=6,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        top_bar.pack(fill=tk.X)

        self.lbl_win_header = tk.Label(
            top_bar,
            text="💰 MARKET & PROFIT",
            bg=BG_CARD,
            fg=GOLD,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        )
        self.lbl_win_header.pack(side=tk.LEFT)

        self.btn_mini = tk.Button(
            top_bar,
            text="▾",
            bg=BG_BTN,
            fg=TEXT_MUTED,
            activebackground=BG_BTN_HOVER,
            activeforeground=TEXT_MAIN,
            relief=tk.FLAT,
            width=2,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
            command=self._toggle_mini_mode,
        )
        self.btn_mini.pack(side=tk.RIGHT)
        _bind_hover(self.btn_mini, BG_BTN, BG_BTN_HOVER)

        # Always-visible refresh button (header bar, left of the mini toggle)
        self.btn_refresh = tk.Button(
            top_bar,
            text="",
            bg=BG_BTN,
            fg=TEXT_MAIN,
            activebackground=BG_BTN_HOVER,
            activeforeground=TEXT_MAIN,
            relief=tk.FLAT,
            padx=8,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
            command=self._on_refresh_clicked,
        )
        self.btn_refresh.pack(side=tk.RIGHT, padx=(0, 6))
        _bind_hover(self.btn_refresh, BG_BTN, BG_BTN_HOVER)

        # Min/max update from the wiki (left of the refresh button, full mode only)
        self.btn_bounds = tk.Button(
            top_bar,
            text="",
            bg=BG_BTN,
            fg=TEXT_MAIN,
            activebackground=BG_BTN_HOVER,
            activeforeground=TEXT_MAIN,
            relief=tk.FLAT,
            padx=8,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
            command=self._on_bounds_clicked,
        )
        self.btn_bounds.pack(side=tk.RIGHT, padx=(0, 6))
        _bind_hover(self.btn_bounds, BG_BTN, BG_BTN_HOVER)

        # Mini-mode compact profit bar (hidden unless Mini Mode is active)
        self.mini_bar = tk.Frame(self.win, bg=BG_APP, padx=10, pady=6)
        self.lbl_mini_cur = tk.Label(
            self.mini_bar,
            text="Now: +0 FB (+0.00/cast)",
            bg=BG_APP,
            fg=GREEN,
            font=("Consolas", 9, "bold"),
            anchor="w",
        )
        self.lbl_mini_cur.pack(fill=tk.X)

        self.lbl_mini_max = tk.Label(
            self.mini_bar,
            text="Max: +0 FB (+0.00/cast)",
            bg=BG_APP,
            fg=CYAN,
            font=("Consolas", 9, "bold"),
            anchor="w",
        )
        self.lbl_mini_max.pack(fill=tk.X, pady=(2, 0))

        # Main body container (hidden in Mini Mode)
        self.body = tk.Frame(self.win, bg=BG_APP)
        self.body.pack(fill=tk.BOTH, expand=True)

        # 3-card totals row
        totals = tk.Frame(self.body, bg=BG_APP)
        totals.pack(fill=tk.X, padx=12, pady=(10, 8))
        totals.columnconfigure(0, weight=1, uniform="pt")
        totals.columnconfigure(1, weight=1, uniform="pt")
        totals.columnconfigure(2, weight=1, uniform="pt")

        self._title_cur, self.lbl_cur = self._make_card(totals, 0, GOLD)
        self._title_min, self.lbl_min = self._make_card(totals, 1, TEXT_MUTED)
        self._title_max, self.lbl_max = self._make_card(totals, 2, GREEN)

        # Cost Per Cast & Net Profit Card
        cost_card = tk.Frame(
            self.body,
            bg=BG_CARD,
            padx=10,
            pady=8,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        cost_card.pack(fill=tk.X, padx=12, pady=(0, 8))

        self.lbl_cost_heading = tk.Label(
            cost_card, text="", bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 7, "bold"), anchor="w"
        )
        self.lbl_cost_heading.pack(fill=tk.X, pady=(0, 4))

        selectors = tk.Frame(cost_card, bg=BG_CARD)
        selectors.pack(fill=tk.X, pady=(0, 6))
        selectors.columnconfigure(1, weight=1)

        self.lbl_rod_t, self.cb_rod = self._make_combo_row(selectors, 0, self._on_combo_selected)
        self.lbl_bait_t, self.cb_bait = self._make_combo_row(selectors, 1, self._on_combo_selected)
        self.lbl_energy_t, self.cb_energy = self._make_combo_row(selectors, 2, self._on_combo_selected)

        cost_summary = tk.Frame(cost_card, bg=BG_CARD_ALT, padx=8, pady=5)
        cost_summary.pack(fill=tk.X)

        cost_top = tk.Frame(cost_summary, bg=BG_CARD_ALT)
        cost_top.pack(fill=tk.X)

        self.lbl_cost_per_cast = tk.Label(
            cost_top, text="", bg=BG_CARD_ALT, fg=ORANGE, font=("Consolas", 8, "bold"), anchor="w"
        )
        self.lbl_cost_per_cast.pack(side=tk.LEFT)

        self.lbl_cost_total = tk.Label(
            cost_top, text="", bg=BG_CARD_ALT, fg=TEXT_MUTED, font=("Consolas", 8), anchor="e"
        )
        self.lbl_cost_total.pack(side=tk.RIGHT)

        self.lbl_net_cur = tk.Label(
            cost_summary, text="", bg=BG_CARD_ALT, fg=GREEN, font=("Consolas", 8, "bold"), anchor="w"
        )
        self.lbl_net_cur.pack(fill=tk.X, pady=(4, 0))

        self.lbl_net_max = tk.Label(
            cost_summary, text="", bg=BG_CARD_ALT, fg=CYAN, font=("Consolas", 8, "bold"), anchor="w"
        )
        self.lbl_net_max.pack(fill=tk.X, pady=(2, 0))

        # Footer (packed BEFORE the expanding list so it always stays visible)
        footer = tk.Frame(self.body, bg=BG_APP)
        footer.pack(side=tk.BOTTOM, fill=tk.X, padx=12, pady=(0, 10))
        self.lbl_cycle = tk.Label(
            footer, text="", bg=BG_APP, fg=TEXT_DIM, font=("Consolas", 8), anchor="w"
        )
        self.lbl_cycle.pack(side=tk.LEFT)

        # Table card
        card = tk.Frame(
            self.body,
            bg=BG_CARD,
            padx=10,
            pady=8,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        card.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 8))

        self.lbl_header = tk.Label(
            card,
            text="",
            bg=BG_CARD,
            fg=TEXT_DIM,
            font=("Consolas", 9, "bold"),
            anchor="w",
        )
        self.lbl_header.pack(fill=tk.X, padx=(4, 12), pady=(0, 4))

        wrap = tk.Frame(card, bg=BG_APP)
        wrap.pack(fill=tk.BOTH, expand=True)

        self.listbox = tk.Listbox(
            wrap,
            bg=BG_APP,
            fg=TEXT_MAIN,
            selectbackground=BG_BTN_HOVER,
            selectforeground=TEXT_MAIN,
            highlightthickness=0,
            bd=0,
            font=("Consolas", 9),
        )
        scroll = ModernScrollbar(wrap, command=self.listbox.yview, width=8)
        scroll.pack(side=tk.RIGHT, fill=tk.Y, padx=(2, 2), pady=2)
        self.listbox.configure(yscrollcommand=scroll.set)
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(4, 0), pady=2)

        def _on_wheel(event: tk.Event) -> str:
            self.listbox.yview_scroll(-1 if event.delta > 0 else 1, "units")
            return "break"

        self.listbox.bind("<MouseWheel>", _on_wheel)
        wrap.bind("<MouseWheel>", _on_wheel)
        card.bind("<MouseWheel>", _on_wheel)

    def _make_card(self, parent: tk.Frame, col: int, color: str) -> tuple[tk.Label, tk.Label]:
        card = tk.Frame(
            parent,
            bg=BG_CARD,
            padx=10,
            pady=6,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        pad = (0, 4) if col == 0 else ((4, 0) if col == 2 else (2, 2))
        card.grid(row=0, column=col, sticky="nsew", padx=pad)
        t_lbl = tk.Label(
            card, text="", bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 7, "bold"), anchor="w"
        )
        t_lbl.pack(fill=tk.X)
        v_lbl = tk.Label(
            card, text="0 FB", bg=BG_CARD, fg=color, font=("Segoe UI", 11, "bold"), anchor="w"
        )
        v_lbl.pack(fill=tk.X)
        return t_lbl, v_lbl

    def _make_combo_row(self, parent: tk.Frame, row: int, on_select) -> tuple[tk.Label, ttk.Combobox]:
        lbl = tk.Label(
            parent,
            text="",
            width=8,
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        )
        lbl.grid(row=row, column=0, sticky="w", pady=2)
        cb = ttk.Combobox(parent, state="readonly", style="Dark.TCombobox", font=("Segoe UI", 8))
        cb.grid(row=row, column=1, sticky="ew", padx=(6, 0), pady=2)
        cb.bind("<<ComboboxSelected>>", lambda _e: on_select())
        return lbl, cb

    def _populate_combos(self, lang: str) -> None:
        self._rod_label_to_id.clear()
        rod_vals = []
        sel_rod_txt = ""
        for item in self.gear.rods:
            txt = item.display_name(lang)
            self._rod_label_to_id[txt] = int(item.item_id)
            rod_vals.append(txt)
            if int(item.item_id) == self.config.selected_rod_id:
                sel_rod_txt = txt
        self.cb_rod.configure(values=rod_vals)
        if sel_rod_txt:
            self.cb_rod.set(sel_rod_txt)
        elif rod_vals:
            self.cb_rod.set(rod_vals[0])

        self._bait_label_to_id.clear()
        bait_vals = []
        sel_bait_txt = ""
        for item in self.gear.baits:
            txt = item.display_name(lang)
            self._bait_label_to_id[txt] = int(item.item_id)
            bait_vals.append(txt)
            if int(item.item_id) == self.config.selected_bait_id:
                sel_bait_txt = txt
        self.cb_bait.configure(values=bait_vals)
        if sel_bait_txt:
            self.cb_bait.set(sel_bait_txt)
        elif bait_vals:
            self.cb_bait.set(bait_vals[0])

        self._energy_label_to_id.clear()
        energy_vals = []
        sel_energy_txt = ""
        for item in self.gear.energy_packs:
            txt = item.display_name(lang)
            self._energy_label_to_id[txt] = str(item.item_id)
            energy_vals.append(txt)
            if str(item.item_id) == self.config.selected_energy_id:
                sel_energy_txt = txt
        self.cb_energy.configure(values=energy_vals)
        if sel_energy_txt:
            self.cb_energy.set(sel_energy_txt)
        elif energy_vals:
            self.cb_energy.set(energy_vals[0])

    def _on_combo_selected(self) -> None:
        rod_id = self._rod_label_to_id.get(self.cb_rod.get())
        bait_id = self._bait_label_to_id.get(self.cb_bait.get())
        energy_id = self._energy_label_to_id.get(self.cb_energy.get())
        if rod_id is not None:
            self.config.selected_rod_id = rod_id
        if bait_id is not None:
            self.config.selected_bait_id = bait_id
        if energy_id is not None:
            self.config.selected_energy_id = energy_id
        self.config.save()
        self.on_gear_change()

    def _toggle_mini_mode(self) -> None:
        self._mini_mode = not self._mini_mode
        if self._mini_mode:
            # Save current full size before collapsing
            w = max(520, self.win.winfo_width())
            h = max(470, self.win.winfo_height())
            self._full_geometry = f"{w}x{h}"
            self.body.pack_forget()
            self.btn_bounds.pack_forget()  # no room for it at 340 px
            self.win.minsize(340, 62)
            self.mini_bar.pack(fill=tk.X)
            self.btn_mini.configure(text="▸")
            self.win.geometry("")
        else:
            self.mini_bar.pack_forget()
            self.body.pack(fill=tk.BOTH, expand=True)
            # Packed last again, so it returns to the left of the refresh button
            self.btn_bounds.pack(side=tk.RIGHT, padx=(0, 6))
            self.win.minsize(520, 470)
            self.win.geometry(self._full_geometry)
            self.btn_mini.configure(text="▾")
            self._fit_header()

    def _fit_header(self) -> None:
        """Keep the full window wide enough for the header buttons (they grow with DPI scaling)."""
        if self._mini_mode:
            return
        self.win.update_idletasks()
        self.win.minsize(max(520, self.btn_mini.master.winfo_reqwidth()), 470)

    def is_open(self) -> bool:
        return bool(self.win.winfo_exists())

    def _on_refresh_clicked(self) -> None:
        if self._refresh_state == "busy":
            return
        self._refresh_state = "busy"
        self._apply_refresh_button()
        self.on_refresh()

    def _apply_refresh_button(self) -> None:
        lang = self.config.language
        st = self._refresh_state
        if st == "busy":
            self.btn_refresh.configure(text=tr(lang, "price_refreshing"), state=tk.DISABLED)
        elif st == "ok":
            self.btn_refresh.configure(
                text=tr(lang, "price_refresh_ok", time=self._refresh_msg_time), state=tk.DISABLED
            )
        elif st == "fail":
            self.btn_refresh.configure(text=tr(lang, "price_refresh_fail"), state=tk.DISABLED)
        else:
            self.btn_refresh.configure(text=tr(lang, "price_refresh"), state=tk.NORMAL)
        self._fit_header()

    def show_refresh_result(self, ok: bool, fetched_at: Optional[datetime]) -> None:
        """Tk-thread only: show success/failure feedback, then restore the button after ~2 s."""
        if not self.is_open():
            return
        if ok:
            ts = (fetched_at or datetime.now().astimezone()).astimezone()
            self._refresh_msg_time = ts.strftime("%H:%M")
            self._refresh_state = "ok"
        else:
            self._refresh_state = "fail"
        self._apply_refresh_button()
        self.win.after(2000, self._reset_refresh_button)

    def _reset_refresh_button(self) -> None:
        if not self.is_open():
            return
        self._refresh_state = "idle"
        self._apply_refresh_button()

    def _on_bounds_clicked(self) -> None:
        if self._bounds_state == "busy" or self.on_refresh_bounds is None:
            return
        self._bounds_state = "busy"
        self._apply_bounds_button()
        self.on_refresh_bounds()

    def _apply_bounds_button(self) -> None:
        lang = self.config.language
        st = self._bounds_state
        state = tk.DISABLED
        if st == "busy":
            text = tr(lang, "bounds_refreshing")
        elif st == "ok" and self._bounds_changed:
            text = tr(lang, "bounds_refresh_ok", count=self._bounds_changed)
        elif st == "ok":
            text = tr(lang, "bounds_refresh_same")
        elif st == "fail":
            text = tr(lang, "bounds_refresh_fail")
        else:
            text = tr(lang, "bounds_refresh")
            state = tk.NORMAL
        self.btn_bounds.configure(text=text, state=state)
        self._fit_header()

    def show_bounds_result(self, ok: bool, changed: int) -> None:
        """Tk-thread only: show the min/max update result, then restore the button after ~2.5 s."""
        if not self.is_open():
            return
        self._bounds_changed = changed
        self._bounds_state = "ok" if ok else "fail"
        self._apply_bounds_button()
        # Scheduled on the parent so that closing this window leaves no dangling Tcl callback
        self.win.master.after(2500, self._reset_bounds_button)

    def _reset_bounds_button(self) -> None:
        if not self.is_open():
            return
        self._bounds_state = "idle"
        self._apply_bounds_button()

    def update_view(
        self,
        summary: list[tuple[str, int, int, int, bool]],
        price_service: FishPriceService,
        val_cur: int,
        val_min: int,
        val_max: int,
        casts: int,
    ) -> None:
        if not self.is_open():
            return
        lang = self.config.language
        if self._last_lang != lang:
            self._last_lang = lang
            self._populate_combos(lang)

        self.win.title(tr(lang, "prices_win_title"))
        self._title_cur.configure(text=tr(lang, "price_total_cur"))
        self._title_min.configure(text=tr(lang, "price_total_min"))
        self._title_max.configure(text=tr(lang, "price_total_max"))
        self.lbl_cost_heading.configure(text=tr(lang, "cost_heading"))
        self.lbl_rod_t.configure(text=tr(lang, "cost_rod"))
        self.lbl_bait_t.configure(text=tr(lang, "cost_bait"))
        self.lbl_energy_t.configure(text=tr(lang, "cost_energy"))
        self._apply_refresh_button()
        self._apply_bounds_button()

        profit_cur = self.gear.session_profit(
            total_value_fb=val_cur,
            casts=casts,
            rod_id=self.config.selected_rod_id,
            bait_id=self.config.selected_bait_id,
            energy_id=self.config.selected_energy_id,
        )
        profit_max = self.gear.session_profit(
            total_value_fb=val_max,
            casts=casts,
            rod_id=self.config.selected_rod_id,
            bait_id=self.config.selected_bait_id,
            energy_id=self.config.selected_energy_id,
        )
        self.lbl_cost_per_cast.configure(text=tr(lang, "cost_per_cast", val=profit_cur.cost_per_cast))
        self.lbl_cost_total.configure(
            text=tr(lang, "cost_total", casts=profit_cur.casts, val=profit_cur.total_cost_fb)
        )
        cur_s = "+" if profit_cur.net_profit_fb >= 0 else ""
        cur_ps = "+" if profit_cur.profit_per_cast_fb >= 0 else ""
        self.lbl_net_cur.configure(
            text=tr(
                lang,
                "cost_net_cur",
                sign=cur_s,
                net=profit_cur.net_profit_fb,
                psign=cur_ps,
                per=profit_cur.profit_per_cast_fb,
            ),
            fg=GREEN if profit_cur.net_profit_fb >= 0 else RED,
        )
        max_s = "+" if profit_max.net_profit_fb >= 0 else ""
        max_ps = "+" if profit_max.profit_per_cast_fb >= 0 else ""
        self.lbl_net_max.configure(
            text=tr(
                lang,
                "cost_net_max",
                sign=max_s,
                net=profit_max.net_profit_fb,
                psign=max_ps,
                per=profit_max.profit_per_cast_fb,
            ),
            fg=GREEN if profit_max.net_profit_fb >= 0 else RED,
        )

        cur_fmt = f"{val_cur:,}".replace(",", ".")
        self.lbl_win_header.configure(text=f"💰 MARKET  •  {cur_fmt} FB")
        self.lbl_mini_cur.configure(
            text=tr(
                lang,
                "prices_mini_cur",
                ns=cur_s,
                net=profit_cur.net_profit_fb,
                ps=cur_ps,
                per=profit_cur.profit_per_cast_fb,
            ),
            fg=GREEN if profit_cur.net_profit_fb >= 0 else RED,
        )
        self.lbl_mini_max.configure(
            text=tr(
                lang,
                "prices_mini_max",
                ns=max_s,
                net=profit_max.net_profit_fb,
                ps=max_ps,
                per=profit_max.profit_per_cast_fb,
            ),
            fg=GREEN if profit_max.net_profit_fb >= 0 else RED,
        )

        cur_fmt = f"{val_cur:,}".replace(",", ".")
        min_fmt = f"{val_min:,}".replace(",", ".")
        max_fmt = f"{val_max:,}".replace(",", ".")
        self.lbl_cur.configure(text=f"{cur_fmt} FB")
        self.lbl_min.configure(text=f"{min_fmt} FB")
        self.lbl_max.configure(text=f"{max_fmt} FB")

        cycle = price_service.last_cycle_key or "-"
        cycle_txt = tr(lang, "price_updated", cycle=cycle)
        fa = price_service.fetched_at
        if fa is not None:
            cycle_txt += f" • {fa.astimezone().strftime('%d.%m %H:%M')}"
        self.lbl_cycle.configure(text=cycle_txt)

        # Dynamic name column width so NO fish name is ever truncated with '...'
        def _display_label(fname: str, shiny: bool) -> str:
            return f"✨ Shiny {fname}" if shiny else fname

        name_w = max(24, max((len(_display_label(item[0], item[4])) for item in summary), default=24) + 1)
        header_txt = (
            f"{tr(lang, 'price_col_fish'):<{name_w}} "
            f"{'★':<2} "
            f"{tr(lang, 'price_col_qty'):<4} "
            f"{tr(lang, 'price_col_now'):>6} "
            f"{tr(lang, 'price_col_total'):>7} "
            f"{tr(lang, 'price_col_range'):>8}"
        )
        self.lbl_header.configure(text=header_txt)

        scroll_pos = self.listbox.yview()[0]
        self.listbox.delete(0, tk.END)
        if not summary:
            self.listbox.insert(tk.END, tr(lang, "price_empty"))
        else:
            for idx, (fish_name, stars, cnt, _f_exp, is_shiny) in enumerate(summary):
                disp = _display_label(fish_name, is_shiny)
                p_info = price_service.get_price(fish_name)
                mult = 3 if is_shiny else 1
                if p_info is not None and p_info.current > 0:
                    unit_cur = p_info.current * mult
                    cur_s = f"{unit_cur}FB"
                    tot_s = f"{unit_cur * cnt}FB"
                    rng_s = (
                        f"{p_info.price_min * mult}-{p_info.price_max * mult}"
                        if p_info.price_max > 0
                        else "-"
                    )
                else:
                    cur_s = "-"
                    tot_s = "-"
                    rng_s = "-"
                row_txt = f"{disp:<{name_w}} {stars}★ x{cnt:<3} {cur_s:>6} {tot_s:>7} {rng_s:>8}"
                self.listbox.insert(tk.END, row_txt)
                tier_color = GOLD if is_shiny else STAR_TIER_COLORS.get(stars, TEXT_MAIN)
                self.listbox.itemconfig(idx, fg=tier_color, selectforeground=tier_color)
            self.listbox.yview_moveto(scroll_pos)

        # Gently widen window if a very long fish name needs extra horizontal space (only in full mode)
        if not self._mini_mode:
            needed_chars = name_w + 33
            desired_w = max(530, needed_chars * 8 + 44)
            if self.win.winfo_width() < desired_w:
                h = max(470, self.win.winfo_height())
                self.win.geometry(f"{desired_w}x{h}")
        self._fit_header()  # the header total may have grown


def _set_current_thread_lowest_priority() -> None:
    """Lower only the calling thread's priority (Windows); never raises."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        k32 = ctypes.windll.kernel32
        k32.GetCurrentThread.restype = ctypes.c_void_p
        k32.SetThreadPriority(ctypes.c_void_p(k32.GetCurrentThread()), -2)  # THREAD_PRIORITY_LOWEST
    except Exception:
        pass


class StarTrackerOverlay:
    """Modern always-on-top HUD for passive FISHAO star, fish name, and EXP tracking."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        apply_app_icon(root)
        self.config = AppConfig.load()
        self.session = SessionTracker(self.config.sessions_dir)
        self.price_service = FishPriceService()
        self.gear_catalog = GearCatalog()
        self.detector = StarDetector(self.config.detector)
        self.state_machine = CatchStateMachine(
            settle_seconds=self.config.detector.settle_seconds,
            reset_seconds=self.config.detector.reset_seconds,
            min_presence_seconds=self.config.detector.min_presence_seconds,
        )

        self.running = self.config.roi is not None
        # energy counting: independent of the catch box; only an explicit Pause or an open selector stops it
        self._user_paused = False
        self._selector_open = False
        # Game-window tracking: UI thread uses its own tracker; the capture worker has another.
        self._game_status: str = STATUS_OK  # global: ok / minimized / not_found
        self._popup_resized = False
        self._energy_resized = False
        self._ui_game_tracker = GameWindowTracker()
        self._migrate_game_anchor()
        self._mini_mode = False
        self._calibration_win: Optional[CalibrationWindow] = None
        self._prices_win: Optional[PricesWindow] = None
        self._cal_open: bool = False
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        # Bumped whenever the user re-selects the catch box; capture worker drops stale crops/state
        self._roi_epoch = 0
        self._session_lock = threading.Lock()
        self._ui_dirty = threading.Event()
        self._ocr_queue: queue.Queue[Optional[tuple]] = queue.Queue()
        # True while a real energy OCR job is queued/running (at most one at a time)
        self._energy_job_pending = False
        self._latest_preview: Optional[tuple[np.ndarray, DetectionResult, TrackerState]] = None
        self._last_error: Optional[str] = None

        self._build_ui()
        self._refresh_stats()

        # Re-sync UI immediately whenever user restores the window from taskbar (-)
        self.root.bind("<Map>", lambda _e: self._ui_dirty.set())

        self._worker_thread = threading.Thread(
            target=self._capture_worker, name="star-capture-worker", daemon=True
        )
        self._worker_thread.start()

        self._ocr_thread = threading.Thread(
            target=self._ocr_worker, name="fish-ocr-worker", daemon=True
        )
        self._ocr_thread.start()

        # Fetch today's live fishao.net market prices asynchronously (0ms startup delay)
        self.price_service.refresh_async(on_done=lambda _ok: self._ui_dirty.set())
        self.root.after(PRICE_AUTO_CHECK_MS, self._auto_check_prices)

        self._schedule_ui_sync()
        self._schedule_clock()

    def _build_ui(self) -> None:
        self.root.title(f"FISHAO Star Tracker {display_version()}")
        self.root.configure(bg=BG_APP)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", self.config.overlay_alpha)
        self.root.resizable(False, False)

        # Guard against invalid saved minimized coordinates
        pos_x = self.config.overlay_x if self.config.overlay_x > -1000 else 40
        pos_y = self.config.overlay_y if self.config.overlay_y > -1000 else 40
        self.root.geometry(f"+{pos_x}+{pos_y}")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # ── Header Bar ────────────────────────────────────────────────────────
        header = tk.Frame(
            self.root,
            bg=BG_CARD,
            padx=12,
            pady=8,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        header.pack(fill=tk.X)

        self.lbl_status_dot = tk.Label(
            header, text="●", bg=BG_CARD, fg=GREEN, font=("Segoe UI", 10)
        )
        self.lbl_status_dot.pack(side=tk.LEFT)

        tk.Label(
            header,
            text=" FISHAO TRACKER",
            bg=BG_CARD,
            fg=TEXT_MAIN,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT)
        tk.Label(
            header,
            text=APP_CHANNEL.upper(),
            bg=CYAN,
            fg=BG_APP,
            font=("Segoe UI", 6, "bold"),
            padx=4,
        ).pack(side=tk.LEFT, padx=(4, 0))
        tk.Label(
            header,
            text=f"v{APP_VERSION}",
            bg=BG_CARD,
            fg=TEXT_DIM,
            font=("Segoe UI", 7),
        ).pack(side=tk.LEFT, padx=(4, 0))

        self.btn_mini = tk.Button(
            header,
            text="▾",
            bg=BG_BTN,
            fg=TEXT_MUTED,
            activebackground=BG_BTN_HOVER,
            activeforeground=TEXT_MAIN,
            relief=tk.FLAT,
            width=2,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
            command=self._toggle_mini_mode,
        )
        self.btn_mini.pack(side=tk.RIGHT, padx=(4, 0))
        _bind_hover(self.btn_mini, BG_BTN, BG_BTN_HOVER)

        self.btn_lang = tk.Button(
            header,
            text=self.config.language.upper(),
            bg=BG_BTN,
            fg=CYAN,
            activebackground=BG_BTN_HOVER,
            activeforeground=TEXT_MAIN,
            relief=tk.FLAT,
            width=3,
            font=("Segoe UI", 7, "bold"),
            cursor="hand2",
            command=self._toggle_language,
        )
        self.btn_lang.pack(side=tk.RIGHT, padx=(6, 0))
        _bind_hover(self.btn_lang, BG_BTN, BG_BTN_HOVER)

        self.lbl_timer = tk.Label(
            header,
            text="00:00:00",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Consolas", 9, "bold"),
        )
        self.lbl_timer.pack(side=tk.RIGHT)

        # Compact mini-mode summary bar (hidden unless Mini mode is active)
        self.mini_bar = tk.Frame(self.root, bg=BG_APP, padx=12, pady=6)
        self.lbl_mini_summary = tk.Label(
            self.mini_bar,
            text="0 balık  •  0 EXP  •  0.00★",
            bg=BG_APP,
            fg=TEXT_MAIN,
            font=("Segoe UI", 9, "bold"),
        )
        self.lbl_mini_summary.pack(side=tk.LEFT)

        # ── Main Body Container (hidden in Mini mode) ─────────────────────────
        self.body = tk.Frame(self.root, bg=BG_APP)
        self.body.pack(fill=tk.BOTH, expand=True)

        # Status subtitle
        self.lbl_status = tk.Label(
            self.body,
            text="",
            bg=BG_APP,
            fg=TEXT_DIM,
            font=("Segoe UI", 8),
            anchor="w",
        )
        self.lbl_status.pack(fill=tk.X, padx=14, pady=(8, 4))

        # ── 2x2 Metric Cards ──────────────────────────────────────────────────
        metrics_grid = tk.Frame(self.body, bg=BG_APP)
        metrics_grid.pack(fill=tk.X, padx=12, pady=(0, 8))
        metrics_grid.columnconfigure(0, weight=1, uniform="m")
        metrics_grid.columnconfigure(1, weight=1, uniform="m")

        self._metric_title_labels: dict[str, tk.Label] = {}
        self.lbl_total = self._make_metric_card(metrics_grid, 0, 0, "metric_total", "0", TEXT_MAIN)
        self.lbl_avg = self._make_metric_card(metrics_grid, 0, 1, "metric_avg", "0.00★", GOLD)
        self.lbl_exp = self._make_metric_card(metrics_grid, 1, 0, "metric_exp", "0", CYAN)
        self.lbl_exp_per_cast = self._make_metric_card(metrics_grid, 1, 1, "metric_exp_cast", "0.0", GREEN)

        # ── Energy Card ──────────────────────────────────────────
        energy_card = tk.Frame(
            self.body,
            bg=BG_CARD,
            padx=10,
            pady=6,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        energy_card.pack(fill=tk.X, padx=12, pady=(0, 8))

        self.lbl_energy = tk.Label(
            energy_card,
            text="⚡ HARCANAN ENERJİ: 0",
            bg=BG_CARD,
            fg=ORANGE,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        )
        self.lbl_energy.pack(side=tk.LEFT)

        self.lbl_energy_now = tk.Label(
            energy_card,
            text="Enerji: -",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Consolas", 8, "bold"),
            anchor="e",
        )
        self.lbl_energy_now.pack(side=tk.RIGHT)

        # ── Clean Market Value Card (opens pop-out PricesWindow) ──────────────
        value_card = tk.Frame(
            self.body,
            bg=BG_CARD,
            padx=10,
            pady=6,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        value_card.pack(fill=tk.X, padx=12, pady=(0, 8))

        self.lbl_value = tk.Label(
            value_card,
            text="💰 DEĞER: 0 FB",
            bg=BG_CARD,
            fg=GOLD,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        )
        self.lbl_value.pack(side=tk.LEFT)

        self.btn_value_details = tk.Button(
            value_card,
            text="",
            bg=BG_CARD,
            fg=CYAN,
            activebackground=BG_CARD,
            activeforeground=TEXT_MAIN,
            relief=tk.FLAT,
            bd=0,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
            command=self._open_prices_window,
        )
        self.btn_value_details.pack(side=tk.RIGHT)

        # ── 5★ to 1★ Distribution Card ────────────────────────────────────────
        stars_card = tk.Frame(
            self.body,
            bg=BG_CARD,
            padx=10,
            pady=8,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        stars_card.pack(fill=tk.X, padx=12, pady=(0, 8))

        self._count_labels: dict[int, tk.Label] = {}
        self._pct_labels: dict[int, tk.Label] = {}
        self._bar_canvases: dict[int, tk.Canvas] = {}
        self._bar_width = 76

        for star in (5, 4, 3, 2, 1):
            tier_color = STAR_TIER_COLORS[star]
            row = tk.Frame(stars_card, bg=BG_CARD)
            row.pack(fill=tk.X, pady=3)

            # Explicit tier badge ("5★") + full 5-star strip (no clipping!)
            tk.Label(
                row,
                text=f"{star}★",
                bg=BG_CARD,
                fg=tier_color,
                font=("Segoe UI", 9, "bold"),
                width=3,
                anchor="w",
            ).pack(side=tk.LEFT)

            stars_str = "★" * star + "☆" * (5 - star)
            tk.Label(
                row,
                text=stars_str,
                bg=BG_CARD,
                fg=tier_color,
                font=("Segoe UI Symbol", 10),
                anchor="w",
            ).pack(side=tk.LEFT, padx=(0, 8))

            # Horizontal distribution bar
            bar = tk.Canvas(
                row,
                width=self._bar_width,
                height=8,
                bg=BG_APP,
                highlightthickness=0,
            )
            bar.pack(side=tk.LEFT, padx=(0, 8))
            self._bar_canvases[star] = bar

            cnt_lbl = tk.Label(
                row,
                text="0",
                bg=BG_CARD,
                fg=TEXT_MAIN,
                font=("Consolas", 10, "bold"),
                width=3,
                anchor="e",
            )
            cnt_lbl.pack(side=tk.LEFT)
            self._count_labels[star] = cnt_lbl

            pct_lbl = tk.Label(
                row,
                text="  0%",
                bg=BG_CARD,
                fg=TEXT_MUTED,
                font=("Consolas", 8),
                width=4,
                anchor="e",
            )
            pct_lbl.pack(side=tk.LEFT, padx=(2, 6))
            self._pct_labels[star] = pct_lbl

            # Subtle +/- buttons
            btn_plus = tk.Button(
                row,
                text="+",
                width=2,
                bg=BG_BTN,
                fg=TEXT_MAIN,
                activebackground=BG_BTN_HOVER,
                activeforeground=TEXT_MAIN,
                relief=tk.FLAT,
                font=("Consolas", 8, "bold"),
                cursor="hand2",
                command=lambda s=star: self._manual_adjust(s, 1),
            )
            btn_plus.pack(side=tk.RIGHT, padx=(2, 0))
            _bind_hover(btn_plus, BG_BTN, BG_BTN_HOVER)

            btn_minus = tk.Button(
                row,
                text="−",
                width=2,
                bg=BG_BTN,
                fg=TEXT_MUTED,
                activebackground=BG_BTN_HOVER,
                activeforeground=TEXT_MAIN,
                relief=tk.FLAT,
                font=("Consolas", 8, "bold"),
                cursor="hand2",
                command=lambda s=star: self._manual_adjust(s, -1),
            )
            btn_minus.pack(side=tk.RIGHT)
            _bind_hover(btn_minus, BG_BTN, BG_BTN_HOVER)

        # ── Last Catch Highlight Pill ─────────────────────────────────────────
        last_card = tk.Frame(
            self.body,
            bg=BG_CARD_ALT,
            padx=10,
            pady=6,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        last_card.pack(fill=tk.X, padx=12, pady=(0, 8))

        self.lbl_last_catch = tk.Label(
            last_card,
            text="Son yakalanan: -",
            bg=BG_CARD_ALT,
            fg=TEXT_MAIN,
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        )
        self.lbl_last_catch.pack(fill=tk.X)

        # ── Caught Fish Species List ──────────────────────────────────────────
        fish_card = tk.Frame(
            self.body,
            bg=BG_CARD,
            padx=8,
            pady=6,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        fish_card.pack(fill=tk.X, padx=12, pady=(0, 8))

        self.lbl_fish_header = tk.Label(
            fish_card,
            text="YAKALANAN BALIKLAR",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 7, "bold"),
            anchor="w",
        )
        self.lbl_fish_header.pack(fill=tk.X, pady=(0, 4))

        list_container = tk.Frame(fish_card, bg=BG_APP)
        list_container.pack(fill=tk.X)

        self.fish_listbox = tk.Listbox(
            list_container,
            height=6,
            bg=BG_APP,
            fg=TEXT_MAIN,
            selectbackground=BG_BTN_HOVER,
            selectforeground=TEXT_MAIN,
            highlightthickness=0,
            bd=0,
            font=("Consolas", 8),
        )
        fish_scroll = ModernScrollbar(list_container, command=self.fish_listbox.yview, width=8)
        fish_scroll.pack(side=tk.RIGHT, fill=tk.Y, padx=(2, 2), pady=2)
        self.fish_listbox.configure(yscrollcommand=fish_scroll.set)
        self.fish_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(4, 0), pady=2)

        # Ensure mouse wheel scrolling works reliably over both the list and its container
        def _on_fish_wheel(event: tk.Event) -> str:
            step = -1 if event.delta > 0 else 1
            self.fish_listbox.yview_scroll(step, "units")
            return "break"

        self.fish_listbox.bind("<MouseWheel>", _on_fish_wheel)
        list_container.bind("<MouseWheel>", _on_fish_wheel)
        fish_card.bind("<MouseWheel>", _on_fish_wheel)

        # ── Controls ──────────────────────────────────────────────────────────
        btn_row1 = tk.Frame(self.body, bg=BG_APP)
        btn_row1.pack(fill=tk.X, padx=12, pady=(0, 4))

        self.btn_popup = self._make_btn(btn_row1, "", self._select_popup_roi, primary=True)
        self.btn_popup.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        self.btn_energy = self._make_btn(btn_row1, "", self._select_energy_roi)
        self.btn_energy.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        self.btn_cal = self._make_btn(btn_row1, "", self._open_calibration)
        self.btn_cal.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        self.btn_reset_areas = self._make_btn(btn_row1, "", self._reset_areas)
        self.btn_reset_areas.pack(side=tk.LEFT, expand=True, fill=tk.X)

        btn_row2 = tk.Frame(self.body, bg=BG_APP)
        btn_row2.pack(fill=tk.X, padx=12, pady=(0, 12))

        self.btn_toggle = self._make_btn(btn_row2, "", self._toggle_running)
        self.btn_toggle.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))

        self.btn_undo = self._make_btn(btn_row2, "", self._undo_last)
        self.btn_undo.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        self.btn_save = self._make_btn(btn_row2, "", self._export_session)
        self.btn_save.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        self.btn_reset = self._make_btn(btn_row2, "", self._reset_session)
        self.btn_reset.pack(side=tk.LEFT, expand=True, fill=tk.X)

        self._apply_language_texts()

    def _make_metric_card(
        self,
        parent: tk.Frame,
        row: int,
        col: int,
        title_key: str,
        initial: str,
        value_color: str,
    ) -> tk.Label:
        card = tk.Frame(
            parent,
            bg=BG_CARD,
            padx=10,
            pady=6,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        pad_x = (0, 4) if col == 0 else (4, 0)
        pad_y = (0, 4) if row == 0 else (4, 0)
        card.grid(row=row, column=col, sticky="nsew", padx=pad_x, pady=pad_y)

        title_lbl = tk.Label(
            card,
            text=tr(self.config.language, title_key),
            bg=BG_CARD,
            fg=TEXT_DIM,
            font=("Segoe UI", 7, "bold"),
            anchor="w",
        )
        title_lbl.pack(fill=tk.X)
        self._metric_title_labels[title_key] = title_lbl

        val = tk.Label(
            card,
            text=initial,
            bg=BG_CARD,
            fg=value_color,
            font=("Segoe UI", 12, "bold"),
            anchor="w",
        )
        val.pack(fill=tk.X)
        return val

    def _make_btn(
        self,
        parent: tk.Frame,
        text: str,
        command,
        primary: bool = False,
    ) -> tk.Button:
        bg = BG_PRIMARY if primary else BG_BTN
        hover = BG_PRIMARY_HOVER if primary else BG_BTN_HOVER
        btn = tk.Button(
            parent,
            text=text,
            bg=bg,
            fg=TEXT_MAIN,
            activebackground=hover,
            activeforeground=TEXT_MAIN,
            relief=tk.FLAT,
            padx=8,
            pady=5,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
            command=command,
        )
        _bind_hover(btn, bg, hover)
        return btn

    def _toggle_language(self) -> None:
        self.config.language = "en" if self.config.language == "tr" else "tr"
        self.config.save()
        self._apply_language_texts()
        self._refresh_stats()

    def _apply_language_texts(self) -> None:
        lang = self.config.language
        self.btn_lang.configure(text=lang.upper())
        for key, lbl in self._metric_title_labels.items():
            lbl.configure(text=tr(lang, key))
        self.btn_value_details.configure(text=tr(lang, "value_details_link"))
        self.btn_popup.configure(text=tr(lang, "btn_select_popup"))
        self.btn_energy.configure(text=tr(lang, "btn_select_energy"))
        self.btn_cal.configure(text=tr(lang, "btn_calibrate"))
        self.btn_reset_areas.configure(text=tr(lang, "btn_reset_areas"))
        self.btn_undo.configure(text=tr(lang, "btn_undo"))
        self.btn_save.configure(text=tr(lang, "btn_save"))
        self.btn_reset.configure(text=tr(lang, "btn_reset"))

    def _open_prices_window(self) -> None:
        if self._prices_win is not None and self._prices_win.is_open():
            self._prices_win.win.lift()
            return
        self._prices_win = PricesWindow(
            self.root,
            self.config,
            self.gear_catalog,
            on_refresh=self._manual_refresh_prices,
            on_gear_change=self._refresh_stats,
            on_refresh_bounds=self._manual_refresh_bounds,
        )
        self._refresh_stats()

    def _manual_refresh_prices(self) -> None:
        def _done(ok: bool) -> None:
            # Worker thread: never touch Tk here; hand over to the Tk thread.
            self._ui_dirty.set()
            try:
                self.root.after(0, lambda: self._on_manual_refresh_done(ok))
            except Exception:
                pass

        self.price_service.refresh_async(force=True, on_done=_done)

    def _on_manual_refresh_done(self, ok: bool) -> None:
        self._ui_dirty.set()
        if self._prices_win is not None and self._prices_win.is_open():
            self._prices_win.show_refresh_result(ok, self.price_service.fetched_at)

    def _manual_refresh_bounds(self) -> None:
        def _done(ok: bool) -> None:
            # Worker thread: never touch Tk here; hand over to the Tk thread.
            self._ui_dirty.set()
            try:
                self.root.after(0, lambda: self._on_manual_bounds_done(ok))
            except Exception:
                pass

        self.price_service.refresh_bounds_async(on_done=_done)

    def _on_manual_bounds_done(self, ok: bool) -> None:
        self._ui_dirty.set()
        if self._prices_win is not None and self._prices_win.is_open():
            self._prices_win.show_bounds_result(ok, self.price_service.bounds_changed_count)

    def _auto_check_prices(self) -> None:
        """Every ~10 min: if the daily market cycle rolled over, fetch fresh prices."""
        if self._stop_event.is_set():
            return
        try:
            if needs_refresh(self.price_service.last_cycle_key):
                self.price_service.refresh_async(on_done=lambda _ok: self._ui_dirty.set())
        except Exception:
            pass
        self.root.after(PRICE_AUTO_CHECK_MS, self._auto_check_prices)

    def _toggle_mini_mode(self) -> None:
        self._mini_mode = not self._mini_mode
        if self._mini_mode:
            self.body.pack_forget()
            self.mini_bar.pack(fill=tk.X)
            self.btn_mini.configure(text="▸")
        else:
            self.mini_bar.pack_forget()
            self.body.pack(fill=tk.BOTH, expand=True)
            self.btn_mini.configure(text="▾")

    def _refresh_stats(self) -> None:
        with self._session_lock:
            total = self.session.total
            counts = dict(self.session.counts)
            avg = self.session.average_stars
            total_exp = self.session.total_exp
            exp_cast = self.session.exp_per_cast
            energy_used = self.session.energy_used
            current_energy = self.session.current_energy
            val_cur, val_min, val_max = self.session.compute_value_totals(self.price_service)
            last = self.session.last_event
            summary = self.session.fish_summary()

        bars_key = (total, tuple(counts[s] for s in (5, 4, 3, 2, 1)))
        redraw_bars = bars_key != getattr(self, "_last_bars_key", None)
        self._last_bars_key = bars_key
        for star in (5, 4, 3, 2, 1):
            cnt = counts[star]
            pct = (cnt / total * 100.0) if total > 0 else 0.0
            self._count_labels[star].configure(text=str(cnt))
            self._pct_labels[star].configure(text=f"{pct:3.0f}%")

            if not redraw_bars:
                continue
            canvas = self._bar_canvases[star]
            canvas.delete("all")
            fill_w = int(round(self._bar_width * (cnt / total))) if total > 0 else 0
            if fill_w > 0:
                canvas.create_rectangle(
                    0, 0, max(3, fill_w), 8, fill=STAR_TIER_COLORS[star], outline=""
                )

        lang = self.config.language
        exp_fmt = f"{total_exp:,}".replace(",", ".")
        self.lbl_total.configure(text=str(total))
        self.lbl_avg.configure(text=f"{avg:.2f}★")
        self.lbl_exp.configure(text=exp_fmt)
        self.lbl_exp_per_cast.configure(text=f"{exp_cast:.1f}")
        self.lbl_energy.configure(text=tr(lang, "energy_label", n=energy_used))
        val_cur_fmt = f"{val_cur:,}".replace(",", ".")
        casts = max(energy_used, total)
        profit = self.gear_catalog.session_profit(
            total_value_fb=val_cur,
            casts=casts,
            rod_id=self.config.selected_rod_id,
            bait_id=self.config.selected_bait_id,
            energy_id=self.config.selected_energy_id,
        )
        val_text = tr(lang, "value_label", cur=val_cur_fmt)
        if profit.cost_per_cast > 0 and casts > 0:
            sign = "+" if profit.net_profit_fb >= 0 else ""
            val_text += tr(lang, "value_net_suffix", sign=sign, val=profit.net_profit_fb)
        self.lbl_value.configure(text=val_text)
        if self.config.energy_roi is None:
            self.lbl_energy_now.configure(text=tr(lang, "energy_unset"), fg=TEXT_DIM)
        elif current_energy is None:
            self.lbl_energy_now.configure(text=tr(lang, "energy_reading"), fg=TEXT_MUTED)
        else:
            self.lbl_energy_now.configure(text=tr(lang, "energy_current", n=current_energy), fg=TEXT_MAIN)

        self.lbl_mini_summary.configure(
            text=tr(
                lang,
                "mini_summary",
                total=total,
                exp=exp_fmt,
                value=val_cur_fmt,
                energy=energy_used,
                avg=avg,
            )
        )

        if last is None:
            self.lbl_last_catch.configure(text=tr(lang, "last_none"), fg=TEXT_MUTED)
        else:
            name_part = last.fish_name if last.fish_name else tr(lang, "fish_fallback")
            if last.is_shiny:
                name_part = f"✨ Shiny {name_part}"
            exp_part = f"  +{last.exp} exp" if last.exp > 0 else ""
            self.lbl_last_catch.configure(
                text=f"{tr(lang, 'last_prefix')}: {name_part}  •  {last.stars}★{exp_part}",
                fg=GOLD if last.is_shiny else STAR_TIER_COLORS.get(last.stars, TEXT_MAIN),
            )

        list_key = (tuple(summary), lang, self.config.popup_roi is None)
        rebuild_list = list_key != getattr(self, "_last_list_key", None)
        self._last_list_key = list_key
        scroll_pos = self.fish_listbox.yview()[0] if rebuild_list else 0.0
        if rebuild_list:
            self.fish_listbox.delete(0, tk.END)
        unique_species = len({item[0] for item in summary})
        self.lbl_fish_header.configure(
            text=tr(lang, "fish_list_header", n=unique_species)
            if summary
            else tr(lang, "fish_list_empty_header")
        )

        if not rebuild_list:
            pass
        elif not summary:
            hint = (
                tr(lang, "fish_hint_no_roi")
                if self.config.popup_roi is None
                else tr(lang, "fish_hint_waiting")
            )
            self.fish_listbox.insert(tk.END, hint)
        else:
            for idx, (fish_name, stars, cnt, f_exp, is_shiny) in enumerate(summary):
                disp = f"✨ Shiny {fish_name}" if is_shiny else fish_name
                exp_str = f" (+{f_exp} exp)" if f_exp > 0 else ""
                self.fish_listbox.insert(tk.END, f"{disp} [{stars}★] x{cnt}{exp_str}")
                tier_color = GOLD if is_shiny else STAR_TIER_COLORS.get(stars, TEXT_MAIN)
                self.fish_listbox.itemconfig(idx, fg=tier_color, selectforeground=tier_color)
            self.fish_listbox.yview_moveto(scroll_pos)

        # Keep pop-out PricesWindow synced live if it's open
        if self._prices_win is not None and self._prices_win.is_open():
            self._prices_win.update_view(
                summary, self.price_service, val_cur, val_min, val_max, casts
            )

        if self.config.roi is None:
            self.lbl_status_dot.configure(fg=AMBER)
            self.lbl_status.configure(text=tr(lang, "status_no_roi"))
            self.btn_toggle.configure(text=tr(lang, "btn_start"))
        elif self.running and (self._popup_resized or self._energy_resized) and self._game_status == STATUS_OK:
            self.lbl_status_dot.configure(fg=AMBER)
            if self._popup_resized and self._energy_resized:
                key = "status_game_resized"
            elif self._popup_resized:
                key = "status_game_resized_popup"
            else:
                key = "status_game_resized_energy"
            self.lbl_status.configure(text=tr(lang, key))
            self.btn_toggle.configure(text=tr(lang, "btn_pause"))
        elif self.running and self._game_status == STATUS_MINIMIZED:
            self.lbl_status_dot.configure(fg=AMBER)
            self.lbl_status.configure(text=tr(lang, "status_game_minimized"))
            self.btn_toggle.configure(text=tr(lang, "btn_pause"))
        elif self.running:
            self.lbl_status_dot.configure(fg=GREEN)
            if self._game_status == STATUS_NOT_FOUND:
                status_key = "status_game_not_found"
            else:
                status_key = "status_active_full" if self.config.popup_roi else "status_active_stars"
            self.lbl_status.configure(text=tr(lang, status_key))
            self.btn_toggle.configure(text=tr(lang, "btn_pause"))
        else:
            self.lbl_status_dot.configure(fg=RED)
            self.lbl_status.configure(text=tr(lang, "status_paused"))
            self.btn_toggle.configure(text=tr(lang, "btn_start"))

    def _manual_adjust(self, star: int, delta: int) -> None:
        with self._session_lock:
            self.session.adjust_count(star, delta)
        self._refresh_stats()

    def _toggle_running(self) -> None:
        if self.config.roi is None:
            self._select_popup_roi()
            return
        self.running = not self.running
        self._user_paused = not self.running
        with self._state_lock:
            self.state_machine.reset()
        self._refresh_stats()

    def _migrate_game_anchor(self) -> None:
        """Old configs have ROIs but no anchors: adopt the current game rect per existing group."""
        try:
            rect, _minimized = self._ui_game_tracker.poll()
            if migrate_anchors(self.config, rect):
                self.config.save()
        except Exception:
            pass

    def _anchor_group(self, group: str) -> None:
        """Record the current game client rect as the anchor of the group just selected.

        Only that group's anchor changes; the other group keeps its own anchor.
        Game not found -> anchor None (group used at its absolute position).
        """
        try:
            rect, _minimized = self._ui_game_tracker.poll()
        except Exception:
            rect = None
        set_group_anchor(self.config, group, rect)

    def _select_popup_roi(self) -> None:
        was_running = self.running
        self.running = False
        self._selector_open = True
        self.root.withdraw()

        def _on_selected(popup: ROI) -> None:
            with self._state_lock:
                self.config.set_popup_roi(popup)
                self._anchor_group("popup")
                self.config.save()
                self.state_machine.reset()
                self._roi_epoch += 1
            self._selector_open = False
            self._user_paused = False
            self.running = True
            self.root.deiconify()
            self._refresh_stats()

        def _on_cancel() -> None:
            self._selector_open = False
            self.running = was_running
            self.root.deiconify()
            self._refresh_stats()

        ROISelector(
            self.root,
            on_selected=_on_selected,
            on_cancel=_on_cancel,
            prompt=tr(self.config.language, "prompt_popup"),
        )

    def _select_energy_roi(self) -> None:
        was_running = self.running
        self.running = False
        self._selector_open = True
        self.root.withdraw()

        def _on_selected(energy_roi: ROI) -> None:
            with self._state_lock:
                self.config.energy_roi = energy_roi
                self._anchor_group("energy")
                self.config.save()
            with self._session_lock:
                self.session.energy_tracker.reset_baseline()
            self._ocr_queue.put(("reset_energy_cache",))
            self._selector_open = False
            self.running = was_running or (self.config.roi is not None or self.config.popup_roi is not None)
            if self.running:
                self._user_paused = False
            self.root.deiconify()
            self._refresh_stats()

        def _on_cancel() -> None:
            self._selector_open = False
            self.running = was_running
            self.root.deiconify()
            self._refresh_stats()

        ROISelector(
            self.root,
            on_selected=_on_selected,
            on_cancel=_on_cancel,
            prompt=tr(self.config.language, "prompt_energy"),
        )

    def _select_roi(self) -> None:
        was_running = self.running
        self.running = False
        self._selector_open = True
        self.root.withdraw()

        def _on_selected(roi: ROI) -> None:
            with self._state_lock:
                self.config.roi = roi
                self._anchor_group("popup")
                self.config.save()
                self.state_machine.reset()
                self._roi_epoch += 1
            self._selector_open = False
            self._user_paused = False
            self.running = True
            self.root.deiconify()
            self._refresh_stats()

        def _on_cancel() -> None:
            self._selector_open = False
            self.running = was_running
            self.root.deiconify()
            self._refresh_stats()

        ROISelector(self.root, on_selected=_on_selected, on_cancel=_on_cancel)

    def _open_calibration(self) -> None:
        lang = self.config.language
        if self.config.roi is None:
            messagebox.showinfo(
                tr(lang, "msg_no_roi_title"),
                tr(lang, "msg_no_roi_body"),
                parent=self.root,
            )
            return
        if self._calibration_win is not None and self._calibration_win.is_open():
            self._calibration_win.win.lift()
            return
        self._calibration_win = CalibrationWindow(
            self.root,
            self.config,
            on_change=self._on_detector_config_changed,
        )
        self._cal_open = True

    def _on_detector_config_changed(self) -> None:
        with self._state_lock:
            self.detector = StarDetector(self.config.detector)
            self.state_machine.settle_seconds = self.config.detector.settle_seconds
            self.state_machine.reset_seconds = self.config.detector.reset_seconds
            self.state_machine.min_presence_seconds = self.config.detector.min_presence_seconds

    def _undo_last(self) -> None:
        with self._session_lock:
            removed = self.session.undo_last()
        if removed is not None:
            self._refresh_stats()

    def _export_session(self) -> None:
        lang = self.config.language
        with self._session_lock:
            json_path, csv_path = self.session.export_session(self.price_service)
        messagebox.showinfo(
            tr(lang, "msg_saved_title"),
            tr(lang, "msg_saved_body", json=json_path, csv=csv_path),
            parent=self.root,
        )

    def _reset_session(self) -> None:
        """Reset only session stats (fish, stars, EXP, energy, timer) while keeping selected areas."""
        lang = self.config.language
        with self._session_lock:
            has_data = self.session.total > 0 or self.session.energy_used > 0
        if has_data:
            ok = messagebox.askyesno(
                tr(lang, "msg_reset_title"),
                tr(lang, "msg_reset_body"),
                parent=self.root,
            )
            if not ok:
                return
        with self._session_lock:
            self.session.reset()
        with self._state_lock:
            self.state_machine.reset()
        self._refresh_stats()

    def _reset_areas(self) -> None:
        """Clear only selected screen ROIs (catch box & energy box) while keeping session stats."""
        lang = self.config.language
        has_areas = (
            self.config.roi is not None
            or self.config.popup_roi is not None
            or self.config.energy_roi is not None
        )
        if not has_areas:
            return
        ok = messagebox.askyesno(
            tr(lang, "msg_reset_areas_title"),
            tr(lang, "msg_reset_areas_body"),
            parent=self.root,
        )
        if not ok:
            return
        self.running = False
        with self._session_lock:
            self.session.energy_tracker.reset_baseline()
        with self._state_lock:
            self.config.roi = None
            self.config.popup_roi = None
            self.config.energy_roi = None
            self.config.popup_anchor = None
            self.config.energy_anchor = None
            self.config.save()
            self.state_machine.reset()
        self._refresh_stats()

    def _schedule_clock(self) -> None:
        with self._session_lock:
            elapsed = self.session.elapsed_formatted()
        self.lbl_timer.configure(text=elapsed)
        self.root.after(1000, self._schedule_clock)

    def _capture_worker(self) -> None:
        """High-frequency background capture & detection loop (~125 FPS).

        Runs completely independently of Tkinter window state, so minimizing the panel
        with '-' never drops a single catch.
        """
        capturer = ScreenCapturer()
        pending_name_frame: Optional[np.ndarray] = None
        pending_exp_frame: Optional[np.ndarray] = None
        latest_name_frame: Optional[np.ndarray] = None
        latest_exp_frame: Optional[np.ndarray] = None
        last_crop_refresh = 0.0
        seen_epoch = self._roi_epoch
        prev_stars_sample: Optional[np.ndarray] = None
        last_effective_stars = 0
        last_energy_poll = 0.0
        last_ocr_energy_frame: Optional[np.ndarray] = None
        last_energy_roi = None
        game_tracker = GameWindowTracker()
        last_game_poll = -1.0
        gw_status = STATUS_OK
        pop_dx = pop_dy = energy_dx = energy_dy = 0
        pop_skip = energy_skip = False
        was_pop_skip = was_energy_skip = False
        try:
            while not self._stop_event.is_set():
                t0 = time.perf_counter()

                if self._roi_epoch != seen_epoch:
                    # Catch box re-selected: forget crops/samples taken for the old ROI
                    seen_epoch = self._roi_epoch
                    pending_name_frame = None
                    pending_exp_frame = None
                    latest_name_frame = None
                    latest_exp_frame = None
                    prev_stars_sample = None
                    last_effective_stars = 0

                # Poll the game window ~2x/s (cheap ctypes calls); each area group has its own anchor.
                if t0 - last_game_poll >= 0.5:
                    last_game_poll = t0
                    try:
                        rect, minimized = game_tracker.poll()
                        new_global = decide_status(None, rect, minimized)[0]  # ok/minimized/not_found
                        p_status, n_pdx, n_pdy = decide_status(
                            anchor_to_rect(self.config.popup_anchor), rect, minimized
                        )
                        e_status, n_bdx, n_bdy = decide_status(
                            anchor_to_rect(self.config.energy_anchor), rect, minimized
                        )
                    except Exception:
                        new_global, p_status, e_status = STATUS_NOT_FOUND, STATUS_NOT_FOUND, STATUS_NOT_FOUND
                        n_pdx = n_pdy = n_bdx = n_bdy = 0
                    if (n_pdx, n_pdy) != (pop_dx, pop_dy):
                        # Reference frame for the star change-gate is stale after a move
                        prev_stars_sample = None
                    pop_dx, pop_dy, energy_dx, energy_dy = n_pdx, n_pdy, n_bdx, n_bdy
                    pop_skip = p_status == STATUS_RESIZED
                    energy_skip = e_status == STATUS_RESIZED
                    if (
                        new_global != gw_status
                        or pop_skip != self._popup_resized
                        or energy_skip != self._energy_resized
                    ):
                        gw_status = new_global
                        self._game_status = new_global
                        self._popup_resized = pop_skip
                        self._energy_resized = energy_skip
                        self._ui_dirty.set()

                global_skip = gw_status == STATUS_MINIMIZED
                skip_popup = global_skip or pop_skip
                skip_energy = global_skip or energy_skip
                if skip_popup:
                    if not was_pop_skip:
                        # Don't let a half-seen popup get confirmed after the window comes back
                        with self._state_lock:
                            self.state_machine.reset()
                        pending_name_frame = None
                        pending_exp_frame = None
                        latest_name_frame = None
                        latest_exp_frame = None
                        prev_stars_sample = None
                        last_effective_stars = 0
                        was_pop_skip = True
                    roi = name_roi = exp_roi = guard_roi = None
                else:
                    was_pop_skip = False
                    roi = shift_roi(self.config.roi, pop_dx, pop_dy)
                    name_roi = shift_roi(self.config.get_name_roi(), pop_dx, pop_dy)
                    exp_roi = shift_roi(self.config.get_exp_roi(), pop_dx, pop_dy)
                    guard_roi = shift_roi(self.config.get_popup_guard_roi(), pop_dx, pop_dy)
                if skip_energy:
                    if not was_energy_skip:
                        last_ocr_energy_frame = None
                        was_energy_skip = True
                    energy_roi = None
                else:
                    was_energy_skip = False
                    energy_roi = shift_roi(self.config.energy_roi, energy_dx, energy_dy)
                is_running = self.running
                cal_open = self._cal_open

                if roi is not None and (is_running or cal_open):
                    try:
                        frame = capturer.grab_bgr(roi)
                        sample = frame[::4, ::4]
                        frame_unchanged = (
                            not cal_open
                            and prev_stars_sample is not None
                            and prev_stars_sample.shape == sample.shape
                            and np.array_equal(sample, prev_stars_sample)
                        )
                        with self._state_lock:
                            if frame_unchanged:
                                effective_stars = last_effective_stars
                                result = None
                            else:
                                prev_stars_sample = sample.copy()
                                result = self.detector.detect(frame, build_debug_mask=cal_open)
                                effective_stars = result.stars

                                if effective_stars > 0 and guard_roi is not None:
                                    guard_frame = capturer.grab_bgr(guard_roi)
                                    if not is_fishdex_button_visible(guard_frame):
                                        effective_stars = 0
                                last_effective_stars = effective_stars

                            if (
                                is_running
                                and effective_stars > 0
                                and pending_name_frame is None
                                and name_roi is not None
                                and exp_roi is not None
                            ):
                                # Early backup crops (popup may still be animating in)
                                pending_name_frame = capturer.grab_bgr(name_roi).copy()
                                pending_exp_frame = capturer.grab_bgr(exp_roi).copy()
                                latest_name_frame = pending_name_frame
                                latest_exp_frame = pending_exp_frame
                                last_crop_refresh = t0
                            elif (
                                is_running
                                and effective_stars > 0
                                and pending_name_frame is not None
                                and name_roi is not None
                                and exp_roi is not None
                                and (t0 - last_crop_refresh) >= 0.10
                            ):
                                # Low-rate refresh so a fast close still has a recent, settled frame
                                latest_name_frame = capturer.grab_bgr(name_roi).copy()
                                latest_exp_frame = capturer.grab_bgr(exp_roi).copy()
                                last_crop_refresh = t0

                            if is_running:
                                confirmed = self.state_machine.update(effective_stars)
                                if confirmed is not None:
                                    settled = self.state_machine.last_confirm_settled
                                    if (
                                        settled
                                        and effective_stars > 0
                                        and pending_name_frame is not None
                                        and name_roi is not None
                                        and exp_roi is not None
                                    ):
                                        # Normal settled case: popup is fully drawn, grab fresh crops
                                        latest_name_frame = capturer.grab_bgr(name_roi).copy()
                                        latest_exp_frame = capturer.grab_bgr(exp_roi).copy()
                                    if pending_name_frame is not None or pending_exp_frame is not None:
                                        # Verify via fast OCR before recording -> 0% false positives.
                                        # strong = settled path AND green FISHDEX guard configured+passed.
                                        strong = settled and guard_roi is not None
                                        self._ocr_queue.put(
                                            (
                                                "catch",
                                                confirmed,
                                                latest_name_frame,
                                                latest_exp_frame,
                                                pending_name_frame,
                                                pending_exp_frame,
                                                strong,
                                            )
                                        )
                                    else:
                                        # Stars-only mode (no popup_roi configured)
                                        with self._session_lock:
                                            self.session.record_catch(confirmed, source="auto")
                                        self._ui_dirty.set()
                                    # Immediately trigger fast energy sync right after a catch
                                    if energy_roi is not None:
                                        last_energy_poll = t0 - 0.30
                                    pending_name_frame = None
                                    pending_exp_frame = None
                                    latest_name_frame = None
                                    latest_exp_frame = None
                                elif (
                                    effective_stars == 0
                                    and self.state_machine.state == TrackerState.IDLE
                                ):
                                    pending_name_frame = None
                                    pending_exp_frame = None
                                    latest_name_frame = None
                                    latest_exp_frame = None

                            if cal_open and result is not None:
                                preview_result = DetectionResult(
                                    stars=effective_stars,
                                    slot_ratios=result.slot_ratios,
                                    mask=result.mask,
                                )
                                self._latest_preview = (
                                    frame,
                                    preview_result,
                                    self.state_machine.state,
                                )
                            self._last_error = None
                    except Exception as exc:
                        with self._state_lock:
                            self._last_error = str(exc)

                # Change-gated energy polling: grab the tiny ROI every 0.30s (~0.2ms), but only run OCR when
                # the pixels differ from the last OCR'd frame. An identical frame yields an identical
                # reading, so the cached value is re-fed to the tracker (no OCR, ~0% CPU while static).
                # (also while paused / before the catch box exists, so the current value shows right after selecting)
                if energy_roi is not None and (t0 - last_energy_poll) >= 0.30:
                    last_energy_poll = t0
                    try:
                        if energy_roi != last_energy_roi:
                            last_energy_roi = energy_roi
                            last_ocr_energy_frame = None
                        energy_frame = capturer.grab_bgr(energy_roi)
                        prev = last_ocr_energy_frame
                        if prev is None or prev.shape != energy_frame.shape:
                            changed = True
                        else:
                            diff = np.abs(energy_frame.astype(np.int16) - prev.astype(np.int16))
                            changed = int(np.count_nonzero(diff.max(axis=2) > 30)) >= 6
                        if not changed:
                            self._ocr_queue.put(("energy_cached",))
                        elif not self._energy_job_pending:
                            last_ocr_energy_frame = energy_frame.copy()
                            self._energy_job_pending = True
                            self._ocr_queue.put(("energy", last_ocr_energy_frame))
                        # else: an energy OCR is still pending; retry on the next poll
                    except Exception:
                        pass

                # Adaptive rate: full speed while a popup is visible/pending or calibrating,
                # ~35 FPS while idle (min_presence_seconds is 25 ms, so never go slower than 28 ms).
                active_s = max(0.012, self.config.detector.poll_interval_ms / 1000.0)
                busy = (
                    cal_open
                    or last_effective_stars > 0
                    or self.state_machine.state == TrackerState.PENDING
                )
                interval_s = active_s if busy else max(active_s, 0.028)
                elapsed = time.perf_counter() - t0
                sleep_time = interval_s - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
        finally:
            capturer.close()

    def _ocr_worker(self) -> None:
        """Async OCR verifier (~17ms) that records catches and spent energy under lock."""
        reader = FishOCRReader()
        _set_current_thread_lowest_priority()
        # Let the window appear before the ~300ms model load; queued items wait (FIFO) and the
        # engine would load lazily on first use anyway.
        if self._stop_event.wait(1.5):
            return
        try:
            reader.warmup()
        except Exception:
            pass
        last_energy_val: Optional[int] = None
        try:
            write_info_once(
                app_runtime_dir() / "debug_failed",
                popup_roi=self.config.popup_roi or self.config.roi,
                energy_roi=self.config.energy_roi,
            )
        except Exception:
            pass
        while not self._stop_event.is_set():
            try:
                item = self._ocr_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                break
            kind = item[0]
            try:
                if kind == "catch":
                    _, stars, latest_name, latest_exp, early_name, early_exp, strong = item
                    pairs = [(latest_name, latest_exp), (early_name, early_exp)]
                    decision = resolve_catch(stars, pairs, reader.read_catch_verified, strong)
                    if decision.verification_failed:
                        save_failed_crops(app_runtime_dir() / "debug_failed", pairs)
                    if not decision.record:
                        continue
                    if decision.exp <= 0:
                        save_failed_crops(
                            app_runtime_dir() / "debug_failed", pairs[:1], prefix="noexp_"
                        )
                    if not decision.fish_name:
                        save_failed_crops(
                            app_runtime_dir() / "debug_failed", pairs[:1], prefix="noname_"
                        )
                    try:
                        log_catch(
                            app_runtime_dir() / "debug_failed",
                            decision.stars,
                            decision.raw_name,
                            decision.fish_name,
                            decision.official_stars,
                            decision.exp,
                            raw_exp=decision.raw_exp,
                        )
                        if decision.fish_name and (decision.name_changed or decision.rating_mismatch):
                            save_failed_crops(
                                app_runtime_dir() / "debug_failed",
                                [(pairs[0][0], None)],
                                prefix="namefix_",
                            )
                    except Exception:
                        pass
                    with self._session_lock:
                        self.session.record_catch(
                            stars=decision.stars,
                            source="auto",
                            fish_name=decision.fish_name,
                            exp=decision.exp,
                            is_shiny=decision.is_shiny,
                        )
                    self._ui_dirty.set()
                elif kind == "reset_energy_cache":
                    reader.reset_energy_cache()
                    last_energy_val = None
                elif kind in ("energy", "energy_cached"):
                    if kind == "energy":
                        try:
                            last_energy_val = reader.read_energy_count(item[1])
                            if last_energy_val is None:
                                save_energy_frame(app_runtime_dir() / "debug_failed", item[1])
                        finally:
                            self._energy_job_pending = False
                    energy_val = last_energy_val
                    with self._session_lock:
                        prev_cur_energy = self.session.current_energy
                        prev_energy = self.session.energy_used
                        # while paused / not started the tracker only follows the value (no counting)
                        self.session.energy_tracker.update(energy_val, counting=should_count_energy(
                                self.config.energy_roi is not None,
                                self._user_paused,
                                self._selector_open or self._cal_open,
                            ),
                        )
                        changed = (
                            self.session.current_energy != prev_cur_energy
                            or self.session.energy_used != prev_energy
                        )
                    if changed:
                        self._ui_dirty.set()
            except Exception as exc:
                with self._state_lock:
                    self._last_error = f"OCR: {exc}"
            finally:
                if kind == "catch":
                    # Don't peg a weak core with back-to-back heavy jobs.
                    time.sleep(0.02)

    def _schedule_ui_sync(self) -> None:
        if self._ui_dirty.is_set():
            self._ui_dirty.clear()
            self._refresh_stats()

        with self._state_lock:
            preview = self._latest_preview
            self._latest_preview = None
            err = self._last_error

        if err:
            self.lbl_status.configure(text=f"Hata: {err}")

        self._cal_open = bool(self._calibration_win and self._calibration_win.is_open())
        if preview is not None and self._cal_open and self._calibration_win is not None:
            frame, result, state = preview
            self._calibration_win.update_preview(frame, result, state)

        if not self._stop_event.is_set():
            ui_interval_ms = 40 if self._cal_open else 80
            self.root.after(ui_interval_ms, self._schedule_ui_sync)

    def _on_close(self) -> None:
        self._stop_event.set()
        self._ocr_queue.put(None)
        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=0.5)
        if self._ocr_thread.is_alive():
            self._ocr_thread.join(timeout=0.5)
        # Only persist overlay position when not minimized (-32000 on Windows)
        if self.root.state() == "normal":
            x, y = self.root.winfo_x(), self.root.winfo_y()
            if x > -1000 and y > -1000:
                self.config.overlay_x = x
                self.config.overlay_y = y
        self.config.save()
        self.root.destroy()
