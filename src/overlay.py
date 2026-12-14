from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from .capture import ScreenCapturer
from .config import AppConfig, ROI
from .detector import CatchStateMachine, DetectionResult, StarDetector, TrackerState
from .roi_selector import ROISelector
from .session import SessionTracker

BG_DARK = "#12151C"
BG_PANEL = "#1B202B"
BG_BTN = "#262D3D"
BG_BTN_HOVER = "#323B50"
TEXT_MAIN = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
GOLD = "#FACC15"
GREEN = "#22C55E"
AMBER = "#F59E0B"
RED = "#EF4444"


class CalibrationWindow:
    """Live preview & tuning window showing the captured ROI, gold mask, and 5-slot ratios."""

    def __init__(self, parent: tk.Misc, config: AppConfig, on_change) -> None:
        self.config = config
        self.on_change = on_change
        self.win = tk.Toplevel(parent)
        self.win.title("Kalibrasyon & Canlı Önizleme")
        self.win.configure(bg=BG_DARK)
        self.win.attributes("-topmost", True)
        self.win.resizable(False, False)

        self._photo_roi: Optional[ImageTk.PhotoImage] = None
        self._photo_mask: Optional[ImageTk.PhotoImage] = None

        tk.Label(
            self.win,
            text="Seçili Alan (5 Slot) ve Altın Renk Maskesi",
            bg=BG_DARK,
            fg=GOLD,
            font=("Segoe UI", 10, "bold"),
        ).pack(padx=12, pady=(10, 4))

        self.lbl_roi = tk.Label(self.win, bg="#000000", width=320, height=72)
        self.lbl_roi.pack(padx=12, pady=4)

        self.lbl_mask = tk.Label(self.win, bg="#000000", width=320, height=72)
        self.lbl_mask.pack(padx=12, pady=4)

        self.lbl_info = tk.Label(
            self.win,
            text="Slot oranları: -",
            bg=BG_DARK,
            fg=TEXT_MAIN,
            font=("Consolas", 9),
        )
        self.lbl_info.pack(padx=12, pady=(4, 8))

        controls = tk.Frame(self.win, bg=BG_PANEL, padx=10, pady=8)
        controls.pack(fill=tk.X, padx=12, pady=(0, 12))

        self.var_thresh = tk.DoubleVar(value=self.config.detector.slot_gold_threshold * 100.0)
        self._add_slider(
            controls,
            "Yıldız Eşiği (%)",
            self.var_thresh,
            2,
            60,
            self._apply_settings,
        )

        self.var_h_min = tk.IntVar(value=self.config.detector.hsv_lower[0])
        self._add_slider(controls, "Hue Min", self.var_h_min, 0, 60, self._apply_settings)

        self.var_h_max = tk.IntVar(value=self.config.detector.hsv_upper[0])
        self._add_slider(controls, "Hue Max", self.var_h_max, 15, 90, self._apply_settings)

        self.var_s_min = tk.IntVar(value=self.config.detector.hsv_lower[1])
        self._add_slider(controls, "Sat Min", self.var_s_min, 0, 255, self._apply_settings)

        self.var_v_min = tk.IntVar(value=self.config.detector.hsv_lower[2])
        self._add_slider(controls, "Val Min", self.var_v_min, 0, 255, self._apply_settings)

        self.var_poll_ms = tk.IntVar(value=self.config.detector.poll_interval_ms)
        self._add_slider(controls, "Tarama (ms)", self.var_poll_ms, 5, 100, self._apply_settings)

        self.var_settle_ms = tk.IntVar(value=int(round(self.config.detector.settle_seconds * 1000)))
        self._add_slider(controls, "Onay (ms)", self.var_settle_ms, 20, 400, self._apply_settings)

    def _add_slider(
        self,
        parent: tk.Frame,
        label: str,
        var: tk.Variable,
        from_: float,
        to: float,
        cmd,
    ) -> None:
        row = tk.Frame(parent, bg=BG_PANEL)
        row.pack(fill=tk.X, pady=2)
        tk.Label(
            row,
            text=label,
            width=15,
            anchor="w",
            bg=BG_PANEL,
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
            bg=BG_PANEL,
            fg=TEXT_MAIN,
            troughcolor=BG_DARK,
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

        preview_w, preview_h = 320, 72
        vis = cv2.resize(bgr, (preview_w, preview_h), interpolation=cv2.INTER_NEAREST)
        mask_rgb = cv2.cvtColor(
            cv2.resize(result.mask, (preview_w, preview_h), interpolation=cv2.INTER_NEAREST),
            cv2.COLOR_GRAY2RGB,
        )

        # Draw 5 vertical slot dividers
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
        self.lbl_info.configure(
            text=f"{ratios_txt}\nAlgılanan: {result.stars}★  |  Durum: {state.value}"
        )


class StarTrackerOverlay:
    """Compact always-on-top HUD for passive FISHAO star counting."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.config = AppConfig.load()
        self.session = SessionTracker(self.config.sessions_dir)
        self.detector = StarDetector(self.config.detector)
        self.state_machine = CatchStateMachine(
            settle_seconds=self.config.detector.settle_seconds,
            reset_seconds=self.config.detector.reset_seconds,
            min_presence_seconds=self.config.detector.min_presence_seconds,
        )

        self.running = self.config.roi is not None
        self._calibration_win: Optional[CalibrationWindow] = None
        self._cal_open: bool = False
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._catch_queue: queue.Queue[int] = queue.Queue()
        self._latest_preview: Optional[tuple[np.ndarray, DetectionResult, TrackerState]] = None
        self._last_error: Optional[str] = None

        self._build_ui()
        self._refresh_stats()

        self._worker_thread = threading.Thread(
            target=self._capture_worker, name="star-capture-worker", daemon=True
        )
        self._worker_thread.start()

        self._schedule_ui_sync()
        self._schedule_clock()

    def _build_ui(self) -> None:
        self.root.title("FISHAO Star Tracker")
        self.root.configure(bg=BG_DARK)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", self.config.overlay_alpha)
        self.root.resizable(False, False)
        self.root.geometry(f"+{self.config.overlay_x}+{self.config.overlay_y}")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Header bar
        header = tk.Frame(self.root, bg=BG_PANEL, padx=10, pady=6)
        header.pack(fill=tk.X)

        self.lbl_status_dot = tk.Label(
            header, text="●", bg=BG_PANEL, fg=GREEN, font=("Segoe UI", 10)
        )
        self.lbl_status_dot.pack(side=tk.LEFT)

        tk.Label(
            header,
            text=" FISHAO Star Tracker",
            bg=BG_PANEL,
            fg=TEXT_MAIN,
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT)

        self.lbl_timer = tk.Label(
            header,
            text="00:00:00",
            bg=BG_PANEL,
            fg=TEXT_MUTED,
            font=("Consolas", 9),
        )
        self.lbl_timer.pack(side=tk.RIGHT)

        # Status text
        self.lbl_status = tk.Label(
            self.root,
            text="",
            bg=BG_DARK,
            fg=TEXT_MUTED,
            font=("Segoe UI", 8),
            anchor="w",
        )
        self.lbl_status.pack(fill=tk.X, padx=12, pady=(6, 2))

        # Star rows (5★ down to 1★)
        rows_frame = tk.Frame(self.root, bg=BG_DARK, padx=12, pady=4)
        rows_frame.pack(fill=tk.X)

        self._count_labels: dict[int, tk.Label] = {}
        self._pct_labels: dict[int, tk.Label] = {}

        for star in (5, 4, 3, 2, 1):
            row = tk.Frame(rows_frame, bg=BG_PANEL, padx=8, pady=4)
            row.pack(fill=tk.X, pady=2)

            stars_str = "★" * star + "☆" * (5 - star)
            tk.Label(
                row,
                text=stars_str,
                bg=BG_PANEL,
                fg=GOLD,
                font=("Segoe UI", 11),
                width=7,
                anchor="w",
            ).pack(side=tk.LEFT)

            cnt_lbl = tk.Label(
                row,
                text="0",
                bg=BG_PANEL,
                fg=TEXT_MAIN,
                font=("Consolas", 11, "bold"),
                width=4,
                anchor="e",
            )
            cnt_lbl.pack(side=tk.LEFT, padx=(6, 4))
            self._count_labels[star] = cnt_lbl

            pct_lbl = tk.Label(
                row,
                text="0%",
                bg=BG_PANEL,
                fg=TEXT_MUTED,
                font=("Consolas", 9),
                width=5,
                anchor="e",
            )
            pct_lbl.pack(side=tk.LEFT)
            self._pct_labels[star] = pct_lbl

            # Quick manual +/- adjust buttons
            tk.Button(
                row,
                text="+",
                width=2,
                bg=BG_BTN,
                fg=TEXT_MAIN,
                activebackground=BG_BTN_HOVER,
                activeforeground=TEXT_MAIN,
                relief=tk.FLAT,
                font=("Consolas", 8, "bold"),
                command=lambda s=star: self._manual_adjust(s, 1),
            ).pack(side=tk.RIGHT, padx=(2, 0))

            tk.Button(
                row,
                text="-",
                width=2,
                bg=BG_BTN,
                fg=TEXT_MUTED,
                activebackground=BG_BTN_HOVER,
                activeforeground=TEXT_MAIN,
                relief=tk.FLAT,
                font=("Consolas", 8, "bold"),
                command=lambda s=star: self._manual_adjust(s, -1),
            ).pack(side=tk.RIGHT)

        # Summary bar
        summary = tk.Frame(self.root, bg=BG_DARK, padx=12, pady=6)
        summary.pack(fill=tk.X)

        self.lbl_total = tk.Label(
            summary,
            text="Toplam: 0",
            bg=BG_DARK,
            fg=TEXT_MAIN,
            font=("Segoe UI", 9, "bold"),
        )
        self.lbl_total.pack(side=tk.LEFT)

        self.lbl_avg = tk.Label(
            summary,
            text="Ort: 0.00★",
            bg=BG_DARK,
            fg=GOLD,
            font=("Segoe UI", 9, "bold"),
        )
        self.lbl_avg.pack(side=tk.RIGHT)

        # Controls row 1
        btn_row1 = tk.Frame(self.root, bg=BG_DARK, padx=12, pady=2)
        btn_row1.pack(fill=tk.X)

        self.btn_toggle = self._make_btn(btn_row1, "Duraklat", self._toggle_running)
        self.btn_toggle.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3))

        self._make_btn(btn_row1, "Alan Seç", self._select_roi).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=3
        )

        self._make_btn(btn_row1, "Kalibre", self._open_calibration).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(3, 0)
        )

        # Controls row 2
        btn_row2 = tk.Frame(self.root, bg=BG_DARK, padx=12)
        btn_row2.pack(fill=tk.X, pady=(2, 10))

        self._make_btn(btn_row2, "Geri Al", self._undo_last).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3)
        )
        self._make_btn(btn_row2, "Kaydet", self._export_session).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=3
        )
        self._make_btn(btn_row2, "Sıfırla", self._reset_session).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(3, 0)
        )

    def _make_btn(self, parent: tk.Frame, text: str, command) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            bg=BG_BTN,
            fg=TEXT_MAIN,
            activebackground=BG_BTN_HOVER,
            activeforeground=TEXT_MAIN,
            relief=tk.FLAT,
            padx=6,
            pady=4,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
            command=command,
        )

    def _refresh_stats(self) -> None:
        total = self.session.total
        for star in (5, 4, 3, 2, 1):
            cnt = self.session.counts[star]
            pct = (cnt / total * 100.0) if total > 0 else 0.0
            self._count_labels[star].configure(text=str(cnt))
            self._pct_labels[star].configure(text=f"{pct:4.0f}%")

        self.lbl_total.configure(text=f"Toplam: {total}")
        self.lbl_avg.configure(text=f"Ort: {self.session.average_stars:.2f}★")

        if self.config.roi is None:
            self.lbl_status_dot.configure(fg=AMBER)
            self.lbl_status.configure(text="Önce 'Alan Seç' ile 5 yıldız bölgesini seçin.")
            self.btn_toggle.configure(text="Başlat")
        elif self.running:
            self.lbl_status_dot.configure(fg=GREEN)
            self.lbl_status.configure(text="Pasif izleme aktif (tıklama/müdahale yok)")
            self.btn_toggle.configure(text="Duraklat")
        else:
            self.lbl_status_dot.configure(fg=RED)
            self.lbl_status.configure(text="Duraklatıldı")
            self.btn_toggle.configure(text="Başlat")

    def _manual_adjust(self, star: int, delta: int) -> None:
        self.session.adjust_count(star, delta)
        self._refresh_stats()

    def _toggle_running(self) -> None:
        if self.config.roi is None:
            self._select_roi()
            return
        self.running = not self.running
        self.state_machine.reset()
        self._refresh_stats()

    def _select_roi(self) -> None:
        was_running = self.running
        self.running = False
        self.root.withdraw()

        def _on_selected(roi: ROI) -> None:
            self.config.roi = roi
            self.config.save()
            self.state_machine.reset()
            self.running = True
            self.root.deiconify()
            self._refresh_stats()

        def _on_cancel() -> None:
            self.running = was_running
            self.root.deiconify()
            self._refresh_stats()

        ROISelector(self.root, on_selected=_on_selected, on_cancel=_on_cancel)

    def _open_calibration(self) -> None:
        if self.config.roi is None:
            messagebox.showinfo(
                "Alan Seçilmedi",
                "Kalibrasyon önizlemesi için önce 'Alan Seç' ile 5 yıldız bölgesini seçin.",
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
        removed = self.session.undo_last()
        if removed is not None:
            self._refresh_stats()

    def _export_session(self) -> None:
        json_path, csv_path = self.session.export_session()
        messagebox.showinfo(
            "Session Kaydedildi",
            f"Dosyalar oluşturuldu:\n• {json_path}\n• {csv_path}",
            parent=self.root,
        )

    def _reset_session(self) -> None:
        if self.session.total > 0:
            ok = messagebox.askyesno(
                "Session Sıfırla",
                "Mevcut session sayaçları sıfırlansın mı?",
                parent=self.root,
            )
            if not ok:
                return
        self.session.reset()
        self.state_machine.reset()
        self._refresh_stats()

    def _schedule_clock(self) -> None:
        self.lbl_timer.configure(text=self.session.elapsed_formatted())
        self.root.after(1000, self._schedule_clock)

    def _capture_worker(self) -> None:
        """High-frequency background capture & detection loop (~125 FPS)."""
        capturer = ScreenCapturer()
        try:
            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                roi = self.config.roi
                is_running = self.running
                cal_open = self._cal_open

                if roi is not None and (is_running or cal_open):
                    try:
                        frame = capturer.grab_bgr(roi)
                        with self._state_lock:
                            result = self.detector.detect(frame)
                            if is_running:
                                confirmed = self.state_machine.update(result.stars)
                                if confirmed is not None:
                                    self._catch_queue.put(confirmed)
                            if cal_open:
                                self._latest_preview = (frame, result, self.state_machine.state)
                            self._last_error = None
                    except Exception as exc:
                        with self._state_lock:
                            self._last_error = str(exc)

                interval_s = max(0.004, self.config.detector.poll_interval_ms / 1000.0)
                elapsed = time.perf_counter() - t0
                sleep_time = interval_s - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
        finally:
            capturer.close()

    def _schedule_ui_sync(self) -> None:
        updated = False
        while True:
            try:
                stars = self._catch_queue.get_nowait()
            except queue.Empty:
                break
            self.session.record_catch(stars, source="auto")
            updated = True

        if updated:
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
            self.root.after(33, self._schedule_ui_sync)

    def _on_close(self) -> None:
        self._stop_event.set()
        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=0.5)
        # Persist overlay position
        self.config.overlay_x = self.root.winfo_x()
        self.config.overlay_y = self.root.winfo_y()
        self.config.save()
        self.root.destroy()
