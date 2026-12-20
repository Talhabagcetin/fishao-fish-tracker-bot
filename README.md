# FISHAO Star Tracker

A **100% passive, read-only** desktop HUD overlay for **FISHAO** that tracks your fishing session statistics — **1★–5★ star counts, fish names, EXP gained, EXP per cast, and energy spent (via energy counter)** — without ever interacting with the game.

> **Fair Play / Strictly Passive:** This tool **never** sends mouse clicks, keyboard inputs, or macros, and **never** reads/modifies game memory, attaches to the game/browser process, or intercepts network traffic. It only captures small user-selected screen regions via the OS (`mss`) and runs offline OCR locally — like an automated personal notepad.

---

## Features

- **1★ – 5★ Star Tracking:** Color-coded star tiers with live distribution bars, percentages, total fish count, and average star rating.
- **Fast-Close & Zero False-Positive Detection:** Background capture thread (`~40 FPS`) captures the popup frame immediately so even ultra-fast popup closes are counted, while cream-background, `VIEW IN FISHDEX` button, and OCR verification eliminate map/UI false positives.
- **Fish Name & EXP OCR (Ignores `cm`):** Offline `rapidocr-onnxruntime` recognition (`~17–20 ms`, single-threaded so it never causes game FPS drops) reads the fish name and EXP while strictly ignoring fish length (`cm`).
- **Built-in Official FishDex Auto-Correction:** Includes `614` English ([data/fishdex.json](data/fishdex.json)) and `554` Turkish ([data/fishdex_tr.json](data/fishdex_tr.json)) FISHAO fish names to automatically correct minor OCR typos.
- **Star-Sorted Caught Fish List:** Groups catches by `(fish name, stars)`, sorted from `5★` down to `1★`, inside a compact fixed-height box with a custom dark scrollbar.
- **Energy Counter (`-1 energy = +1 cast`):** Optional energy ROI (the counter in the game's top bar) tracks energy spent per cast; energy increases (drinks/refills/regen) only re-baseline and are never counted. Uses pixel-diff gating for near-zero idle CPU.
- **EXP / Cast Metric:** Automatically calculates average EXP per cast (`Total EXP / Energy Used`, falling back to `Total EXP / Total Fish` if energy tracking is not enabled).
- **Modern Dark HUD:** Always-on-top compact overlay with **TR / EN** live language switch, **Mini Mode** collapse, reliable minimized (`-`) background tracking, manual `+/-` adjustments, **Undo**, and **JSON / CSV** session export.

---

## Installation (Windows)

Requires **Python 3.10+**.

```powershell
git clone https://github.com/Talhabagcetin/fishao-fish-tracker-bot.git
cd fishao-fish-tracker-bot

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Usage

```powershell
.\.venv\Scripts\python.exe main.py
```

1. Catch a fish in FISHAO so the catch popup is visible.
2. Click **`Balık Ekranı Seç`** / **`Select Catch Box`** and drag a rectangle tightly around the **4 edges of the catch popup**. Stars, fish name, EXP, and popup verification regions are derived automatically.
3. *(Optional)* Click **`Enerji Seç`** / **`Select Energy`** and select your energy counter (the number in the top bar, bolt/+ may be included) to track **Energy Used** and **EXP / Cast**.
4. Switch UI language anytime with the **`TR` / `EN`** button in the top-right header, or collapse to a single-line bar with **`▾`**.
5. Click **`Kaydet` / `Save`** to export your session summary and full catch history to `sessions/` (`.json` and `.csv`).

*(Need fine-tuning? Open **`Kalibre` / `Calibrate`** to inspect the live 5-slot star mask and adjust HSV, threshold, or timing sliders.)*

---

## Project Structure

```text
fishao-star-tracker/
├── main.py                  # Entry point (Windows per-monitor DPI awareness)
├── requirements.txt         # Python dependencies
├── data/
│   ├── fishdex.json         # 614 official English FISHAO fish names
│   └── fishdex_tr.json      # 554 Turkish FISHAO fish names
├── src/
│   ├── capture.py           # Passive OS-level screen region grabber (mss)
│   ├── config.py            # JSON config & popup sub-ROI geometry
│   ├── detector.py          # HSV 5-slot star detector, popup guards & state machine
│   ├── i18n.py              # TR / EN UI translations
│   ├── ocr_reader.py        # Offline batched RapidOCR + FishDex typo snapper
│   ├── overlay.py           # Modern Tkinter HUD, calibration window & worker threads
│   ├── roi_selector.py      # Fullscreen drag-to-select ROI overlay
│   └── session.py           # Session stats, energy tracker & JSON/CSV export
└── tests/
    └── test_detector.py     # Unit tests (detector, state machine, OCR parsers, energy tracker)
```

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Türkçe Özet

**FISHAO Star Tracker**, oyun oynarken tek oturumdaki **1★–5★ balık dağılımını, balık isimlerini, toplam EXP'yi, olta atışı başına EXP'yi (`EXP / ATIŞ`) ve yem üzerinden harcanan enerjiyi** sayan, tamamen pasif bir masaüstü sayacıdır.

- **Hiçbir tıklama, makro, bellek okuma veya oyuna müdahale yapmaz.**
- **`Balık Ekranı Seç`** ile yakalama penceresini tek seferde seçmen yeterlidir; **`Yem Seç`** ile yem kutusunu seçersen enerji ve `EXP / ATIŞ` da otomatik hesaplanır.
- Sağ üstten **`TR` / `EN`** dilini anında değiştirebilir, **`Kaydet`** ile oturumu `sessions/` klasörüne JSON/CSV olarak aktarabilirsin.
