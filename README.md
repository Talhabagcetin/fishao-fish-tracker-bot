# FISHAO Star Tracker

FISHAO oynarken tek bir session boyunca yakaladığın **1★ – 5★** balıkları otomatik sayan, **tamamen pasif** (salt okunur) masaüstü sayacı ve mini overlay aracı.

## Nasıl Çalışır? (Neden Oyuna Müdahale Etmez?)

- **Sıfır tıklama / sıfır klavye girişi:** Hiçbir otomasyon, makro veya input göndermez.
- **Sıfır bellek / süreç erişimi:** Oyunun belleğini okumaz, process'ine bağlanmaz, ağ trafiğine dokunmaz.
- **Sadece ekran görüntüsü okuma:** İşletim sistemi seviyesinde (`mss`) yalnızca seçtiğin küçük yıldız bölgesinin piksellerini okur ve OpenCV ile yanan sarı/altın yıldızları (1–5) sayar.
- **Tekrar saymayı önleyen durum makinesi:** Balık yakalama penceresi açık kaldığı sürece aynı balığı tekrar saymaz; pencere kapandıktan sonra bir sonraki balığa hazır hale gelir. Yıldızların sırayla yanma animasyonunu (1→2→3→4→5) bekleyip sabitlenince kaydeder.

## Kurulum

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Kullanım

```powershell
python main.py
```

1. Oyunda bir balık yakalayıp yıldızların göründüğü ekranı aç.
2. Overlay üzerinden **Alan Seç** butonuna bas ve **5 yıldızın tamamını** içine alacak şekilde dikdörtgen çiz.
3. Gerekirse **Kalibre** penceresini açarak canlı maskeyi ve 5 slotun altın renk yüzdelerini kontrol et (HSV ve eşik değerlerini sürükleyerek anında ince ayar yapabilirsin).
4. Balık tutmaya devam et — overlay her yakalamada 1★–5★ sayaçlarını otomatik günceller.
5. Session sonunda **Kaydet** ile sonuçları `sessions/` klasörüne JSON ve CSV olarak dışa aktarabilirsin.

## Özellikler

- Her zaman üstte duran (always-on-top) kompakt koyu tema HUD
- 1★ – 5★ adetleri, yüzdelik dağılım, toplam balık, ortalama yıldız ve session süresi
- Canlı kalibrasyon ve HSV / slot eşiği önizleme penceresi
- Manuel `+` / `-` düzeltme ve **Geri Al (Undo)** desteği
- JSON ve CSV dışa aktarma

## Testler

```powershell
python -m unittest discover -s tests -v
```
