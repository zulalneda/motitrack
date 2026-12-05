# MotiTrack

Derin öğrenme ile sperm tespiti, takibi ve otomatik hareketlilik (motilite) analizi.
Mikroskop videosu → tespit (YOLOv8s) → takip (ByteTrack) → akış düzeltme → kinematik (CASA) → WHO sınıfı → rapor.

> Karar destek aracıdır; tanı koymaz.

**Proje tamamlandı.** Final raporu: [docs/report/MotiTrack_Project_Report.pdf](docs/report/MotiTrack_Project_Report.pdf)
(IEEE biçimi, İngilizce). Ayrıntılı sayılar ve sınırlılıklar: [docs/results.md](docs/results.md).

## Sonuçlar (özet)

| Aşama | Veri | Sonuç |
|---|---|---|
| Tespit (YOLOv8s, 960 px) | VISEM-Tracking test, 3 katılımcı | mAP@0.5 = 0,254; sperm sınıfı AP@0.5 = 0,684 |
| Takip (ByteTrack, ayarlı) | VISEM-Tracking test | HOTA = 0,550, IDF1 = 0,744 |
| İlerleyici motilite | VISEM, 45 görülmemiş katılımcı | MAE = 7,99 puan (r = 0,84; ort. sapma +1,5); kalibrasyon ortalamasıyla tahmin 16,03 |
| 500 rastgele bölme | aynı 65 katılımcı | medyan MAE = 8,6 puan |

Sınırlılıklar (raporun 6. bölümünde ayrıntılı):

- İlerleyici olmayan sınıf (c) güvenilir değil; arayüz bunu "doğrulanmamış" olarak işaretler.
- Hareketsiz sınıfta orantılı sapma var (düşük değerler az, yüksek değerler fazla tahmin ediliyor).
- Hızlı/yavaş ilerleyici ayrımı doğrulanamadı: VISEM yalnızca toplam ilerleyiciyi veriyor.
- Mikrometre/piksel ölçeği laboratuvar verisinden kalibre edildi, optik olarak ölçülmedi; sonuçlar ölçeğe bağlı.
- Yüzdeler hücre değil iz (track) sayısına dayanıyor.
- Sistem gerçek zamandan yavaş (10 s'lik klip yaklaşık 28 s, dizüstü GPU).

## Depo yapısı

| Yol | İçerik |
|---|---|
| `src/motitrack/` | tespit, takip, akış düzeltme, kinematik, WHO sınıfı, doğrulama, rapor |
| `scripts/` | veri indirme/hazırlama, eğitim, takip değerlendirme, klinik doğrulama |
| `configs/` | tespit deneyleri, takip ve kinematik ayarları |
| `app/gradio_app.py` | Gradio arayüzü |
| `data/splits/visem-v1/` | sabitlenmiş 14/3/3 katılımcı bölmesi |
| `docs/` | sonuçlar, veri doğrulama raporları, final raporu |
| `paper/` | LaTeX taslağı (final rapordan önceki sürüm; geçerli olan `docs/report` içindeki PDF'tir) |

## Kurulum (Python 3.10+)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
motitrack --help
python -m pytest -q
```

Aktivasyon engellenirse `.venv/Scripts/python -m motitrack.cli --help` kullanın.
Linux/macOS'ta aktivasyon: `source .venv/bin/activate`. Bu aşama GPU gerektirmez.
Testler sentetik video/etiket üretir; gerçek veri indirmez ve model başarısını ölçmez.
GitHub Actions, Windows ve Linux'ta bu testleri çalıştırır.

## Arayüzü çalıştırma

```powershell
python -m pip install -e ".[app,train]"
python app/gradio_app.py
```

Arayüz izli video, WHO yüzdeleri, PDF rapor ve CSV üretir. Varsayılan ağırlık
`output/best-detector-yolov8s-e40-960.pt` yoludur; bu dosya Git'te yoktur (aşağıya bakın).

## Veri ve Git'e eklenmeyenler

Ham videolar, model ağırlıkları, önbelleğe alınmış izler (`output/`) ve erişim anahtarları
`.gitignore` ile Git dışında tutulur. Veri kümeleri:

- **VISEM-Tracking** (CC BY 4.0): 20 etiketli video. İndirme ve dizin yapısı için [veri hazırlama kılavuzu](data/README.md).
- **VISEM** (yalnızca araştırma ve eğitim amaçlı): 85 katılımcı, laboratuvar değerleri; ekip dışında paylaşmayın.

Veri hazırlığı: 20 video, 29.370 çözülen kare, 29.196 etiketli kare; kaynakta etiketi olmayan 174 kare
dışlandı. Katılımcı eşlemesi doğrulandı ve [14/3/3 bölmesi](data/splits/visem-v1/split.json) sabitlendi
([veri raporu](docs/full-data-validation.md)).

## Google Colab ile eğitim

[Colab notebook'unu aç](https://colab.research.google.com/github/zulalneda/motitrack/blob/main/notebooks/MotiTrack_Colab.ipynb).
Repo özel olduğu için notebook dosyasını GitHub'dan indirip Colab'da **Dosya → Notebook yükle** ile
açın. Repo indirme adımı için salt okuma yetkili bir GitHub token kullanılabilir; token kaydedilmez.
GPU çalışma zamanı seçip hücreleri sırayla çalıştırın ve Drive bağlantısını onaylayın; çıktılar
`MyDrive/MotiTrack` içine kaydedilir. Notebook Colab GPU üzerinde çalıştırılarak doğrulanmadı;
hücrelerin Python sözdizimi yerelde kontrol edildi.

## Ekip

Cemile Eda Kaya (23111010075) · Zübeyir Şamil Keskin (23111010027) · Zülal Neda Özmen (22111010081) · Ahmet Meriç Çanlı (22111010004)
Gazi Üniversitesi, Elektrik-Elektronik Mühendisliği — EEE485.
