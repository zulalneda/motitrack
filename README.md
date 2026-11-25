# MotiTrack

Derin öğrenme ile sperm tespiti, takibi ve otomatik hareketlilik (motilite) analizi.
Mikroskop videosu → tespit (YOLO) → takip (ByteTrack) → kinematik (CASA) → WHO sınıfı → klinik rapor.

> Karar destek aracıdır; tanı koymaz.

## Mevcut durum

Tespit (YOLOv8s, 960 px), takip (ByteTrack), akış düzeltmeli kinematik ve WHO sınıfı, ayrıca VISEM'de
görülmemiş katılımcılarla klinik doğrulama çalışıyor. Sayılar ve sınırlılıklar: [docs/results.md](docs/results.md).
Özet: tespit test mAP@0.5 = 0,254 (ana sınıf sperm AP@0.5 = 0,684), takip test HOTA = 0,550 / IDF1 = 0,744,
ilerleyici motilite MAE = 7,99 (r = 0,85, 45 görülmemiş katılımcı). İlerleyici olmayan sınıfı (c) güvenilir değil.
Gradio arayüzü (`python app/gradio_app.py`, `pip install -e ".[app,train]"`) izli video, WHO yüzdeleri,
PDF rapor ve CSV üretir. Hızlı/yavaş ilerleyici ayrımı laboratuvar verisiyle doğrulanamadı (VISEM yalnızca toplam
ilerleyiciyi verir).

## Google Colab ile eğitim

[Colab notebook'unu aç](https://colab.research.google.com/github/zulalneda/motitrack/blob/main/notebooks/MotiTrack_Colab.ipynb).
Repo özel ise notebook dosyasını GitHub'dan indirip Colab'da **Dosya → Notebook
yükle** ile açın. Notebook içindeki repo indirme adımı için salt okuma yetkili
GitHub token kullanılabilir; token kaydedilmez.

GPU çalışma zamanı seçip hücreleri sırayla çalıştırın ve Drive bağlantısını
onaylayın. İlk çalıştırma veriyi hazırlar; sonraki oturumlar Drive önbelleğini
kullanır. Beş epoch YOLOv8n deneyi, model ağırlıklarını ve sonuçlarını
`MyDrive/MotiTrack` içine kaydeder. Notebook henüz Colab GPU üzerinde çalıştırılarak
doğrulanmadı; hücrelerin Python sözdizimi yerelde kontrol edildi.

## Yerel kurulum (Python 3.10+)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
motitrack --help
python -m pytest -q
```

Aktivasyon engellenirse `.venv/Scripts/python -m motitrack.cli --help` kullanın.
Linux/macOS'ta aktivasyon: `source .venv/bin/activate`.
Bu aşama GPU gerektirmez. Veri indirme, dizin yapısı, denetim ve önizleme
komutları için [veri hazırlama kılavuzunu](data/README.md) izleyin.

## Sıradaki adımlar

1. Sabit bölmeye ve etiket dışlamalarına uyan eğitim karelerini videolardan çıkarma.
2. Tek küçük YOLO modeliyle başlangıç eğitimi ve doğrulama grubu üzerinde ayar seçimi.
3. ByteTrack ve takip değerlendirmesi; gerçek izlerle bağımsız kinematik doğrulama.

Testler sentetik video/etiket üretir; gerçek veri indirmez ve model başarısını ölçmez.
GitHub Actions, Windows ve Linux'ta bu testleri çalıştırır. Ham videolar, model
ağırlıkları, yerel çıktılar ve erişim anahtarları Git'e eklenmez.

Resmi arşivden tek gerçek sekans da denetlendi ve önizlendi:
[ölçümler, doğrulama ortamı ve kalan işler](docs/data-validation.md).

**Tüm veri hazırlığı tamamlandı:** 20 video, 29.370 çözülen kare, 29.196 etiketli
kare; kaynakta etiketi olmayan 174 kare açıkça dışlandı. Katılımcı eşlemesi
doğrulandı ve [14/3/3 bölmesi](data/splits/visem-v1/split.json) sabitlendi.
[Tam veri raporu ve sınıf dağılımları](docs/full-data-validation.md).

## Ekip
Üye A: veri + tespit · Üye B: takip · Üye C: kinematik + klinik doğrulama · Üye D: entegrasyon + arayüz
