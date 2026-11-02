# MotiTrack

Derin öğrenme ile sperm tespiti, takibi ve otomatik hareketlilik (motilite) analizi.
Mikroskop videosu → tespit (YOLO) → takip (ByteTrack) → kinematik (CASA) → WHO sınıfı → klinik rapor.

> Karar destek aracıdır; tanı koymaz.

## Mevcut durum

İlk veri hazırlama aşaması: VISEM-Tracking etiket denetimi, katılımcı bazlı
tekrarlanabilir bölme ve gerçek etiketlerden kutu/iz videosu üretimi çalışır.
Henüz tespit modeli eğitilmedi; ByteTrack, kinematik ve klinik doğrulama uygulanmadı.

## Kurulum (Python 3.10+)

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

1. Gerçek dağıtımda denetim ve görsel kontrol; katılımcı eşlemesini doğrulama.
2. Katılımcı bazlı bölmeyi sabitleme ve tek küçük YOLO modeliyle başlangıç eğitimi.
3. ByteTrack ve takip değerlendirmesi; gerçek izlerle bağımsız kinematik doğrulama.

Testler sentetik video/etiket üretir; gerçek veri indirmez ve model başarısını ölçmez.
GitHub Actions, Windows ve Linux'ta bu testleri çalıştırır. Ham videolar, model
ağırlıkları, yerel çıktılar ve erişim anahtarları Git'e eklenmez.

Resmi arşivden tek gerçek sekans da denetlendi ve önizlendi:
[ölçümler, doğrulama ortamı ve kalan işler](docs/data-validation.md).

## Ekip
Üye A: veri + tespit · Üye B: takip · Üye C: kinematik + klinik doğrulama · Üye D: entegrasyon + arayüz
