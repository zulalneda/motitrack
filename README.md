# MotiTrack

Derin öğrenme ile sperm tespiti, takibi ve otomatik hareketlilik (motilite) analizi.
Mikroskop videosu → tespit (YOLO) → takip (ByteTrack) → kinematik (CASA) → WHO sınıfı → klinik rapor.

> Karar destek aracıdır; tanı koymaz.

## Kurulum
```
pip install -e ".[ml,app,dev]"
```

## Yapı
Bkz. [docs/](docs/) ve proje planı. Modüller: `detection`, `tracking`, `kinematics`, `validation`, `app`.

## Ekip
Üye A: veri + tespit · Üye B: takip · Üye C: kinematik + klinik doğrulama · Üye D: entegrasyon + arayüz

## Veri
Bkz. [data/README.md](data/README.md).
