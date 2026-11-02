# İlk gerçek veri kontrolü — 3 Kasım 2026

Bu ilk örnek kontrolünün tarihsel kaydıdır. Sonraki aşamada tüm veri hazırlandı;
güncel durum için [tam veri raporuna](full-data-validation.md) bakın.

Kaynak: [VISEM-Tracking v2 / Zenodo 7293726](https://zenodo.org/records/7293726).
`scripts/download_sample.py` ile yalnızca `Train/11` sekansının videosu, tespit
etiketleri ve takip etiketleri indirildi. Yerel örnek yaklaşık 13.3 MB; ham veri
ve önizleme Git'e eklenmedi. Kaggle dağıtımı bu kontrolde kullanılmadı.

| Kontrol | Sonuç |
| --- | --- |
| Video | 640 × 480, 49 FPS |
| Metadata / gerçekten çözülen kare | 1470 / 1470 |
| Takip etiketi dosyası | 1470 |
| Sperm kutusu (kareler boyunca toplam) | 53854 |
| Küme kutusu (kareler boyunca toplam) | 2714 |
| Small/pinhead kutusu | 0 |
| Benzersiz takip ID'si (tüm sınıflar) | 57 |
| Denetim hatası / uyarısı | 0 / 0 |
| Önizleme | İlk 150 kare, 49 FPS; 150 kare tekrar çözülerek doğrulandı |

Takip etiketleri SHA-256 (araç tarafından dosya adları ve içeriklerinden üretilir):

```text
a1bd560d7e6b042d4337b312d49e77bc946f7c9659da26a45287d2a5d7f0011c
```

Önizlemenin 100. karesi görsel olarak incelendi; kutular, kimlikler ve izler görünür.
Bu bir model tahmini veya tüm anotasyonların uzman doğrulaması değildir. Sabit
50 FPS varsayılmamalıdır. Kutu sayıları benzersiz sperm sayısı değildir.

Yerel otomatik testler: **12 geçti**. Testler geçersiz koordinatları, yinelenen
ID'leri, eksik etiketleri, sayısal kare indekslerini, çıktı korumasını, video yazma/
okumayı ve aynı katılımcının kliplerinin birlikte bölünmesini kapsar.

Denetlenen ortam: Windows, Python 3.12.6, OpenCV 4.14.0.94, NumPy 2.5.4,
pytest 9.2.0, remotezip 0.12.6. Bağımlılıklar `pyproject.toml` içinde sürüm
aralıklarıyla tanımlıdır; bu liste test edilen ortamı kaydeder, kilit dosyası değildir.

## Henüz yapılmayanlar

- Tüm 20 sekansın denetimi ve katılımcı eşleme dosyasının doğrulanması.
- Gerçek eğitim/doğrulama/test bölmesinin sabitlenmesi. Tek örnekten bölme üretilmedi.
- YOLO eğitimi, ByteTrack, kinematik ve klinik değerlendirme.

Bir sonraki adım bütün etiketli sekansları edinmek, aynı denetimi çalıştırmak ve
katılımcı eşlemesini doğrulamaktır. Görülmemiş katılımcı değerlendirmesi için
VISEM ile ortak kimlikler ayrıca eşleştirilmelidir.
