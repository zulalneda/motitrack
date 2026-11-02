# Tam veri hazırlığı — 3 Kasım 2026

## Kaynak ve kapsam

[Zenodo 7293726 v2](https://zenodo.org/records/7293726) arşivindeki
`VISEM_Tracking_Train_v4/Train` alt kümesinin 20 videosu, `labels` ve `labels_ftid`
dosyaları indirildi. Katılımcı eşlemesi için `participant_related_data_Train.csv`
alındı. Yerel toplam yaklaşık **194.5 MB**; JPEG kareler ve etiketsiz klipler
indirilmedi. Ham video/etiketler ile klinik metadata Git'te tutulmaz.

[Kaynak makale](https://doi.org/10.1038/s41597-023-02173-4) 20 farklı katılımcıdan
20 video tanımlar. Arşivdeki katılımcı CSV'sinin 20 benzersiz `ID` değeri, numaralı
20 sekans ve video adıyla birebir eşleşti. Yalnızca bu anonim kimlik sütunu
`participants.csv` olarak kaydedildi. Bu eşleme ek VISEM kliplerine otomatik
uygulanmaz; onlar için kaynak video-katılımcı eşlemesi ayrıca incelenmelidir.

## Denetim sonucu

| Ölçüm | Sonuç |
| --- | ---: |
| Sekans / katılımcı | 20 / 20 |
| Çözünürlük | 640 × 480 |
| Gerçek video metadata FPS değerleri | 48, 49, 50 |
| Metadata kare sayısı / gerçekten çözülen kare | 29.370 / 29.370 |
| Etiketli kare | 29.196 |
| Açıkça dışlanan etiketsiz kare | 174 |
| Sperm kutuları | 612.377 |
| Cluster kutuları | 21.846 |
| Small/pinhead kutuları | 22.112 |
| Toplam kutu | 656.335 |
| Sekans içi benzersiz takip ID sayılarının toplamı | 1.176 |
| Çözümlenmemiş hata | 0 |
| Belgelenmiş uyarı | 1: etiketsiz kare dışlaması |

Kutu sayıları kareler boyunca toplamdır, benzersiz hücre sayısı değildir.
Makaledeki 656.334 kutuya karşılık indirilen arşivde 656.335 kutu sayıldı; bu tek
kutu farkı gizlenmedi veya kaynak etiketler değiştirilerek giderilmedi.
Her sekansın ilk karesi kutularla birlikte yerel bir görsel tabloda incelendi.
Bu kontrol tüm anotasyonların uzman tarafından doğrulanması anlamına gelmez.

## Eksik etiketler

23 numaralı videoda 174 kare hem `labels` hem `labels_ftid` içinde yoktur.
Eksiklik arşivin dosya listesinde de doğrulandı; indirme kaybı değildir.
`data/splits/exclusions-v1.json` bütün indeksleri ve gerekçeyi içerir.
Varsayılan denetim bunları hata sayar; yalnızca açık dışlama listesi verilince
belgelenmiş uyarıya dönüşür. İndeksler ve boşluklar `split.json` içinde korunur.

Bu kareler **boş görüntü/negatif örnek olarak öğretilmez ve puanlanmaz**. Video
takibi sırasında tüm kareler işlenebilir, ancak etiketli değerlendirme maskesi
uygulanmalıdır. Zaman aralıkları yeniden numaralandırılarak sıkıştırılmamalıdır.
Henüz yazılmamış eğitim ve değerlendirme kodunda bu kurallar zorunlu olacaktır.

## Sabit bölme

Tohum **42**, sıralı katılımcı ID'lerinin karıştırılması. Model sonucu görülmeden
oluşturuldu; tüm gruplarda üç sınıfın da bulunduğu kontrol edildi. Sınıflar dengeli
değildir; özellikle testte small/pinhead sınıfı az temsil edilir. Tohum sonuçlara
göre değiştirilmedi. Sınıf başına ölçümler ve bu sınırlılık raporlanmalıdır.

| Grup | Katılımcı | Etiketli kare | Sperm | Cluster | Small/pinhead |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eğitim | 14 | 20.580 | 460.037 | 17.399 | 16.771 |
| Doğrulama | 3 | 4.380 | 90.595 | 1.012 | 4.976 |
| Test | 3 | 4.236 | 61.745 | 3.435 | 365 |

- Eğitim: 12, 15, 19, 21, 24, 29, 30, 35, 36, 38, 47, 54, 60, 82.
- Doğrulama: 13, 22, 52.
- Test: 11, 14, 23. Etiketsiz 174 kare bu gruptadır.

Katılımcılar kesişmez; bütün sekanslar tam bir kez atanmıştır. Makalenin 16 eğitim /
4 doğrulama protokolü farklıdır; buradaki skorlar o baseline'ı geçti iddiası için
doğrudan kullanılamaz. Test grubu yalnızca nihai değerlendirme içindir.

## Tekrar üretim ve kalan iş

[Veri kılavuzundaki](../data/README.md) indirme, tam denetim ve dondurma komutları
aynı sürümü yeniden üretir. Dondurma çıktıları `data/splits/visem-v1/` altındadır.
Metadata SHA-256, etiket SHA-256'ları, bölme tohumu ve girdi özetleri kaydedildi.
Git satır sonu kuralı, dondurulmuş CSV/JSON dosyalarının baytlarını korur.

Yerel **17 otomatik test geçti**; indirmeyi sürdürme, ZIP blok sınırları, tam
çözümleme, dışlama kuralları ve metadata eşlemesi de kapsanır. Testler gerçek
videoları indirmez. GPU eğitimi henüz başlatılmadı. Sonraki iş, mevcut bölmeden
YOLO eğitim girdisi üretmek ve başlangıç modelini eğitmektir.
