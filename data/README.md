# Veri hazırlığı

Ham veri bu repoya eklenmez. İndirilen arşivi `data/raw/` altında açın.

Tam arşiv yerine ilk deneme için tek sekans indirmek mümkündür:

```powershell
python -m pip install -e ".[download]"
python scripts/download_sample.py --sequence 11 --output data/raw/sample
motitrack audit data/raw/sample --output output/sample-audit.json
motitrack preview data/raw/sample/11 --output output/sample-ground-truth.mp4
```

İndirme aracı varsayılan olarak resmi Zenodo arşivindeki bir videoyu ve etiketlerini alır;
6.3 GB arşivin tamamını indirmez. HTTP Range desteği gerekir. Kaynak adresi ve
dosya SHA-256 özetleri yerel `source.json` dosyasına yazılır. Bağlantı kesilirse
`--resume` ile tamamlanan dosyalar boyut ve CRC doğrulamasından sonra kullanılır.
Farklı içerikli mevcut dosyalar otomatik ezilmez. Tek örnek
eğitim/test bölmesi veya model başarısı değerlendirmesi için yeterli değildir.

## Tüm etiketli veri ve sabit bölmenin yeniden üretimi

```powershell
python scripts/download_sample.py --all --output data/raw/visem-tracking --resume
motitrack audit data/raw/visem-tracking --decode --exclusions data/splits/exclusions-v1.json --output output/full-audit.json
python scripts/freeze_dataset.py output/full-audit.json --metadata data/raw/visem-tracking/metadata/participant_related_data_Train.csv --output-dir output/reproduced-visem-v1 --seed 42
```

`--all`, 20 etiketli video ile iki etiket klasörünü ve katılımcı kaynak CSV'sini alır.
Etiketsiz ek klipler ve arşivdeki JPEG kareler indirilmez. Eğitim kareleri daha sonra
videodan çıkarılacaktır. Anonim ID eşlemesi haricinde katılımcı CSV'sinin değerleri
Git'e aktarılmaz. Dondurma aracı, CSV ID'leriyle 20 sekans ID'sinin birebir
eşleşmesini ve başarılı tam video denetimini zorunlu tutar. Bu eşleme yalnızca
resmi arşivin numaralı Train alt kümesi için geçerlidir.

Kaynak arşivde 23 numaralı videonun 174 karesi etiketsizdir. Dışlama dosyası bu
kareleri açıkça listeler: **negatif örnek olarak kullanılmazlar**. Eğitim ve
değerlendirme bu kareleri dışlamalı; zaman indekslerini sıkıştırmamalıdır. Takip
çıkarımı videonun tamamında çalışabilir, fakat eksik etiketli kareler puanlanmaz.
Eksik kareler arasında hareket analizi yapılırken gerçek zaman farkı korunmalıdır.
`split.json` da bu dışlamaları taşır. Henüz eğitim/takip kodu bulunmadığından bu
kural sonraki eğitim veri okuyucusunda ayrıca uygulanıp test edilecektir.

- Kullanıcının seçtiği dağıtım: https://www.kaggle.com/datasets/vlbthambawita/visemtracking
- Yayıncının arşivi (v2, yaklaşık 6.3 GB): https://zenodo.org/records/7293726
- Makale: https://doi.org/10.1038/s41597-023-02173-4
- Resmi kod: https://github.com/simulamet-host/visem-tracking

VISEM-Tracking veri lisansı CC BY 4.0'dır; kaynak makaleye ve veri kaydına atıf yapın.
Bu reponun MIT lisansı veri lisansını değiştirmez. Kaggle paketinin sürümü ve içeriği
indirildikten sonra ayrıca doğrulanmalıdır; farklı dağıtımların aynı olduğu varsayılmaz.

## Desteklenen dizin ve etiketler

```text
data/raw/<paket>/<sequence>/
  <video>.mp4
  images/                              # araçlar için zorunlu değil
  labels/<video>_frame_0.txt
  labels_ftid/<video>_frame_0_with_ftid.txt
```

Tarama iç içe klasörleri bulur. Her sekans klasöründe tam bir video bulunmalıdır.
Kare indeksleri sıfırdan başlar. Desteklenmeyen dosya adı/sütun yapısı hata verir;
sessizce format tahmini yapılmaz.

`labels`: `class_id x_center y_center width height`

`labels_ftid`: `feature_id class_id x_center y_center width height`

Koordinatlar [0, 1] aralığındadır. Feature ID bir **metindir**. Sınıflar:
`0=sperm`, `1=cluster`, `2=small_or_pinhead`. Sperm sınıfı klinik olarak normal
morfoloji veya hareketlilik anlamına gelmez.

Biçim, resmi deponun `labelbox_to_yolov5_sperm_BB_and_feature_ids.py` dönüştürücüsü
üzerinden doğrulandı (commit `ca06e950008cef3d558faa8a67eae51a85565e71`).
Kaynak script çalıştırılmaz; kendi etiket okuyucumuz kullanılır.

## Denetim ve bölme

```powershell
motitrack audit data/raw --output output/audit.json --participant-template output/participants.csv
```

Rapor; gerçek video FPS'sini, çözünürlüğü, metadata kare sayısını, etiket karelerini,
sınıf sayılarını, benzersiz izleri ve etiket SHA-256 özetini içerir. Eksik/fazla kare,
geçersiz koordinat, aynı karede tekrarlanan ID ve iki etiket türü arasındaki
uyumsuzluklar hata sayılır. Boş etiket dosyası sıfır nesne demektir; eksik dosya
aynı anlama gelmez. Görüntü sınırını aşan kutular uyarıdır, otomatik düzeltilmez.
`--decode` her kareyi okuyup gerçek kare sayısını metadata ile karşılaştırır.
Görüntülerin etiketlerle görsel uyumu ayrıca kontrol edilmelidir. `--exclusions`
yalnızca incelenmiş eksik karelere izin verir; etiketli veya aralık dışındaki
kareleri dışlamak hata üretir. Varsayılan denetim tüm eksik karelerde hata verir.

`participants.csv` içindeki boş `participant_id` sütununu kaynak katılımcı-video
eşlemesine göre doldurun. Video adından kimlik tahmini yapılmaz. Aynı katılımcının
bütün kliplerine aynı ID'yi yazın. Dosyada kimlik olarak yalnızca anonim veri seti
ID'leri kullanın. Eşlemeyi doğruladıktan sonra:

```powershell
motitrack split output/audit.json --participants output/participants.csv --counts 14 3 3 --seed 42 --output data/splits/participants-v1.json
```

Sayılar **katılımcı sayısıdır**. Bölme sınıf dengeli değildir; eğitimden önce sınıf
dağılımları incelenmeli, son test grubu deneylerden önce sabitlenmelidir. Eşik/model
seçiminde test grubu kullanılmaz. Oluşan JSON tohum ve girdi özetlerini saklar.
Veri/etiketler değişirse yeniden denetleyin ve yeni sürümlü bölme üretin.

## Gerçek etiket önizlemesi

```powershell
motitrack preview "data/raw/<paket>/<sequence>" --output output/ground-truth.mp4 --max-frames 150
```

Çıktı model tahmini değildir: kutu, sınıf, ID'nin son 6 karakteri ve kısa hareket
izleri gösterilir. Aynı anda görünen farklı ID'lerin kısaltmaları çakışabilir;
okuyucu ve iz eşlemesi her zaman tam ID'yi kullanır. Kesintili izler birleştirilmez.
Çıktı kaynak FPS ile yazılır. Araçlar mevcut çıktıları ezmez; yeni ad kullanın.

Kalibrasyon doğrulanmadan µm/s veya WHO sınıfı üretilmez. Bu aşama bir klinik
ölçüm/raporlama sistemi değildir.
