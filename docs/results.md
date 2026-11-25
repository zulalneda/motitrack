# Deney sonuçları

Tüm sayılar `output/` altındaki JSON kayıtlarından alınmıştır (git'e girmez; ağırlıklar ve ham çıktılar
yerelde). Bölme `data/splits/visem-v1` (katılımcı bazlı 14 / 3 / 3). Model seçimi yalnızca **val**
grubuna bakılarak yapıldı; **test** grubu seçilen tek model için bir kez değerlendirildi.

## 1. Tespit (VISEM-Tracking)

Makale baseline'ı (YOLOv5 ailesi): mAP@0.5 = 0,223, mAP@0.5:0.95 = 0,078. Makalenin bölmesi ve
protokolü farklıdır; kıyas yaklaşıktır.

Model seçimi için eğitim sırasında val, her 4. kareyle (1096 görüntü) hızlandırıldı. Aşağıdaki skorlar
**tam val** (4380 kare), `conf=0.001`, ilgili eğitim çözünürlüğünde:

| Run | Model | imgsz | Epoch | P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|---|---|
| yolov8n-pilot-v1 | YOLOv8n | 640 | 5 | 0,375 | 0,366 | 0,343 | 0,123 |
| yolov8n-e20-640 | YOLOv8n | 640 | 20 | 0,480 | 0,366 | 0,344 | 0,143 |
| yolo11n-e20-640 | YOLO11n | 640 | 20 (11'de durdu) | - | - | 0,339* | 0,142* |
| yolov8s-e20-640 | YOLOv8s | 640 | 20 | 0,562 | 0,452 | 0,414 | 0,176 |
| yolov8n-e20-960 | YOLOv8n | 960 | 20 | 0,545 | 0,560 | 0,448 | 0,155 |
| **yolov8s-e40-960** | **YOLOv8s** | **960** | **40 (25'te erken durdu)** | **0,676** | **0,511** | **0,492** | **0,174** |

\* val alt kümesi (her 4. kare) skoru; tam val'de değerlendirilmedi. Pilot ve yolov8n-e20-640 tam val.

Bulgular:
- Giriş çözünürlüğü (640 → 960) YOLOv8n için mAP@0.5'i 0,344 → 0,448 yükseltti: nesneler küçük (~22 px).
- Model boyutu (n → s) 640 px'te 0,344 → 0,414 yükseltti. İkisi birleşince 0,492.
- YOLOv8n ile YOLO11n eşdeğer; daha uzun eğitim (5 → 20 epoch) tek başına anlamlı kazanç getirmedi.
- Eğitim: AdamW, mosaic/mixup kapalı, renk değişimi yok (mikroskop), amp açık. SAHI denenmedi:
  kareler zaten 640×480; yerine yüksek giriş çözünürlüğü kullanıldı.
- RT-DETR ve YOLOv8m denenmedi.

### Seçilen model (yolov8s-e40-960): test grubu (tek seferlik)

| mAP@0.5 | mAP@0.5:0.95 | P | R |
|---|---|---|---|
| 0,254 | 0,071 | 0,269 | 0,415 |

Sınıf bazında AP@0.5: sperm **0,684**, cluster 0,017, small_or_pinhead 0,062.
Val ile test arasındaki büyük fark (0,492 → 0,254) büyük olasılıkla sınıf bileşiminden gelir (doğrulanmadı):
test grubunda cluster çok (3435 kutu), pinhead az (365 kutu) ve bu iki zor sınıfın AP'si çok düşük, mAP ise
sınıf ortalaması. Her gruptaki katılımcı sayısı küçük (3), bu yüzden tek bir bölmeden genelleme yapılmamalı.
Ana sınıf (sperm) test'te de güçlüdür (AP@0.5 = 0,684). Test'e göre göreli iyileşme baseline'a karşı ≈ %14
(hedef ≥ %30 sağlanmadı).

## 2. Takip (VISEM-Tracking, gerçek ID'lere karşı)

Detektör: yolov8s-e40-960. Metrikler TrackEval (HOTA, IDF1, CLEAR/IDSW), sınıftan bağımsız, IoU eşiği 0,5.
Sayılar sekans ortalamasıdır; ID değişimi toplamdır.

Parametre taraması **val** (3 sekans) üzerinde, tespitler bir kez önbelleğe alınıp çevrimdışı birleştirildi
(`scripts/sweep_tracker.py`, 34 ayar):

| Ayar | HOTA | IDF1 | ID değişimi |
|---|---|---|---|
| ByteTrack, varsayılan (0,25 / 30 / 0,8) | 0,532 | 0,683 | 141 |
| **ByteTrack, ayarlı (0,4 / 120 / 0,9)** | **0,541** | **0,704** | **64** |
| BoT-SORT, en iyi (0,4 / 120 / 0,9, GMC yok) | 0,542 | 0,707 | 64 |

(Sütunlar: `track_high_thresh / track_buffer / match_thresh`.) BoT-SORT'un farkı 0,001 HOTA olduğundan
planın ana yöntemi ve daha basit olan **ByteTrack** seçildi. Etkili olan ayarlar yüksek `match_thresh` ve
`track_high_thresh`; `track_buffer` etkisizdi. Ayar `configs/tracking/bytetrack-tuned.yaml`.

Seçilen ayarla **test** (3 sekans, tek seferlik):

| HOTA | DetA | AssA | IDF1 | MOTA | ID değişimi |
|---|---|---|---|---|---|
| 0,550 | 0,458 | 0,672 | 0,744 | 0,478 | 47 |

Sekans bazında HOTA 0,497 (sekans 11) ile 0,577 (23) arasında; en çok ID değişimi sekans 11'de (38).
Yayımlanmış bir karşılaştırma değeri yok (plan, Bölüm 7).

## 3. Klinik doğrulama (VISEM, görülmemiş katılımcılar)

Yöntem: VISEM'deki 85 katılımcıdan, detektörün hiç görmediği 65'i takip edildi (videoların ilk 60 sn'si, 960 px,
ayarlı ByteTrack). Katılımcılar tohumlu (42) olarak **20 kalibrasyon / 45 değerlendirme** kümesine ayrıldı.
Seçilen her ayar yalnızca kalibrasyon kümesinde bulundu; değerlendirme kümesi tek seferde puanlandı.
Laboratuvar değerleri: `Progressive`, `Non progressive`, `Immotile` (%). Sistem: ilerleyici = a+b,
ilerleyici olmayan = c, hareketsiz = d (kümeler hariç, ≥ 25 kare uzunluğundaki izler, akış düzeltmeli).

Piksel boyutu yayımlanmamış (Olympus CX31 400×, UEye UI-2210C). Bu yüzden µm/piksel kalibrasyon kümesinde seçildi.
İki varyant raporlandı. WHO hız eşikleri (25 / 5 µm/s) ikisinde de sabit.

| Varyant | µm/px | min_str | immotile_vcl | Hedef | MAE | Ortalama-tahmin MAE | Pearson r | Sapma (sistem−lab) | %95 uyum sınırları | Sistematik sapma |
|---|---|---|---|---|---|---|---|---|---|---|
| varsayılan | 0,20 | 0,5 | 5 | ilerleyici | 13,22 | 15,42 | 0,77 | −10,4 | [−33,3, 12,4] | var |
| varsayılan | 0,20 | 0,5 | 5 | ilerleyici olmayan | 18,59 | 7,06 | 0,18 | +14,1 | [−20,2, 48,4] | var |
| varsayılan | 0,20 | 0,5 | 5 | hareketsiz | 10,35 | 11,50 | 0,83 | −3,7 | [−30,6, 23,3] | yok |
| **ayarlı** | **0,15** | **0,3** | **5** | **ilerleyici** | **7,99** | 15,42 | **0,85** | **+1,5** | [−18,3, 21,4] | **yok** |
| ayarlı | 0,15 | 0,3 | 5 | ilerleyici olmayan | 10,88 | 7,06 | 0,13 | −4,6 | [−30,2, 21,1] | var |
| ayarlı | 0,15 | 0,3 | 5 | hareketsiz | 10,35 | 11,50 | 0,81 | +3,0 | [−26,7, 32,8] | yok |

Grafikler: [ayarlı](assets/clinical-validation-tuned.png), [varsayılan](assets/clinical-validation-default.png).

Bulgular:
- İlerleyici motilite için ayarlı varyant MAE 7,99 verdi. Literatürdeki en iyi video tabanlı değer 8,74,
  ortalama tahmin 12,93 (Hicks vd., 2019). **Bu değerler doğrudan kıyaslanamaz**: onlar kendi protokolleriyle
  (3 katlı çapraz doğrulama, tüm katılımcılar) hesapladı; burada 45 katılımcılık tek bir bölme var. Aynı küme
  için ortalama tahmin MAE'si 15,42 ve sistem bunun belirgin altında.
- Korelasyon güçlü (ilerleyici r = 0,85, hareketsiz r = 0,81; p < 0,001). Ayarlı varyantta ilerleyici için
  sistematik sapma yok (sapma +1,5, %95 GA [−1,5, 4,6]).
- **İlerleyici olmayan (c) sınıfı çalışmıyor**: r = 0,13 (anlamlı değil) ve MAE ortalama tahminden kötü.
  Tespit gürültüsü ile gerçek kuyruk hareketi birbirinden ayrılamıyor. Mevcut sınıflandırıcı bu sınıf için
  güvenilir değil; sonuçlar yorumlanırken c ayrı tutulmalı.
- Piksel boyutu duyarlılığı yüksek: varsayılan kurallarda ilerleyici MAE'si 0,10 µm/px'te 18,6, 0,3'te 12,4,
  0,6'da 11,8. 0,15 µm/px, 40× objektif ve 6 µm kamera pikseliyle uyumlu ama bu optik düzen doğrulanmadı.
- Sınırlılıklar: `min_str` değeri (0,3) tarama aralığının alt ucunda; ayar 20 katılımcıda yapıldı;
  laboratuvar etiketleri de öznel; videoların yalnızca ilk 60 saniyesi kullanıldı; WHO hız eşikleri
  kılavuzun aslından hâlâ teyit edilmedi. Bu bir tanı aracı değil, ikinci görüş sunan karar desteğidir.
- VISEM laboratuvar verisi yalnızca toplam ilerleyici (PR), ilerleyici olmayan ve hareketsiz yüzdelerini içerir;
  WHO 6. baskıdaki hızlı/yavaş ilerleyici ayrımı yoktur. Dolayısıyla a ve b ayrı ayrı **doğrulanamadı**.
  0,15 µm/px ölçeğinde demo videolarında VAP 25 µm/s'yi neredeyse hiç geçmiyor ve "hızlı" sınıf boş kalıyor;
  hızlı/yavaş ayrımı ölçeğe doğrudan bağlı olduğundan yalnızca a+b toplamı yorumlanmalı.

## 4. Arayüz

`app/gradio_app.py` (`pip install -e ".[app,train]"`, ardından `python app/gradio_app.py`): video yükle →
renkli iz/kutu çizilmiş video, WHO yüzdeleri, tek sayfalık PDF rapor ve sperm başına kinematik CSV.
Test: RTX 4070 Laptop GPU'da 10 saniyelik VISEM klibi (960 px) yaklaşık 28 saniyede işlendi (gerçek zamandan yavaş;
ONNX/INT8 hızlandırması yapılmadı). Arayüz, kısıtları (c ve hızlı/yavaş doğrulanmadı) ekranda ve PDF'te belirtir.

