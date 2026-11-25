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
| **yolov8s-e40-960** | **YOLOv8s** | **960** | **40** | **0,676** | **0,511** | **0,492** | **0,174** |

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
