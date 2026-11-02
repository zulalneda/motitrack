# Sabit veri bölmeleri

`visem-v1/` resmi Zenodo 7293726 arşivinden doğrulanmış 20 katılımcının sabit
bölmesidir. Tohum 42; 14 eğitim, 3 doğrulama, 3 test katılımcısı. Hiçbir model
eğitimi veya test metriği bu seçimi etkilemedi. Yeni deneylerde bu bölmeyi koruyun.

- `participants.csv`: yalnızca kaynak anonim ID eşlemesi.
- `audit.json`: tam video çözümlemesi ve etiket denetimi.
- `split.json`: katılımcı grupları, girdi özetleri ve kare dışlamaları.
- `summary.json`: grup bazında kare ve sınıf sayıları.
- `provenance.json`: kaynak, kimlik eşlemesi dayanağı ve metadata özeti.
- `exclusions-v1.json`: kaynakta etiketi bulunmayan 174 kare için açık liste.

Dışlanan kareler negatif örnek değildir.
Test grubu model/eşik seçimi için kullanılmaz. Bu bölme makalenin 16/4 bölmesiyle
aynı değildir; skorlar doğrudan kıyaslanmamalıdır.

Komutlar ve kurallar için [veri hazırlama kılavuzuna](../README.md) bakın.
