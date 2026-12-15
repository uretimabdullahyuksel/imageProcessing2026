# Kontak Yay Kontrol (contactControl)

Dedektör tabanındaki 4 metal kontağın altında paslanmaz çelik yay (ikinci plaka) takılı mı, kameradan kontrol eder.
Hedef kurulum: 15'li kalıbın (5 x 3) üstünde sabit kamera. Program: `D:\git\urge\projects\contact_control` (ContactControl.exe).

## Nasıl çalışıyor

1. Beyaz dedektör halkaları bulunur (Hough). Beklenen yarıçap seçilen dizilimden (5x3, 4x3, ..., tek dedektör) hesaplanır.
2. Her dedektör 640 piksellik kareye kesilir. YOLO modeli (`kontak_det.onnx`) **kontak** ve **konnektör** kutularını bulur.
3. Her kontak, dedektör merkezinden dışa bakacak şekilde döndürülüp **orijinal resimden** 224 px'lik standart bir kesite
   çevrilir (kenar = 0,55 x halka yarıçapı). Sınıflandırıcı (`kontak_cls.onnx`, MobileNetV3-large, v3) **yaylı / yaysız** der.
   Eşik 0,4. Görsel ipucu: yaylı kontakta bükülü plakanın tutucu ucunda dışarı taşan küçük pürüzlü ikinci plaka görünür.
4. Kontaklar konnektörden başlayarak saat yönünde K1–K4 diye numaralanır.
5. Sonuç: bir dedektörde 4 kontaktan biri yaysızsa ya da 4 kontak bulunamazsa o dedektör NOK olur.
   Kalıpta beklenen sayıda dedektör yoksa kalıp NOK olur.

Python ve C# aynı akışı birebir uygular (`tools/pipeline.py` = `Vision/ContactInspector.cs`, sonuçların aynı olduğu kontrol edildi).

## Veri

| Kaynak | İçerik | Kullanım |
|---|---|---|
| `Desktop\kontak\kontak_yaylı`, `kontak_yaysız` (71+71) | 15'li kalıp, hepsi yaylı / hepsi yaysız (37 MP). Kutular Roboflow'dan (`teknim_kontak_yay`), resimlerle birebir örtüşüyor. | Detektör + sınıflandırıcı eğitimi |
| `Desktop\kontak\tek_kontak_yayli\|yaysiz\dedektor` (31+37, 12.05) | Tek dedektör yakın çekim | Zamana göre ilk yarısı eğitim, ikinci yarısı test |
| `contactControl\images\kontak1..4` (196, 1080p webcam, TFD-1270) | Her resimde tam 1 yaysız kontak | **Bağımsız test** (hiç eğitimde kullanılmadı) |

Eski çalışmalar (`teknim_kontak_yay*`, `yolo`): YOLO aynı anda hem kontak bulup hem sınıflandırıyordu ve resmin
genel görünüşünü öğrenmişti. Yeni resimlerde 4 kontağın hepsine aynı etiketi veriyordu (196 resmin ~5'inde doğru).

## Klasörler

- `tools/` : `common.py` (okuma, kutupsal yardımcılar), `build_from_rf.py` (Roboflow kutularından veri seti),
  `split_det.py` + `train_det.py` (kontak bulucu), `train_cls.py` + `export_cls.py` (sınıflandırıcı),
  `make_tek_yolo.py` (tekli dedektör kesitleri), `pipeline.py` (C# ile aynı akış), `eval_all.py` (bağımsız test).
- `dataset/` : üretilen veri setleri. `models/` : güncel ONNX modelleri (programa kopyalanır).
- `runs/` : eğitim çıktıları.

## Yeniden eğitim (yeni kamera resimleri gelince)

```
D:\git\venv\Scripts\python.exe tools\build_from_rf.py        # kalıp kesitleri + detektör seti
D:\git\venv\Scripts\python.exe tools\split_det.py
D:\git\venv\Scripts\python.exe tools\train_det.py            # ~3-4 saat (CPU)
set CLS_EXTRA=tek_train& set CLS_RUN=cls_v3& D:\git\venv\Scripts\python.exe tools\train_cls.py 12   # ~35 dk
D:\git\venv\Scripts\python.exe tools\eval_all.py eval_out runs\cls_v3\kontak_cls.onnx models\kontak_det.onnx
```
Yeni bir çekim ortamından etiketli kesitler `dataset\<ad>\yayli|yaysiz\*.png` olarak konup `CLS_EXTRA=<ad>` ile eklenir.
Modeller `D:\git\urge\projects\contact_control\ContactControl\ContactControl\Models\` altına kopyalanıp program yeniden yayımlanır.

## Araştırma (12.12.2026) — `research/`

`tools/build_hr.py` -> `dataset/hr` (224 px tam çözünürlük kesitler + meta.csv), `tools/exp_cls.py` deneyleri, sonuçlar `research/exp/*/res.json`.
Asıl ölçü: kalıp fotoğraflarıyla eğitilen modelin 1080p düzenekte (hiç görmediği ortam) başarısı.
Düzenek etiketleri: resim başına en yüksek p'li kontak yaysız kabul edildi; fark < 0,6 olan 34 resim "belirsiz" (eğitime alınmaz).

| Deney | Düzenek NOK (180) | kesin 146'da kaçan / alarm | çoklu işaret |
|---|---|---|---|
| A MobileNetV3-small 128 (eski) | 167 | 4 / 6 | 12 |
| B MobileNetV3-large 224 | 178 | 0 / 3 | 8 |
| E B + gri ton | 172 | 4 / 1 | 3 |
| C ResNet18 224 | 174 | 2 / 0 | 2 |
| D EfficientNet-B0 224 | 179 | 0 / 3 | 5 |
| D + düzenek (klasör bazlı 4 kat) | 178 | 0 / 1 | 3 |
| **B + düzenek (klasör bazlı 4 kat)** | 176 | **0 / 0** | **1** |

Seçilen: B, bütün veriyle (`F_mnv3l_final`) = `models/kontak_cls.onnx`. Önceki: `kontak_cls_v2.onnx`.
Not: kalıp verisinde yaylı fotoğraflar 30.04, yaysızlar 04.05 tarihli (karışıklık riski). Kalıp doğrulamasında yaylı örnek yok.
