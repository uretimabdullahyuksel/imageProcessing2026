# Kontak Yay Kontrol (contactControl)

Program, dedektör tabanındaki metal kontakların altında paslanmaz çelik yayın (ikinci plaka) takılı olup olmadığını kameradan kontrol eder.
Hedef kurulum: 15'li kalıbın (5 x 3) üstünde bir kamera. Standart modelde dedektör başına 4 kontak var, 40xx modelinde 3.

- Program: `D:\git\urge\projects\contact_control` (ContactControl.exe). Launcher ile dağıtılıyor.
- Bu klasör: araştırma, veri, eğitim ve test script'leri.

Python akışı (`tools/pipeline.py`) ile C# akışı (`Vision/ContactInspector.cs`) aynı adımları birebir uygular.
Her değişiklikten sonra ikisinin aynı resimlerde aynı sonucu verdiği kontrol edilir: C# tarafında `ContactControl.exe --toplu <klasör> 5 3 <çıktı.csv>`.

## Nasıl çalışıyor

1. **Dedektörleri bulma**
   - Hough ile daireler aranır. Beklenen yarıçap seçilen dizilimden (5x3, ..., tek dedektör) hesaplanır.
   - Siyah dedektörler sık dizildiğinde ya da görüntü karanlık olduğunda daire kayabiliyor. Bu yüzden 4 kontağı tam bulunamayan yerlerde kontaktan bulma devreye girer (`locate` / `merge_located`, C#'ta `Locate` / `MergeLocated`).
   - Kontaktan bulma şöyle çalışır:
     - Kontaklar bütün görüntüde, yarı örtüşen 640 piksellik karolarla aranır (karo başına 0° ve 180°).
     - Her kontak, merkezden rho uzaklığındaki bir halkaya oy verir.
     - Merkez adayları kontak desteğiyle puanlanır. Destek sayılmak için kontak halkaya yakın olmalı, kutusu halkaya teğet durmalı ve kontaklar arasında ~90° aralık olmalı.
     - Seçim açgözlüdür ve her kontak tek bir dedektöre ait olur. Merkez, en küçük kareler daire uydurmasıyla inceltilir.
   - Hough ile 4 kontağı tam bulunan dedektörlere dokunulmaz.
2. **Kontakları bulma**
   - Her dedektör 640 piksellik kareye kesilir (yarı genişlik = 1,10 x yarıçap).
   - YOLO26n modeli (`kontak_det.onnx`) **kontak** ve **konnektör** kutularını bulur.
   - Kare 0, 90, 180 ve 270 derece döndürülerek 4 kez aranır.
   - Merkeze uzaklığı diğer kontakların ortancasının 0,70'inden küçük olan kutu atılır. Bu, 40xx'teki delik ve PCB'nin kontak sanılmasını önler.
3. **Sınıflandırma**
   - Her kontak, dedektör merkezinden dışa bakacak şekilde döndürülür ve **orijinal resimden** 224 piksellik standart bir kesite çevrilir.
   - Kesit ölçeği: kenar = 0,55 x R, R = kontakların merkeze ortanca uzaklığı / 0,72. Böylece daire yanlış ya da ürün farklı olsa da kesit ölçeği eğitimdekiyle aynı kalır.
   - MobileNetV3-large modeli (`kontak_cls.onnx`) **yaysız olasılığı** verir. **0,4** ve üstü yaysız sayılır. Şüphede NOK tercih edilir, çünkü kaçan yaysız ürün daha pahalı.
   - Görsel ipucu: yaylı kontakta, bükülü plakanın tutucu ucunda dışarı taşan küçük pürüzlü ikinci plaka görünür.
4. **Sonuç**
   - Kontaklar konnektörden başlayarak saat yönünde K1–K4 diye numaralanır. Konnektör bulunamazsa numaralama yukarıdan başlar.
   - Şu durumlarda dedektör NOK olur:
     - bir kontak yaysızsa;
     - beklenen sayıda kontak bulunamadıysa ("?");
     - 40xx'te 4 kontak varsa ("FAZLA KONTAK").
   - Kalıpta beklenen sayıda dedektör yoksa kalıp NOK olur.
5. **Düzeltme (SONUÇ YANLIŞ - DÜZELT)**
   - Operatör yanlış kontağa tıklayarak sonucu düzeltir.
   - `C:\Kontak Kontrol Sonuçları\Duzeltmeler\<tarih>\` altına 3 dosya yazılır: fotoğraf, işaretli fotoğraf ve `.json`. JSON'da her kontağın merkezi, kutusu, model kararı ve doğru etiketi orijinal piksel cinsinden bulunur.
   - Bu klasör yeniden eğitimin ana veri kaynağıdır.

## Veri

| Kaynak | İçerik | Etiket | Kullanım |
|---|---|---|---|
| `Desktop\kontak\kontak_yaylı`, `kontak_yaysız` (71+71) | 15'li kalıp, 37 MP. Kutular Roboflow'dan (`teknim_kontak_yay`). | Kalıp ya tamamen yaylı ya tamamen yaysız | Kontak bulucu ve sınıflandırıcı eğitimi, kalıp testi |
| `Desktop\kontak\tek_kontak_yayli\|yaysiz` (31+37) | Tek dedektör, yakın çekim | Klasör | Zamana göre ilk yarı eğitim, ikinci yarı test |
| `images/kontak1..4` (196, 1080p webcam) | Düzenekte tek dedektör, her resimde tam 1 yaysız | Resimdeki en yüksek olasılıklı kontak yaysız kabul edilir. Farkı 0,6'dan küçük olanlar belirsiz sayılır, eğitime alınmaz. | Rig testi |
| `images/af` (38 görünüm) | AF-1010D 15'li kalıp, farklı açılar ve video kareleri. Bazı kontaklar yaysız. | Aynı kontağın (satır, sütun, K) bütün görünümlerdeki çoğunluk kararı (`build_af.py`) | Eğitim. `video8` kareleri test için ayrıldı. |
| `doc/Kontak Kontrol Sonuçları` (11 fotoğraf, 14.12.2026) | İlk saha testi: laptop kamerası, siyah detektörler, aşırı pozlama | Kullanıcıya göre hepsi yaylı (`build_field.py`) | Eğitim. 4 fotoğraf test için ayrıldı. |
| `doc/3 kontak/yaylı`, `yaysız` (37+38, 15.12.2026) | 40xx (TFD-4030, 3 kontak) 15'li kalıp, telefon, 4000x2252. Yakın çekimler (7+10) kullanılmıyor. | Yaylı klasörü hepsi yaylı. Yaysız: ilk fotoğraf elle işaretlendi (`label_clicks.py`), diğerlerine detektör bazında SIFT ile taşındı (`propagate_labels.py` → `etiket_oneri.json`, kullanıcı kontrol etti). | `eval_k3.py` kesit + test. Test = ayrı çekim oturumları (yaysız ≥ 142522, yaylı ≥ 142802). |

Üretilen kesitler (`dataset/hr/img`, `dataset/cls_all` vb.) repoda değil. Script'lerle yeniden üretilir. Etiket ve csv dosyaları repoda:

| Dosya | İçerik |
|---|---|
| `dataset/hr/meta.csv` | kalıp, tek dedektör ve rig kesitleri |
| `meta_af.csv` | AF kalıbı kesitleri |
| `meta_field.csv` | saha kesitleri |
| `dataset/k3/k3_meta.csv` | 40xx (3 kontak) kesitleri (`NCONT=3 python tools/eval_k3.py models/kontak_cls.onnx dataset/k3` ile üretilir) |

Eski çalışmalar (`teknim_kontak_yay*`, `yolo`): YOLO hem kontak bulup hem sınıflandırıyordu ve resmin genel görünüşünü öğrenmişti.
Yeni resimlerde 4 kontağın hepsine aynı etiketi veriyordu; 196 resmin yaklaşık 5'inde doğruydu. Bu yüzden iki aşamalı yapıya geçildi.

## Modeller ve eğitim

**Kontak bulucu** `models/kontak_det.onnx`:
- YOLO26n, 640 piksel giriş.
- 941 eğitim ve 151 doğrulama karesiyle eğitildi (`build_from_rf.py`, `split_det.py`, `train_det.py`). Doğrulamada mAP50 0,984.
- Saha görüntüleriyle henüz eğitilmedi.

**Sınıflandırıcı** `models/kontak_cls.onnx`:
- MobileNetV3-large, 224 piksel giriş. Eğitim ve deney script'i `tools/exp_cls.py`.
- **İnce ayar** (`finetune2` kipi): önceki sürümün `.pt` dosyasından başlanır. 4 tur, öğrenme hızı 2e-4, CPU'da yaklaşık 30 dakika.
- **Dengeleme:** her (kaynak, sınıf) grubu eşit ağırlık alır. Böylece kesit sayısı çok olan kalıp verisi küçük kaynakları ezmez.
- **Sahaya benzetme** (`field_like`): saha dışı örneklerin %40'ı küçültülür, bulanıklaştırılır ve aşırı pozlanır. Amaç, sahada yaysız örnek yokken modelin "saha görüntüsü = yaylı" diye öğrenmesini önlemek.
- `finetune2` kipi her eğitimden önce ve sonra şu testleri yazar: ayrılmış saha fotoğrafları, AF video8, kalıp doğrulama ve sahaya benzetilmiş yaysız testi.

| Sürüm | Deney | Eklenen | Dosya |
|---|---|---|---|
| v3 | `F_mnv3l_final` | kalıp, tek dedektör, rig (belirsizler hariç) | `kontak_cls_v3.onnx` |
| v4 | `G_ft_af` | AF kalıbı, çoğunluk oyu etiketiyle | `kontak_cls_v4.onnx`, `kontak_cls_v4.pt` |
| v5 | `H_ft_field` | saha (544 kesit, eski konumlama) | `kontak_cls_v5.onnx` |
| **v6** | `H2_final` | saha (632 kesit, kontaktan konumlamayla). Bütün veri, ayrılan test fotoğrafları dahil. | `kontak_cls.onnx`, `kontak_cls_v6.pt` |

## Sonuçlar (v6, tam akış, `eval_tray.py` ve saha testi)

| Test | v4 | v6 |
|---|---|---|
| Saha 11 fotoğraf, yanlış alarm (kontak) | 140 / 544 | **0 / 630** |
| Saha, 4 kontağı bulunamayan detektör | 40 / 165 | **19 / 165** (çoğu kadrajda kesik) |
| Yaylı kalıplar, yanlış alarm (kontak) | 10 / 2728 | 7 / 2752 |
| Yaysız kalıplar, yakalanan kontak | 1810 / 1812 | 1819 / 1824 |
| AF video8 (eğitimde yok), uyumlu | 596 / 600 | 596 / 600 |
| Rig, yakalanan yaysız resim | 194 / 196 | 192 / 196 |

v6'nın tarifiyle eğitilen ama 4 saha fotoğrafı teste ayrılan deney `H2_field`: bu 4 fotoğrafta 0 / 230 yanlış alarm.

## 40xx (3 kontak) modeli, 15.12.2026

**Ayrı model:** `models/kontak_cls_40xx.onnx` (`S1_final`). Uygulamada 40xx modu seçilince bu model, standart modda v6 kullanılır.
- Neden ayrı: tek modelde 3 kontak verisinin ağırlığı artınca 4 kontaklı yaysız kalıpta kaçan artıyordu (1815 → 1795-1803 / 1820), azalınca 3 kontakta yanlış alarm (37 / 689). 40xx'in yaylı kontağı standart yaysız kontağa benziyor.
- Tarif: v6'dan `finetune2`, `K3_W=4` (3 kontak kaynağının ağırlığı), 4 tur. `S1_k3w4` = test oturumları ayrılmış, `S1_final` = bütün veri.

**Akış farkları (yalnız 40xx modunda, `NCONT=3` / `expectedContacts == 3`; standart mod değişmedi):**
- Kırmızı parça: kutuda doygun kırmızı piksel > %3 ise kontak değil (`drop_red` / `DropRed`, tüm görüntü taramasında da).
- Komşu kontağı: her kontak, merkezine yarıçapa oranla en yakın dedektöre ait (sık dizili kalıpta komşunun kontağı sahte "4 KONTAK" veriyordu).
- 40xx gövdesinde 90° aralıklı 4 yuva var, 3'ü kullanılır. 3'ten fazla kutu varsa: 4'ü kare düzen kuruyorsa gerçek fazla kontak ("FAZLA KONTAK"), değilse 90° düzenine uyan en güvenli 3'lü (`fit_40xx` / `Fit40xx`).

| 40xx test oturumları (eğitimde yok), tam akış | v6 | S1 |
|---|---|---|
| Yaysız kontak yakalanan | 96 / 119 | **119 / 119** |
| Yaysızlı dedektöre NOK | 96 / 105 | **105 / 105** |
| Yaylı kontak yanlış alarm | 15 / 689 | **4 / 686** |
| Tam yaylı dedektöre yanlış NOK | 6 / 163 | **1 / 160** |

C# (`--toplu <klasör> 5 3 <csv> 3`), tüm tam kalıp fotoğrafları, son model: 472 / 472 yaysız yakalandı, 453 yaylı dedektörde 6 yanlış NOK, 855 dedektörün 839'unda 3 kontak (12'sinde 2 = "?"). Python ile 58 fotoğrafın 56'sı aynı.

**Açık:** test fotoğrafları eğitimle aynı 15 detektör (farklı oturum/açı). Sahadan farklı 40xx detektörlerle ve saha kamerasıyla doğrulanmalı.

**Açık eksik:** sahada yaysız örnek yok. Modelin saha kamerasında yaysızı yakaladığı henüz gerçek fotoğrafla ölçülmedi.

Hız: tam bulunan kalıpta yaklaşık 3 saniye. Kontaktan konumlama çalışırsa yaklaşık 6 saniye (C#, 8 çekirdekli laptop).

## İyileştirme döngüsü

1. **Sahada:** yanlış sonuçlar DÜZELT ekranında tıklanıp kaydedilir. Doğru sonuçlar da kaydedilmeli, özellikle bilerek yaysız bırakılan kalıplar. `Duzeltmeler` klasörü getirilir.
2. **Kesit çıkarma:** fotoğraflar `doc/` altına konur, `build_field.py` ile kesit çıkarılır.
   - **Dikkat:** script şu an bütün kontakları yaylı (etiket 0) kabul ediyor.
   - Yaysız örnekler gelince etiketler düzeltme dosyalarından okunmalı: kontak merkezine en yakın JSON kontağının `yaysiz` alanı.
   - Test için ayrılacak fotoğraflar script'teki `TEST` listesine yazılır.
3. **İnce ayar** (önce test fotoğrafları ayrılarak):
   ```
   D:\git\venv\Scripts\python.exe tools\exp_cls.py <ad> mnv3l 224 4 finetune2 models\kontak_cls_v6.pt
   ```
   Çıktı: `research/exp/<ad>/log.txt`, `model.pt`, `kontak_cls.onnx`.
4. **Tam akış testi:**
   ```
   D:\git\venv\Scripts\python.exe tools\eval_tray.py research\exp\<ad>\kontak_cls.onnx
   ```
   Yukarıdaki tabloyla karşılaştırılır. Bir test bile gerilerse yeni sürüm yayına alınmaz.
5. **Son model:** test iyiyse aynı komut sonuna `final` eklenerek bütün veriyle çalıştırılır.
   - Eski model `kontak_cls_vN.onnx` / `.pt` olarak saklanır.
   - Yeni `kontak_cls.onnx` şu iki yere kopyalanır: `models/` ve `D:\git\urge\projects\contact_control\ContactControl\ContactControl\Models\`.
6. **Yayın:**
   - `dotnet publish -c Release -o ..\publish_testN` ile derlenir.
   - `ContactControl.exe --toplu` ile saha fotoğraflarında Python sonucuyla aynı olduğu kontrol edilir.
   - exe `D:\git\urge\_sunucu_paketi\Releases\` altına kopyalanır, oradan sunucuya atılır.

**Öncelikler:**
1. Sahada yaysız fotoğraflar.
2. 40xx: ilk veri 15.12.2026'da geldi (yukarıda). Farklı detektörler ve saha kamerasıyla daha fazla fotoğraf.
3. "?" sürerse kontak bulucuyu saha fotoğraflarıyla eğitmek. Kutular mevcut bulgulardan yarı otomatik üretilebilir (`all_contacts` + kontrol).
4. Çekim düzeni:
   - kalıbın tamamı kadrajda olmalı;
   - görüntü aşırı pozlanmamalı;
   - kamera sabit, ışık eşit olmalı.

## Araştırma (12.12.2026), `research/`

Sınıflandırıcı mimarisi seçimi. Ölçü: kalıp fotoğraflarıyla eğitilen modelin 1080p düzenekte (hiç görmediği ortam) başarısı.

| Deney | Düzenek NOK (180) | kesin 146'da kaçan / alarm | çoklu işaret |
|---|---|---|---|
| A MobileNetV3-small 128 (eski) | 167 | 4 / 6 | 12 |
| B MobileNetV3-large 224 | 178 | 0 / 3 | 8 |
| E B + gri ton | 172 | 4 / 1 | 3 |
| C ResNet18 224 | 174 | 2 / 0 | 2 |
| D EfficientNet-B0 224 | 179 | 0 / 3 | 5 |
| D + düzenek (klasör bazlı 4 kat) | 178 | 0 / 1 | 3 |
| **B + düzenek (klasör bazlı 4 kat)** | 176 | **0 / 0** | **1** |

Seçilen: B, bütün veriyle (`F_mnv3l_final`, v3). Sonraki sürümler bunun üstüne ince ayardır.
Not: kalıp verisinde yaylı fotoğraflar 30.04, yaysızlar 04.05 tarihli; çekim tarihi sınıfla karışabilir.
