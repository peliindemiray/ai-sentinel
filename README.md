# AI Sentinel — BİL493 prototipi

Açıklanabilir Çok Modlu Yapay İçerik Tespit ve Doğrulama Platformu.
Türkçe metin (Human / AI-Generated / Hybrid), görsel (Real / AI-Generated) ve PDF analizi;
Integrated Gradients ve Grad-CAM açıklamaları; misafir/üye akışı, geçmiş, favoriler,
karşılaştırma (arayüzde şimdilik gizli, `frontend/src/features.js`) ve PDF rapor.
Arayüzde değişiklik yaptıktan sonra: `arayuz_derle.bat`.

```
ai-sentinel/
├─ backend/                 FastAPI + SQLite + model servisleri
│  ├─ app/api/              HTTP uç noktaları (ince katman)
│  ├─ app/services/         iş kuralları: analiz, üyelik, saklama, rapor
│  ├─ app/ml/               BERTurk+IG, TF-IDF, ConvNeXt+Grad-CAM, PDF ayrıştırıcı
│  ├─ models/               eğitilmiş modeller buraya kaydedilir (git'e eklemeyin)
│  ├─ samples/              demo örnekleri (yerelde üretilir, depoya eklenmez)
│  └─ tests/                birim testleri (pytest)
├─ frontend/                React (Vite) arayüzü
├─ training/                veri hazırlama ve eğitim scriptleri
├─ scripts/                 demo örnekleri ve uçtan uca smoke test
└─ docs/                    ekip içi belgeler (depoya eklenmez)
```

---

## 1. Kurulum (Windows 11, bir kez)

Gerekenler: **Python 3.12** (python.org — Microsoft Store sürümü değil; kurulumda
"Add python.exe to PATH" işaretli), **Node.js LTS** (nodejs.org), NVIDIA sürücüsü.

**Kolay yol:** proje klasöründeki `kurulum.bat` dosyasına çift tıklayın. Sanal ortamı oluşturur,
PyTorch (CUDA), Python paketlerini ve arayüzü kurar, arayüzü derler ve birim testlerini çalıştırır.
Sonra sunucu için `demo_baslat.bat`. Zip'i önce **tamamen çıkarın** (sağ tık → "Tümünü ayıkla");
zip penceresinin içinden çift tıklanan .bat dosyası proje dosyalarını göremez.

**Ekran kartı:** Eğitimi RTX 4070'li bilgisayarda yapın. 4 GB'lık kartlarda (ör. GTX 1650 Ti) eğitim
yavaştır ve bellek hatası verebilir; o kartta demo çalıştırmak sorun değildir (açıklama hesabı belleğe göre
kendini ayarlar). Eğitilen `backend/models/` klasörü başka bilgisayara kopyalanınca doğrudan çalışır.

**Elle kurulum** (PowerShell, proje klasöründe):

```powershell
# 1) Sanal ortam (proje kökünde tek ortam: backend + eğitim)
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
# "running scripts is disabled" hatası alırsanız bir kez:
#   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
$env:PYTHONUTF8 = "1"

# 2) PyTorch (GPU sürümü) — komutu https://pytorch.org/get-started/locally adresinden
#    Windows + Pip + CUDA seçerek alın. Örnek:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # True ve RTX 4070 görmelisiniz

# 3) Diğer paketler
pip install -r backend\requirements.txt -r training\requirements-train.txt

# 4) Arayüz paketleri
cd frontend
npm install
cd ..
```

Birim testleri (model gerektirmez, 18 test): `cd backend; python -m pytest -q; cd ..`

---

## 2. Metin modelini eğitme

**Kolay yol (çift tıklama):**
1. Öykü'nün `dataset.csv` dosyasını `training\data\` klasörüne koyun (gerçek insan metinleri buradan alınır).
2. Ollama açıkken `veri_uret.bat` → gerçek AI ve Hybrid örnekleri üretir (`training\data\generated\all_articles.csv`).
   Model ve pasaj sayısı dosyanın başındaki `MODEL` / `PASAJ` satırlarından değiştirilir. Yarıda kalırsa tekrar
   çalıştırın; kaldığı yerden devam eder.
3. `metin_modeli_egit.bat` → veri hazırlama + TF-IDF + BERTurk (GPU belleğine göre otomatik ayar).

Not: Eski `dataset.csv` içindeki `ai`/`hybrid` satırları yer tutucudur (ters çevrilmiş metin + "[Yerel_Model_A Tam AI]"
etiketi); `prepare_dataset.py` bunları otomatik çıkarır. Yalnız `human` satırları kullanılır.

**Elle:** girdi, veri üretiminin çıktısı olan `all_articles.csv` dosyasıdır.

```powershell
# a) Etiket eşleme + temizlik + KAYNAK BAZLI %70/%15/%15 bölme
python training\text\prepare_dataset.py --input "C:\...\output\all_articles.csv"
#   Birden fazla CSV verilebilir. Sınıf dağılımı ve uzunluk uyarılarını okuyun.

# b) Baseline: TF-IDF + Logistic Regression (CPU'da saniyeler)
python training\text\train_tfidf.py

# c) BERTurk (RTX 4070'te birkaç dakika/epoch)
python training\text\train_transformer.py
#   Bellek yetmezse:  --batch-size 4 --grad-accum 4   veya   --max-len 256

# d) (İsteğe bağlı) karşılaştırma modelleri — rapordaki model karşılaştırma tablosu için
python training\text\train_transformer.py --model xlm-roberta-base --out backend\models\text\xlmr
python training\text\train_transformer.py --model dbmdz/distilbert-base-turkish-cased --out backend\models\text\distilberturk
```

Her eğitim sonunda terminalde **SRS başarı ölçütleriyle karşılaştırma tablosu** yazdırılır ve model
klasörüne `metrics.json`, `confusion_matrix.png`, `egitim_egrisi.png` kaydedilir. Bunları raporun
"Sonuçlar" bölümünde kullanabilirsiniz. Backend `backend/models/text/berturk` varsa onu, yoksa
`tfidf`'i otomatik yükler.

## 3. Görsel modelini eğitme

```powershell
# a) AIGC-Detection-Benchmark'tan dengeli alt küme (32 GB'ın tamamı indirilmez; ~1-2 GB)
python training\image\download_subset.py --total 6000
#   Görülmemiş üretici testi için:  --holdout-generators Midjourney

# b) ConvNeXt-Tiny ince ayarı (RTX 4070'te ~10-20 dk)
python training\image\train_cnn.py
#   Karşılaştırma:  --arch resnet50   /   --arch efficientnet_b0
#   Windows'ta DataLoader hatası olursa:  --workers 0

# c) Dayanıklılık testi (NFR-17: JPEG-50, %50 boyut, Gauss bulanıklığı)
python training\image\evaluate_robustness.py
```

## 4. Demo örnekleri

Modeller eğitildikten sonra test kümesinden örnek ve karışık içerikli bir demo PDF'i üretin:

```powershell
python scripts\export_demo_samples.py --per-class 2
```

Örnekler "Hakkında > Örnek analizler" bölümünde gerçek etiketleriyle görünür.

## 5. Çalıştırma

**Geliştirme (iki terminal):**

```powershell
# Terminal 1
cd backend; python run.py              # http://127.0.0.1:8000/docs  (Swagger API belgeleri)
# Terminal 2
cd frontend; npm run dev               # http://localhost:5173
```

**Demo (tek komut, tek adres):**

```powershell
cd frontend; npm run build; cd ..
cd backend; python run.py              # arayüz + API: http://127.0.0.1:8000
```

Açılışta terminalde hangi modellerin yüklendiği ve cihaz (cuda/cpu) yazılır.

## 6. Uçtan uca test (rapor için kanıt)

Sunucu açıkken ayrı terminalde:

```powershell
python scripts\smoke_test.py --perf 100
```

40 civarı test FR/NFR kimlikleriyle çalışır; sonuç `scripts/smoke_test_sonuc.md` dosyasına yazılır
(rapordaki test tablosuna doğrudan konabilir). `--perf 100` NFR-01/02 süre ölçümünü yapar.

## 7. Yapılandırma (`backend/.env`, isteğe bağlı)

`backend/.env.example` dosyasını `.env` olarak kopyalayıp değiştirebilirsiniz. Örneğin demo sırasında
saklama kuralını göstermek için `AIS_CONTENT_HOURS=0.05` (3 dakika) ve `AIS_RETENTION_INTERVAL=30`.

## Bilinen sınırlar (raporda dürüstçe belirtin)

- Sonuçlar **pilot** sonuçtur: küçük veri, tek üretici (Gemma 3n) ağırlıklı Türkçe veri.
- Dil denetimi `langdetect` ile yapılır; SRS'deki fastText lid.176 için `backend/models/lid.176.ftz`
  dosyasını koyup `pip install fasttext-wheel` kurmanız yeterli, kod otomatik geçer.
- OCR ve PDF metadata analizi kapsam dışıdır (SRS 1.1.2).
- HTTPS dağıtım ortamında ters vekil sunucu ile sağlanır; yerel demo HTTP'dir (`AIS_COOKIE_SECURE=true`).
