# AUTSL İşaret Dili Tanıma - BLSTM (Gerçek Zamanlı)

Türk İşaret Dili (TİD) kelimelerini gerçek zamanlı olarak tanıyan derin öğrenme projesi.
AUTSL veri seti, MediaPipe Holistic landmark'ları ve Bidirectional LSTM mimarisi kullanılmaktadır.

---

## 🚀 Hızlı Başlangıç (KURULUM)

### 1. Klasör İsmi Uyarısı (ÖNEMLİ!)
Proje klasörünün yolunda (path) Türkçe karakter (ş, ı, ğ, ü, ö, ç) veya boşluk olmamalıdır.
Eğer klasör adı "egitilmiş model" ise, lütfen bunu **"egitilmis_model"** olarak değiştirin. Aksi takdirde MediaPipe kütüphanesi hata verecektir.

### 2. Sanal Ortam Oluşturma (Python 3.10 önerilir)
```bash
py -3.10 -m venv venv
venv\Scripts\activate
```

### 3. Bağımlılıkları Yükleme
```bash
pip install -r requirements.txt
```

### 4. OpenCV Kurulumu (Görüntüleme Sorunu İçin)
Eğer kamera penceresi açılmazsa veya hata verirse:
```bash
pip uninstall opencv-python-headless -y
pip install opencv-python==4.9.0.80
```

---

## 📂 Proje Yapısı

- `realtime_predict.py`: Gerçek zamanlı kamera tahmini (Ana uygulama).
- `SignList_ClassId_TR_EN.csv`: Kelime listesi ve ID eşleşmeleri.
- `saved_models/blstm_best.keras`: Eğitilmiş en iyi model dosyası.
- `requirements.txt`: Gerekli kütüphane listesi.

---

## 🎮 Gerçek Zamanlı Tahmin

Uygulamayı başlatmak için:
```bash
python realtime_predict.py
```

### Klavye Kontrolleri:
- **R**: Buffer'ı (tamponu) temizler. Yeni bir kelimeye başlarken basın.
- **Q** veya **ESC**: Programdan çıkar.

---

## 🛠 Teknik Özellikler

- **Model:** 3 Katmanlı Bidirectional LSTM + Dense Layers
- **Girdi:** 30 frame (kare) uzunluğunda 258 boyutlu özellik vektörü.
- **Kütüphaneler:** TensorFlow 2.15, MediaPipe 0.10.10, OpenCV 4.9+
