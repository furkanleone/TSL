"""
AUTSL İşaret Dili - Gerçek Zamanlı Kamera Tahmini
Eğitilmiş BLSTM modeli ile webcam'den işaret dili tanıma

Kullanım:
    python realtime_predict.py

Gereksinimler:
    - saved_models/blstm_best.keras  (eğitilmiş model)
    - SignList_ClassId_TR_EN.csv     (sınıf isimleri)
    - mediapipe, opencv, tensorflow
"""

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import mediapipe as mp
import collections
import time
import os
import sys

# Windows terminal encoding fix
if sys.platform == 'win32':
    import codecs
    if sys.stdout.encoding != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8')


# ─────────────────────────────────────────
#  AYARLAR
# ─────────────────────────────────────────
MODEL_PATH   = r"saved_models\blstm_best.keras"
SIGN_LIST    = "SignList_ClassId_TR_EN.csv"

MAX_SEQ_LEN  = 30      # eğitimde kullanılan kare sayısı
FEATURE_DIM  = 258     # eğitimde kullanılan özellik boyutu
NUM_CLASSES  = 226
CONF_THRESH  = 0.4     # minimum güven skoru (altındaysa gösterme)
TOP_K        = 3       # kaç tahmin gösterilsin

# Tahminleri yumuşatmak için kaç frame ortalaması alınsın
SMOOTH_WINDOW = 5

# ─────────────────────────────────────────
#  SINIF İSİMLERİNİ YÜKLE
# ─────────────────────────────────────────

def load_sign_names(csv_path: str) -> dict:
    """
    SignList_ClassId_TR_EN.csv → {class_id: "Türkçe İsim"} sözlüğü
    CSV formatına göre otomatik sütun algılar.
    """
    if not os.path.exists(csv_path):
        print(f"[UYARI] SignList bulunamadı: {csv_path}")
        print("  -> Sinif numaralari kullanilacak.")
        return {i: str(i) for i in range(NUM_CLASSES)}

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    # Olası sütun adlarını dene
    id_col  = next((c for c in df.columns if "id"  in c.lower()), df.columns[0])
    tr_col  = next((c for c in df.columns if "tr"  in c.lower()), None)
    en_col  = next((c for c in df.columns if "en"  in c.lower()), None)
    name_col = tr_col or en_col or df.columns[1]

    mapping = {}
    for _, row in df.iterrows():
        mapping[int(row[id_col])] = str(row[name_col])
    return mapping


# ─────────────────────────────────────────
#  MEDİAPİPE LANDMARK ÇIKARICI
# ─────────────────────────────────────────

class LandmarkExtractor:
    """
    Her frame'den MediaPipe Holistic ile landmark çıkarır.
    Çıktı boyutu: 258 (eğitimle aynı olmalı)

    Pose: 33 nokta × 4 = 132
    Sol el: 21 nokta × 3 = 63
    Sağ el: 21 nokta × 3 = 63
    Toplam: 132 + 63 + 63 = 258  ✅
    """

    def __init__(self):
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles

    def extract(self, frame_rgb):
        """RGB frame → (258,) numpy array, results"""
        results = self.holistic.process(frame_rgb)

        # Pose: 33 × 4 (x, y, z, visibility)
        if results.pose_landmarks:
            pose = np.array([[lm.x, lm.y, lm.z, lm.visibility]
                             for lm in results.pose_landmarks.landmark]).flatten()
        else:
            pose = np.zeros(33 * 4)

        # Sol el: 21 × 3
        if results.left_hand_landmarks:
            lh = np.array([[lm.x, lm.y, lm.z]
                           for lm in results.left_hand_landmarks.landmark]).flatten()
        else:
            lh = np.zeros(21 * 3)

        # Sağ el: 21 × 3
        if results.right_hand_landmarks:
            rh = np.array([[lm.x, lm.y, lm.z]
                           for lm in results.right_hand_landmarks.landmark]).flatten()
        else:
            rh = np.zeros(21 * 3)

        features = np.concatenate([pose, lh, rh])  # (258,)
        return features, results

    def draw(self, frame, results):
        """Landmark çizgilerini frame üzerine çiz."""
        # Pose
        if results.pose_landmarks:
            self.mp_draw.draw_landmarks(
                frame, results.pose_landmarks,
                self.mp_holistic.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_styles.get_default_pose_landmarks_style()
            )
        # Eller
        for hand_lm, connections in [
            (results.left_hand_landmarks,  self.mp_holistic.HAND_CONNECTIONS),
            (results.right_hand_landmarks, self.mp_holistic.HAND_CONNECTIONS),
        ]:
            if hand_lm:
                self.mp_draw.draw_landmarks(frame, hand_lm, connections)
        return frame

    def close(self):
        self.holistic.close()


# ─────────────────────────────────────────
#  TAHMİN MOTORU
# ─────────────────────────────────────────

class SignPredictor:
    def __init__(self, model_path, sign_names):
        print(f"Model yükleniyor: {model_path}")
        self.model      = tf.keras.models.load_model(model_path)
        self.sign_names = sign_names
        self.buffer     = collections.deque(maxlen=MAX_SEQ_LEN)
        # Son N tahmini yumuşatmak için
        self.pred_history = collections.deque(maxlen=SMOOTH_WINDOW)
        print("Model hazır ✅")

    def update(self, features: np.ndarray):
        """Yeni frame özelliklerini buffer'a ekle."""
        self.buffer.append(features)

    def predict(self):
        """
        Buffer doluysa tahmin yap.
        Döner: [(sınıf_adı, güven), ...] (TOP_K kadar) veya None
        """
        if len(self.buffer) < MAX_SEQ_LEN:
            return None  # henüz yeterli frame yok

        seq = np.array(self.buffer, dtype=np.float32)  # (30, 258)
        seq = seq[np.newaxis, ...]                      # (1, 30, 258)

        probs = self.model.predict(seq, verbose=0)[0]   # (226,)
        self.pred_history.append(probs)

        # Yumuşatma: son SMOOTH_WINDOW tahminin ortalaması
        avg_probs = np.mean(self.pred_history, axis=0)

        top_indices = np.argsort(avg_probs)[::-1][:TOP_K]
        results = []
        for idx in top_indices:
            name  = self.sign_names.get(int(idx), str(idx))
            conf  = float(avg_probs[idx])
            results.append((name, conf))
        return results


# ─────────────────────────────────────────
#  EKRANDAKİ METİN / UI
# ─────────────────────────────────────────

def put_text_tr(frame, text, pos, font_scale=0.7, color=(255,255,255), thickness=2):
    """OpenCV Türkçe karakter desteği yok, basit fallback."""
    replacements = {
        'ğ':'g','Ğ':'G','ü':'u','Ü':'U','ş':'s','Ş':'S',
        'ı':'i','İ':'I','ö':'o','Ö':'O','ç':'c','Ç':'C'
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, color, thickness, cv2.LINE_AA)


def draw_ui(frame, predictions, frame_count, fps):
    h, w = frame.shape[:2]

    # Arka plan paneli
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 160), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    # FPS
    put_text_tr(frame, f"FPS: {fps:.1f}", (w - 130, 30),
                font_scale=0.6, color=(200, 200, 200))

    # Buffer doluluk çubuğu
    buf_ratio = frame_count / MAX_SEQ_LEN
    bar_w = int((w - 20) * min(buf_ratio, 1.0))
    cv2.rectangle(frame, (10, h - 20), (w - 10, h - 8), (60, 60, 60), -1)
    cv2.rectangle(frame, (10, h - 20), (10 + bar_w, h - 8), (0, 200, 100), -1)
    put_text_tr(frame, f"Buffer: {min(frame_count, MAX_SEQ_LEN)}/{MAX_SEQ_LEN}",
                (10, h - 25), font_scale=0.5, color=(180, 180, 180), thickness=1)

    if predictions is None:
        put_text_tr(frame, "Tampon dolduruluyor...", (10, 40),
                    font_scale=0.7, color=(180, 180, 0))
        return frame

    # Tahminleri göster
    put_text_tr(frame, "TAHMINLER:", (10, 30),
                font_scale=0.6, color=(150, 150, 150), thickness=1)

    for i, (name, conf) in enumerate(predictions):
        y = 60 + i * 35
        if conf < CONF_THRESH and i > 0:
            continue

        # Renk: güvene göre yeşil→sarı→kırmızı
        if conf > 0.6:
            color = (0, 255, 100)
        elif conf > 0.3:
            color = (0, 220, 255)
        else:
            color = (100, 100, 255)

        font_scale = 1.0 if i == 0 else 0.65
        thickness  = 2   if i == 0 else 1
        put_text_tr(frame, f"{name}  {conf*100:.1f}%",
                    (10, y), font_scale, color, thickness)

        # En iyi tahmin için güven çubuğu
        if i == 0:
            bar_len = int((w - 20) * conf)
            cv2.rectangle(frame, (10, y + 8), (10 + bar_len, y + 18), color, -1)

    return frame


# ─────────────────────────────────────────
#  ANA DÖNGÜ
# ─────────────────────────────────────────

def main():
    # Path check for MediaPipe (Turkish characters in path fix)
    current_path = os.path.abspath(".")
    if any(ord(c) > 127 for c in current_path):
        print("\n" + "!"*60)
        print("KRITIK UYARI: Proje klasor isminde Turkce/ozel karakterler var!")
        print(f"Konum: {current_path}")
        print("MediaPipe bu karakterler yuzunden hata verebilir.")
        print("Lutfen klasor ismini 'egitilmis_model' olarak degistirip tekrar deneyin.")
        print("!"*60 + "\n")

    # Yuklemeler
    sign_names = load_sign_names(SIGN_LIST)
    extractor  = LandmarkExtractor()
    predictor  = SignPredictor(MODEL_PATH, sign_names)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Kamera açılamadı!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("\n" + "="*50)
    print("Kamera başlatıldı!")
    print("  Q veya ESC -> cikis")
    print("  R          -> buffer'i sifirla")
    print("="*50 + "\n")

    predictions = None
    frame_count = 0
    fps_timer   = time.time()
    fps         = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame alınamadı, çıkılıyor.")
            break

        frame = cv2.flip(frame, 1)  # ayna görüntüsü
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Landmark çıkar
        features, results = extractor.extract(frame_rgb)
        extractor.draw(frame, results)

        # Buffer'a ekle ve tahmin al
        predictor.update(features)
        frame_count += 1

        # Her frame'de tahmin (buffer dolunca)
        predictions = predictor.predict()

        # FPS hesapla
        now = time.time()
        fps = 1.0 / (now - fps_timer + 1e-6)
        fps_timer = now

        # UI çiz
        frame = draw_ui(frame, predictions, frame_count, fps)

        cv2.imshow("AUTSL - Isaret Dili Tanima", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):   # Q veya ESC
            break
        elif key == ord('r'):       # R → buffer sıfırla
            predictor.buffer.clear()
            predictor.pred_history.clear()
            frame_count = 0
            predictions = None
            print("Buffer sıfırlandı.")

    cap.release()
    cv2.destroyAllWindows()
    extractor.close()
    print("Program kapatıldı.")


if __name__ == "__main__":
    main()