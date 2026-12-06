import os
import time
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_DOSYASI = "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

if not os.path.exists(MODEL_DOSYASI):
    print("Model dosyası indiriliyor, lütfen bekleyin...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_DOSYASI)
    print("Model dosyası indirildi.")

# MediaPipe Face Landmarker (IMAGE modu) ayarları
base_options = python.BaseOptions(model_asset_path=MODEL_DOSYASI)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
landmarker = vision.FaceLandmarker.create_from_options(options)

# Sol göz için üst ve alt göz kapağı landmark indeksleri
# Üst kapak: 159, Alt kapak: 145 | Sol/Sağ köşe: 33, 133
UST_KAPAK = 159
ALT_KAPAK = 145
SOL_KOSE = 33
SAG_KOSE = 133

# Göz kırpma eşiği (kameraya ve göz yapısına göre 0.18 - 0.25 arası ayarlanabilir)
KIRPMA_ESIGI = 0.21
BEKLEME_SURESI = 0.6  # Çift algılamayı önlemek için saniye cinsinden bekleme
son_kirpma_zamani = 0.0

kamera = cv2.VideoCapture(0)
if not kamera.isOpened():
    print("Kamera açılamadı! Başka bir uygulama kamerayı kullanıyor olabilir.")
    exit()

print("Çıkmak için kamera penceresindeyken 'q' tuşuna basın.")

try:
    while True:
        basarili, kare = kamera.read()
        if not basarili:
            print("Kameradan görüntü alınamadı.")
            break

        # Ayna görüntüsü için yatay çevir
        kare = cv2.flip(kare, 1)
        yukseklik, genislik, _ = kare.shape

        # MediaPipe RGB bekler
        rgb_kare = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
        mp_kare = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_kare)
        sonuc = landmarker.detect(mp_kare)

        durum_metni = "Goz Acik"
        renk = (0, 255, 0)

        if sonuc.face_landmarks:
            yuz = sonuc.face_landmarks[0]

            # Normalize edilmiş koordinatları piksele çevir
            ust_y = yuz[UST_KAPAK].y
            alt_y = yuz[ALT_KAPAK].y
            sol_x = yuz[SOL_KOSE].x
            sag_x = yuz[SAG_KOSE].x

            dikey_mesafe = abs(alt_y - ust_y) * yukseklik
            yatay_mesafe = abs(sag_x - sol_x) * genislik

            if yatay_mesafe > 0:
                goz_orani = dikey_mesafe / yatay_mesafe

                # Göz köşe/kapak noktalarını ekranda işaretle
                cv2.circle(
                    kare,
                    (int(sol_x * genislik), int(yuz[SOL_KOSE].y * yukseklik)),
                    2,
                    (255, 255, 0),
                    -1,
                )
                cv2.circle(
                    kare,
                    (int(sag_x * genislik), int(yuz[SAG_KOSE].y * yukseklik)),
                    2,
                    (255, 255, 0),
                    -1,
                )
                cv2.circle(
                    kare,
                    (int(yuz[UST_KAPAK].x * genislik), int(ust_y * yukseklik)),
                    2,
                    (0, 255, 255),
                    -1,
                )
                cv2.circle(
                    kare,
                    (int(yuz[ALT_KAPAK].x * genislik), int(alt_y * yukseklik)),
                    2,
                    (0, 255, 255),
                    -1,
                )

                su_anki_zaman = time.time()
                if (
                    goz_orani < KIRPMA_ESIGI
                    and (su_anki_zaman - son_kirpma_zamani) > BEKLEME_SURESI
                ):
                    son_kirpma_zamani = su_anki_zaman
                    print(f"GOZ KIRPILDI! Oran: {goz_orani:.2f}")

                if (su_anki_zaman - son_kirpma_zamani) < 0.35:
                    durum_metni = "GOZ KIRPILDI"
                    renk = (0, 0, 255)

        cv2.putText(
            kare,
            durum_metni,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            renk,
            2,
        )
        cv2.imshow("Goz Kirpma Testi", kare)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    landmarker.close()
    kamera.release()
    cv2.destroyAllWindows()
