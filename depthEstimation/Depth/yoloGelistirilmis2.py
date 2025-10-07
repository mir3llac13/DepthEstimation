import cv2
import numpy as np
import threading
from ultralytics import YOLO

# YOLO modelini yükle
model = YOLO("yolov8n.pt")

# Telefon veya bilgisayarın IP Webcam yayını
url = "https://10.10.150.69:8080/video"
cap = cv2.VideoCapture(url)

# Referans nesnesi bilgileri (cm cinsinden)
REFERENCE_WIDTH = 4  # Nesnenin gerçek genişliği
REFERENCE_HEIGHT = 9  # Nesnenin gerçek yüksekliği
REFERENCE_DISTANCE = 15  # Kameraya olan başlangıç mesafesi (cm)

# Kalibrasyon için focal length hesaplama
REFERENCE_PIXEL_WIDTH = None  # İlk ölçümle belirlenecek
FOCAL_LENGTH = None

# Kameradan sürekli görüntü okumak için iş parçacığı
frame = None
lock = threading.Lock()

def read_camera():
    global frame
    while True:
        ret, temp_frame = cap.read()
        if ret:
            with lock:
                frame = temp_frame

# Kameradan sürekli görüntü okumak için iş parçacığı başlat
threading.Thread(target=read_camera, daemon=True).start()

# İlk ölçüm için referans nesnesi belirleme
while True:
    with lock:
        if frame is None:
            continue
        img = frame.copy()

    # YOLO nesne tespiti
    results = model(img)

    # İlk referans ölçümünü al
    if REFERENCE_PIXEL_WIDTH is None:
        for result in results:
            for box in result.boxes.xyxy:
                x1, y1, x2, y2 = map(int, box[:4])
                REFERENCE_PIXEL_WIDTH = x2 - x1  # Piksel genişliği
                if REFERENCE_PIXEL_WIDTH > 0:
                    # Focal length hesapla
                    FOCAL_LENGTH = (REFERENCE_PIXEL_WIDTH * REFERENCE_DISTANCE) / REFERENCE_WIDTH
                    print(f"Kalibrasyon tamamlandı: FOCAL_LENGTH = {FOCAL_LENGTH:.2f}")
                    break
        if FOCAL_LENGTH is not None:
            break

# Ana işleme döngüsü
while True:
    with lock:
        if frame is None:
            continue
        img = frame.copy()

    # YOLO nesne tespiti
    results = model(img)

    # Tespit edilen nesneler üzerinde işlem yap
    for result in results:
        for box in result.boxes.xyxy:
            x1, y1, x2, y2 = map(int, box[:4])  # Nesne koordinatları
            width = x2 - x1  # Nesne genişliği (piksel cinsinden)

            # Mesafeyi hesapla
            if width > 0 and FOCAL_LENGTH is not None:
                distance = (REFERENCE_WIDTH * FOCAL_LENGTH) / width
                cv2.putText(img, f"{int(distance)} cm", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Çerçeve çiz
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Çıktıyı göster
    cv2.imshow("YOLO Nesne Tespiti", img)

    # 'q' tuşuna basıldığında çıkış yap
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Kamera kaynağını kapat
cap.release()
cv2.destroyAllWindows()
