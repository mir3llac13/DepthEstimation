import cv2
import numpy as np
import threading
from ultralytics import YOLO

# YOLO modelini yükleme
model = YOLO("yolov8n.pt")

# Kameralar (Sol: Bilgisayar, Sağ: Telefon IP Kamera)
left_cam = cv2.VideoCapture(0)  # Bilgisayar kamerası
right_cam = cv2.VideoCapture("http://10.10.151.16:8080/video")  # Telefon IP Kamera (IP adresini değiştir!)

# Kalibrasyon değişkenleri
REFERENCE_WIDTH = 4  # cm cinsinden referans nesnesi genişliği
REFERENCE_DISTANCE = 15  # cm cinsinden mesafe
FOCAL_LENGTH = None
calibration_done = False

# Çerçeve yakalama için kilit
frame_left = None
frame_right = None
lock = threading.Lock()

# Kameradan görüntü alma fonksiyonu (eş zamanlı çalışır)
def read_camera():
    global frame_left, frame_right
    while True:
        ret_left, temp_left = left_cam.read()
        ret_right, temp_right = right_cam.read()
        if ret_left and ret_right:
            with lock:
                frame_left = temp_left
                frame_right = temp_right

# Kameraları ayrı bir iş parçacığında çalıştır
threading.Thread(target=read_camera, daemon=True).start()

print("Kalibrasyon için referans nesnesini kameraya göster ve 'C' tuşuna bas.")

while True:
    with lock:
        if frame_left is None or frame_right is None:
            continue

        img_left = frame_left.copy()
        img_right = frame_right.copy()

    # Nesne tespiti (sadece sol kamerada çalıştırıyoruz)
    results = model(img_left)

    # Kalibrasyon işlemi
    if not calibration_done:
        for result in results:
            for box in result.boxes.xyxy:
                x1, y1, x2, y2 = map(int, box[:4])
                width = x2 - x1  # Nesnenin genişliği (piksel cinsinden)
                cv2.rectangle(img_left, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(img_left, "Referans nesnesi icin 'C' bas", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                if cv2.waitKey(1) & 0xFF == ord('c'):
                    REFERENCE_PIXEL_WIDTH = width
                    if REFERENCE_PIXEL_WIDTH > 0:
                        FOCAL_LENGTH = (REFERENCE_PIXEL_WIDTH * REFERENCE_DISTANCE) / REFERENCE_WIDTH
                        calibration_done = True
                        print(f"Kalibrasyon tamamlandı! FOCAL_LENGTH = {FOCAL_LENGTH:.2f}")
                        break
        if calibration_done:
            continue  

    # Nesne tespiti ve derinlik tahmini
    for result in results:
        for box in result.boxes.xyxy:
            x1, y1, x2, y2 = map(int, box[:4])
            width = x2 - x1  

            # Derinlik tahmini hesaplama
            if width > 0 and FOCAL_LENGTH is not None:
                distance = (REFERENCE_WIDTH * FOCAL_LENGTH) / width
                cv2.putText(img_left, f"{int(distance)} cm", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Kutucuğu çiz
            cv2.rectangle(img_left, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Görüntüleri göster
    cv2.imshow("Sol Kamera - YOLO Nesne Tespiti", img_left)
    cv2.imshow("Sag Kamera - Stereo", img_right)

    # Çıkış için 'Q' tuşuna bas
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Kaynakları temizle
left_cam.release()
right_cam.release()
cv2.destroyAllWindows()
