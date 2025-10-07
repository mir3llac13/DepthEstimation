import cv2
import numpy as np
import threading
from ultralytics import YOLO

# YOLO modelini yükleme
model = YOLO("yolov8n.pt")

# Kameralar (Sol: Bilgisayar, Sağ: Telefon IP Kamera)
left_cam = cv2.VideoCapture(0)  # Bilgisayar kamerası
right_cam = cv2.VideoCapture("http://10.10.151.16:8080/video")  # Telefon IP Kamera (IP adresini değiştir!)

# Stereo Kalibrasyon için değişkenler
chessboard_size = (9, 6)  # Satranç tahtası iç köşe sayısı (standart 9x6)
square_size = 2.5  # Satranç karesi boyutu (cm)

# Kalibrasyon için kullanılacak veri listeleri
obj_points = []  # 3D nesne noktaları
img_points_left = []  # Sol kamera 2D noktaları
img_points_right = []  # Sağ kamera 2D noktaları

# 3D dünya koordinatlarını oluştur
objp = np.zeros((np.prod(chessboard_size), 3), np.float32)
objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2) * square_size

# Stereo kalibrasyon yapıldı mı?
calibration_done = False
frame_left, frame_right = None, None
lock = threading.Lock()

# Kameradan görüntü alma fonksiyonu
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

print("Stereo Kalibrasyonu için satranç tahtasını kameraya gösterin ve 'C' tuşuna basın.")

while True:
    with lock:
        if frame_left is None or frame_right is None:
            continue

        img_left = frame_left.copy()
        img_right = frame_right.copy()

    gray_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)

    # Satranç tahtasını bul
    found_left, corners_left = cv2.findChessboardCorners(gray_left, chessboard_size, None)
    found_right, corners_right = cv2.findChessboardCorners(gray_right, chessboard_size, None)

    if found_left and found_right:
        cv2.drawChessboardCorners(img_left, chessboard_size, corners_left, found_left)
        cv2.drawChessboardCorners(img_right, chessboard_size, corners_right, found_right)

        if cv2.waitKey(1) & 0xFF == ord('c'):
            print("Satranç tahtası görüntüleri kaydedildi.")
            obj_points.append(objp)
            img_points_left.append(corners_left)
            img_points_right.append(corners_right)

    cv2.imshow("Sol Kamera - Kalibrasyon", img_left)
    cv2.imshow("Sağ Kamera - Kalibrasyon", img_right)

    if len(obj_points) >= 10:  # En az 10 örnekle kalibrasyon yapalım
        print("Stereo kalibrasyon yapılıyor...")
        
        # Kalibrasyon işlemi
        ret, mtxL, distL, mtxR, distR, R, T, E, F = cv2.stereoCalibrate(
            obj_points, img_points_left, img_points_right, 
            None, None, None, None, gray_left.shape[::-1],
            flags=cv2.CALIB_FIX_INTRINSIC
        )

        print("Kalibrasyon tamamlandı!")
        calibration_done = True
        break

cv2.destroyAllWindows()

# **Stereo Rektifikasyon (Görüntüleri hizalama)**
R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(mtxL, distL, mtxR, distR, gray_left.shape[::-1], R, T)

map1_left, map2_left = cv2.initUndistortRectifyMap(mtxL, distL, R1, P1, gray_left.shape[::-1], cv2.CV_16SC2)
map1_right, map2_right = cv2.initUndistortRectifyMap(mtxR, distR, R2, P2, gray_right.shape[::-1], cv2.CV_16SC2)

# **Stereo Görüntü Akışı Başlat**
print("Stereo görüntü işleme başlıyor...")

while True:
    with lock:
        if frame_left is None or frame_right is None:
            continue

        img_left = cv2.remap(frame_left, map1_left, map2_left, cv2.INTER_LINEAR)
        img_right = cv2.remap(frame_right, map1_right, map2_right, cv2.INTER_LINEAR)

    # YOLO Nesne Tespiti (Sol Kamera)
    results = model(img_left)
    
    # Stereo eşleştirme (Derinlik Haritası)
    stereo = cv2.StereoBM_create(numDisparities=16, blockSize=15)
    grayL = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)
    disparity = stereo.compute(grayL, grayR).astype(np.float32) / 16.0

    # Nesne tespiti ve mesafe hesaplama
    for result in results:
        for box in result.boxes.xyxy:
            x1, y1, x2, y2 = map(int, box[:4])
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            # Derinlik (Z) tahmini
            depth = Q[2, 3] / (disparity[center_y, center_x] + 1e-6)
            cv2.putText(img_left, f"{int(depth)} cm", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.rectangle(img_left, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Görüntüleri göster
    cv2.imshow("Sol Kamera - Nesne Tespiti", img_left)
    cv2.imshow("Sağ Kamera - Stereo", img_right)
    cv2.imshow("Derinlik Haritası", (disparity - disparity.min()) / (disparity.max() - disparity.min()))

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

left_cam.release()
right_cam.release()
cv2.destroyAllWindows()
